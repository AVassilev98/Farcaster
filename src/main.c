
#include "cglm/types.h"
#include "cglm/clipspace/ortho_rh_zo.h"
#include "photon/photon_device.h"
#include "photon/photon_image.h"
#include "photon/photon_log.h"
#include "photon/photon_mesh.h"
#include "photon/photon_pipeline.h"
#include "photon/photon_status.h"
#include "photon/photon_ubo.h"
#include "photon/photon_window.h"
#include "string.h"
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include "photon/photon.h"

#include "stdio.h"
#include <float.h>
#include <cglm/frustum.h>
#include <cglm/clipspace/persp_rh_zo.h>
#ifdef __APPLE__
#include "platform.h"
#endif
#include <cglm/box.h>
#include <math.h>

#define DEPTH_FORMAT VK_FORMAT_D32_SFLOAT
#define HDR_FORMAT   VK_FORMAT_R16G16B16A16_SFLOAT
#define NORMAL_FORMAT VK_FORMAT_R16G16_SFLOAT
#define AO_FORMAT    VK_FORMAT_R8G8_UNORM  /* r: ambient occlusion, g: contact shadow */
#define SHADOW_FORMAT VK_FORMAT_D32_SFLOAT
#define SHADOW_MAP_SIZE 4096

typedef struct PushData {
    uint64_t deviceVertexBufferAddress;
    uint64_t deviceUBOAddress;
    vec4 baseColorFactor;
    float metallicFactor;
    float roughnessFactor;
    float alphaCutoff;
    uint32_t alphaMode;
    vec4 emissive;
    uint64_t lightsAddress;
    uint32_t lightCount;
    uint32_t _pad;
} PushData;

/* Lantern point lights: the scene's lamp_light_* lights (its other point light,
 * HDRI_SKY, marks the sky environment rather than a lamp). The file's intensities
 * are zero, so colour and brightness are set here. */
#define LANTERN_LIGHT_PREFIX "lamp_light"
#define LANTERN_COLOR        { 1.0f, 0.45f, 0.12f }
#define LANTERN_INTENSITY    3.0f   /* radiance at 1 m */
#define LANTERN_RADIUS       8.0f   /* metres; light fades to zero here */
/* Glow of the lantern bulbs and glass, as multiples of LANTERN_COLOR. */
#define LANTERN_BULB_GLOW    8.0f
#define LANTERN_GLASS_GLOW   0.6f

typedef struct GpuPointLight {
    float position[3];
    float radius;
    float color[3];
    float _pad;
    vec4  shadow;           /* x: atlas row (negative: none), y: 1 / atlas rows, z: 1 / face size */
    mat4  faceViewProj[6];  /* +X, -X, +Y, -Y, +Z, -Z */
} GpuPointLight;

/* Lantern shadows: a cube shadow map per lantern, rendered once at startup into one
 * atlas (a row of six faces per lantern). */
#define LANTERN_SHADOW_SIZE 256     /* per cube face */
#define LANTERN_SHADOW_NEAR 0.1f    /* metres; also keeps the lantern's own bulb out */

/* Variants of the scene pipeline; they share one shader and pipeline layout. */
typedef struct ScenePipelines {
    PhPipeline opaque;          /* back faces culled */
    PhPipeline opaqueTwoSided;  /* no culling, for double-sided materials */
    PhPipeline blend;           /* no culling, alpha blending, no depth writes */
    PhPipeline sky;             /* full-screen sky at the far plane */
    PhPipeline ssao;            /* depth -> ambient occlusion */
    PhPipeline ssgi;            /* depth + direct light -> bounce light */
    PhPipeline composite;       /* direct + ambient * AO + bounce, into the HDR colour target */
    PhPipeline bloomDown;       /* one level of the bloom chain from the level above */
    PhPipeline bloomUp;         /* adds a level onto the one above it */
    PhPipeline tonemap;         /* colour + bloom, mapped to the swapchain */
    PhPipeline taa;             /* colour + history -> anti-aliased colour */
    PhPipeline volumetric;      /* depth + shadow map -> scattered sunlight, transmittance */
    PhPipeline volumetricApply; /* blends the scattering onto colour */
    PhPipeline ssr;             /* depth + reflectance + last frame -> reflected light */
    PhPipeline exposure;        /* bloom level + last value -> adapted average luminance */
} ScenePipelines;

/* Screen-space reflections, falling back to the sky reflection. */
#define SSR_DIVISOR         2       /* 1 full resolution, 2 half */
#define SSR_MAX_DISTANCE    12.0f   /* metres a reflection ray travels */
#define SSR_THICKNESS       0.3f    /* metres a surface is assumed to extend behind its depth */
#define SSR_MAX_ROUGHNESS   0.5f    /* rougher surfaces reflect only the sky */

typedef struct SsrPushData {
    uint64_t frameAddress;
    float maxDistance;
    float thickness;
    float maxRoughness;
    uint32_t historyValid;
} SsrPushData;

/* Auto exposure: the scene's average (log) luminance is mapped to EXPOSURE_KEY, within
 * the exposure range, adapting over time. Raise the key for a brighter image overall. */
#define EXPOSURE_KEY        0.2f
#define EXPOSURE_MIN        0.25f   /* how far a bright view may be darkened */
#define EXPOSURE_MAX        4.0f    /* how far a dark view may be brightened */
#define EXPOSURE_ADAPT_SPEED 1.5f   /* per second */

typedef struct ExposurePushData {
    float deltaTime;
    float adaptSpeed;
    uint32_t historyValid;
    float _pad;
} ExposurePushData;

/* Volumetric light: sunlight scattered by the air, shadowed by the shadow map. */
#define VOLUMETRIC_ENABLED      1
#define VOLUMETRIC_DENSITY      0.01f   /* scattering per metre: higher is hazier and dims distant surfaces */
#define VOLUMETRIC_ANISOTROPY   0.7f    /* 0 scatters evenly; towards 1, shafts glow looking towards the sun */
/* Brightens the shafts without thickening the air: an artistic boost over the
 * physical 1, which would need much denser (and darker) air for the same beams. */
#define VOLUMETRIC_SUN_INTENSITY 3.0f
#define VOLUMETRIC_MAX_DISTANCE 80.0f   /* metres marched where a ray hits the sky */
#define VOLUMETRIC_STEPS        16      /* few: the offsets change every frame and TAA averages them */
#define VOLUMETRIC_DIVISOR      2       /* 1 full resolution, 2 half */

typedef struct VolumetricPushData {
    uint64_t frameAddress;
    float density;
    float anisotropy;
    float maxDistance;
    uint32_t stepCount;
    float sunIntensity;
    float _pad;
} VolumetricPushData;

/* Temporal anti-aliasing: the projection shifts by a sub-pixel offset each frame (a
 * repeating Halton sequence) and the frames are blended over time. */
#define TAA_ENABLED         1
#define TAA_JITTER_SAMPLES  8
#define TAA_CURRENT_WEIGHT  0.1f    /* share of each new frame: lower is smoother but slower to react */
/* History is the TAA target of the other frame in flight; matches Photon's frame count. */
#define TAA_HISTORY_FRAMES  2

typedef struct TaaPushData {
    uint64_t frameAddress;
    float currentWeight;
    uint32_t historyValid;
} TaaPushData;

/* Bloom: a chain of BLOOM_LEVELS targets, each half the size of the one before,
 * starting at half resolution. */
#define BLOOM_LEVELS    6
#define BLOOM_STRENGTH  0.15f   /* fraction of light spread into the glow; 0 disables bloom */
#define BLOOM_RADIUS    1.0f    /* upsample filter radius in texels */

typedef struct BloomPushData {
    float sourceTexel[2];
    float radius;
    uint32_t karisAverage;
} BloomPushData;

typedef struct TonemapPushData {
    uint64_t frameAddress;
    float bloomStrength;
    float bloomLevels;
    float exposureKey;
    float minExposure;
    float maxExposure;
    float _pad;
} TonemapPushData;

/* Descriptor sets for the bloom and tonemap passes, one per pass. */
typedef struct BloomSets {
    PhDescriptorSet down[BLOOM_LEVELS];     /* reads colour, then level i - 1 */
    PhDescriptorSet up[BLOOM_LEVELS - 1];   /* reads level i + 1 */
    PhDescriptorSet tonemap;
    PhDescriptorSet exposure;
} BloomSets;

/* Per-frame render targets between the scene pass and the composite. */
typedef struct FrameTargets {
    PhPerFrameResourceHandle direct;        /* HDR: sun, point lights, emission, sky */
    PhPerFrameResourceHandle ambient;       /* HDR: response to ambient and bounce light */
    PhPerFrameResourceHandle reflection;    /* HDR: reflectance (rgb) and roughness (a) */
    PhPerFrameResourceHandle normal;        /* octahedral world-space normal */
    PhPerFrameResourceHandle ao;            /* ambient occlusion */
    PhPerFrameResourceHandle gi;            /* HDR: bounce irradiance / pi */
    PhPerFrameResourceHandle ssaoSets;      /* descriptor sets, rewritten each frame */
    PhPerFrameResourceHandle ssgiSets;
    PhPerFrameResourceHandle compositeSets;
    PhPerFrameResourceHandle color;         /* HDR: composited scene with blended surfaces */
    PhPerFrameResourceHandle bloom[BLOOM_LEVELS];
    PhPerFrameResourceHandle bloomSets;     /* BloomSets */
    PhPerFrameResourceHandle taa;           /* HDR: anti-aliased colour; the other frame's is the history */
    PhPerFrameResourceHandle taaSets;
    PhPerFrameResourceHandle volumetric;    /* HDR, reduced resolution: scattered light, transmittance */
    PhPerFrameResourceHandle volumetricSets;
    PhPerFrameResourceHandle volumetricApplySets;
    PhPerFrameResourceHandle ssr;           /* HDR, reduced resolution: light arriving along reflections */
    PhPerFrameResourceHandle ssrSets;
    PhPerFrameResourceHandle exposure;      /* 1x1: adapted average log2 luminance; the other frame's is last value */
    PhDescriptorSet          currentVolumetricApplySet;  /* this frame's, while recording */
    PhSampler                pointSampler;
    PhSampler                linearSampler;  /* for upsampling lower-resolution targets */
} FrameTargets;

/* Direction towards the sun when the sky image has no visible sun (or doesn't load):
 * the azimuth of the SUN node in NewSponza_Main_glTF_003.gltf, 75 degrees up. */
#define SUN_DIRECTION   { -0.2540f, 0.9659f, -0.0486f, 0.0f }
/* A sky pixel this bright (radiance) or brighter counts as a visible sun. */
#define SKY_SUN_MIN_RADIANCE 50.0f
typedef struct ShadowPushData {
    mat4 lightViewProj;
    uint64_t deviceVertexBufferAddress;
    uint64_t _pad;
} ShadowPushData;

/* Sun radiance (w unused). */
#define SUN_COLOR       { 8.0f, 7.6f, 6.8f, 0.0f }
/* Constant ambient light, tinted with the sky's average colour. */
#define AMBIENT_INTENSITY 0.12f

/* Screen-space ambient occlusion. */
#define SSAO_RADIUS     0.5f    /* metres searched around each point */
#define SSAO_BIAS       0.02f   /* metres; avoids self-occlusion on flat surfaces */
#define SSAO_POWER      1.5f    /* contrast */
#define AO_STRENGTH     1.0f    /* 0 disables AO, 1 applies it fully */
/* Contact shadows: a short screen-space ray towards the sun, for shadows smaller than
 * the shadow map's texels (where objects meet the ground, small details). */
#define CONTACT_SHADOW_LENGTH 0.3f  /* metres; 0 disables them */

/* Screen-space bounce light. */
#define SSGI_DISTANCE   4.0f    /* metres a bounce ray travels */
#define SSGI_THICKNESS  0.5f    /* metres a surface is assumed to extend behind its depth */
#define SSGI_MAX_RADIANCE 1.0f  /* firefly clamp on what a single ray brings back */
#define SSGI_DIVISOR    2       /* bounce light resolution: 1 full, 2 half */
#define GI_STRENGTH     1.0f    /* 0 disables bounce light */

/* HDR output (macOS EDR): scene brightness above SDR white goes up to HDR_PEAK times
 * brighter, where the display allows it. HDR_PEAK is a fixed guess at the headroom:
 * XDR displays manage about 4-16x depending on the brightness setting. Without an
 * HDR-capable display the swapchain falls back to SDR. */
#define HDR_OUTPUT      1
#define HDR_PEAK        4.0f    /* before the display reports its headroom, and where it can't */
#define HDR_PEAK_LIMIT  16.0f   /* no display needs more */

/* The display's current HDR headroom, read once a second; logged when it changes. */
static float _display_peak(void)
{
#ifdef __APPLE__
    static double s_lastQuery = -1.0;
    static float  s_peak      = 1.0f;
    double now = glfwGetTime();
    if (s_lastQuery < 0.0 || now - s_lastQuery >= 1.0)
    {
        /* Until our own HDR output engages it the current headroom reads 1, and output
         * tonemapped to 1 never would: start at a modest peak the display can show. */
        float peak = platform_display_headroom();
        if (peak <= 1.0f)
            peak = glm_min(platform_display_potential_headroom(), HDR_PEAK);
        peak = glm_clamp(peak, 1.0f, HDR_PEAK_LIMIT);
        if (fabsf(peak - s_peak) > 0.1f * s_peak)
            PH_LOG_INFO("Display headroom: %.2fx SDR white", peak);
        s_peak      = peak;
        s_lastQuery = now;
    }
    return s_peak;
#else
    return HDR_PEAK;
#endif
}

/* Level of detail: each chunk draws its coarsest LOD whose geometric error
 * projects to at most this many pixels on screen. */
#define LOD_PIXEL_ERROR 1.0f

typedef struct SsgiPushData {
    uint64_t frameAddress;
    float maxDistance;
    float thickness;
    float maxRadiance;
    uint32_t _pad;
} SsgiPushData;

typedef struct SsaoPushData {
    uint64_t frameAddress;
    float radius;
    float bias;
    float power;
    float contactLength;
} SsaoPushData;

typedef struct CompositePushData {
    uint64_t frameAddress;
    float aoStrength;
    float giStrength;
} CompositePushData;

/* Equirectangular sky; the HDRI_SKY marker in the glTF stands for this environment. */
/* The scene: the building first (it holds the lights and sets the shadow map's
 * bounds), then add-ons in the same coordinate frame. */
static const char *const k_sceneMeshes[] = {
    ASSET_DIR "/sponza/main_sponza/NewSponza_Main_glTF_003.gltf",
    ASSET_DIR "/sponza/pkg_a_curtains/NewSponza_Curtains_glTF.gltf",
};
#define SCENE_MESH_COUNT ((uint32_t)PH_NUM_ELEMS(k_sceneMeshes))

#define SKY_PATH        ASSET_DIR "/sponza/main_sponza/textures/kloppenheim_05_4k.hdr"
#define SKY_INTENSITY   1.0f
#define SKY_YAW         0.0f    /* radians */

/* Sky reflections: the sky prefiltered for rough reflections, baked at startup. */
#define REFLECTION_LEVELS       5       /* level i is for roughness i / (levels - 1) */
#define REFLECTION_WIDTH        256     /* level 0; each level halves */
#define REFLECTION_SAMPLES      128     /* GGX samples per texel */
/* Sky radiance is clamped to this before filtering, which removes the sun: its
 * highlight comes from the sun light, and would otherwise count twice. */
#define REFLECTION_MAX_RADIANCE SKY_SUN_MIN_RADIANCE
/* 1: reflections dimmed from the open sky as much as the ambient light is (the scene
 * is mostly enclosed). Higher is shinier. */
#define REFLECTION_INTENSITY    3.0f

typedef struct SkyPushData {
    mat4 invViewProj;
    vec4 cameraPosition;
    float intensity;
    float yaw;
    float _pad[2];
} SkyPushData;

static PhStatus _depth_image_create(PhDeviceHandle hDevice, void *userdata, uint32_t frameIndex, void *out)
{
    (void)frameIndex;
    PhExtent2D *pExtent = (PhExtent2D *)userdata;
    PhImage *pImage = (PhImage *)out;

    PhImageCreateInfo info = {
        .width  = pExtent->width,
        .height = pExtent->height,
        .format = DEPTH_FORMAT,
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    return ph_device_image_create(hDevice, &info, pImage);
}

static void _depth_image_destroy(PhDeviceHandle hDevice, void *resource)
{
    PhImage *pImage = (PhImage *)resource;
    ph_device_image_destroy(hDevice, pImage);
}

static PhStatus _depth_image_recreate(PhDeviceHandle hDevice, void *userdata, void *resource, PhExtent2D newExtent)
{
    (void)userdata;
    PhImage *pImage = (PhImage *)resource;
    ph_device_image_destroy(hDevice, pImage);

    PhImageCreateInfo info = {
        .width  = newExtent.width,
        .height = newExtent.height,
        .format = DEPTH_FORMAT,
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    return ph_device_image_create(hDevice, &info, pImage);
}

/* A swapchain-sized image that keeps its own format, as Photon's resize callback
 * receives no user data. */
typedef struct RenderTarget {
    PhImage           image;
    VkFormat          format;
    VkImageUsageFlags usage;
    uint32_t          divisor;  /* 1: full resolution, 2: half, ... */
} RenderTarget;

typedef struct RenderTargetParams {
    PhExtent2D        extent;
    VkFormat          format;
    VkImageUsageFlags usage;
    uint32_t          divisor;
} RenderTargetParams;

static VkExtent2D _scaled_extent(VkExtent2D extent, uint32_t divisor)
{
    return (VkExtent2D){
        .width  = extent.width / divisor > 0 ? extent.width / divisor : 1,
        .height = extent.height / divisor > 0 ? extent.height / divisor : 1,
    };
}

static PhStatus _render_target_make(PhDeviceHandle hDevice, PhExtent2D extent, RenderTarget *pTarget)
{
    VkExtent2D scaled = _scaled_extent((VkExtent2D){ extent.width, extent.height }, pTarget->divisor);
    PhImageCreateInfo info = {
        .width  = scaled.width,
        .height = scaled.height,
        .format = pTarget->format,
        .usage  = pTarget->usage,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    return ph_device_image_create(hDevice, &info, &pTarget->image);
}

static PhStatus _render_target_create(PhDeviceHandle hDevice, void *userdata, uint32_t frameIndex, void *out)
{
    (void)frameIndex;
    const RenderTargetParams *params  = (const RenderTargetParams *)userdata;
    RenderTarget             *pTarget = (RenderTarget *)out;
    pTarget->format  = params->format;
    pTarget->usage   = params->usage;
    pTarget->divisor = params->divisor;
    return _render_target_make(hDevice, params->extent, pTarget);
}

static void _render_target_destroy(PhDeviceHandle hDevice, void *resource)
{
    ph_device_image_destroy(hDevice, &((RenderTarget *)resource)->image);
}

static PhStatus _render_target_recreate(PhDeviceHandle hDevice, void *userdata, void *resource, PhExtent2D newExtent)
{
    (void)userdata;
    RenderTarget *pTarget = (RenderTarget *)resource;
    ph_device_image_destroy(hDevice, &pTarget->image);
    return _render_target_make(hDevice, newExtent, pTarget);
}

static PhStatus _render_target_register(PhDeviceHandle hDevice, PhExtent2D extent, VkFormat format, uint32_t divisor,
                                        PhPerFrameResourceHandle *pHandle)
{
    RenderTargetParams params = {
        .extent  = extent,
        .format  = format,
        .usage   = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .divisor = divisor,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(RenderTarget),
        _render_target_create, _render_target_destroy, _render_target_recreate, pHandle));
    return ph_device_per_frame_create(hDevice, *pHandle, &params);
}

/* A descriptor set per frame in flight, from the given pipeline's layout. */
static PhStatus _frame_set_create(PhDeviceHandle hDevice, void *userdata, uint32_t frameIndex, void *out)
{
    (void)frameIndex;
    return ph_device_descriptor_sets_allocate(hDevice, ((PhPipeline *)userdata)->pSetLayouts, 1, (PhDescriptorSet *)out);
}

static void _frame_set_destroy(PhDeviceHandle hDevice, void *resource)
{
    ph_device_descriptor_sets_free(hDevice, (PhDescriptorSet *)resource, 1);
}

static PhStatus _bloom_sets_create(PhDeviceHandle hDevice, void *userdata, uint32_t frameIndex, void *out)
{
    (void)frameIndex;
    ScenePipelines *pipelines = (ScenePipelines *)userdata;
    BloomSets      *sets      = (BloomSets *)out;
    for (uint32_t i = 0; i < BLOOM_LEVELS; i++)
        PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_allocate(hDevice, pipelines->bloomDown.pSetLayouts, 1, &sets->down[i]));
    for (uint32_t i = 0; i < BLOOM_LEVELS - 1; i++)
        PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_allocate(hDevice, pipelines->bloomUp.pSetLayouts, 1, &sets->up[i]));
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_allocate(hDevice, pipelines->exposure.pSetLayouts, 1, &sets->exposure));
    return ph_device_descriptor_sets_allocate(hDevice, pipelines->tonemap.pSetLayouts, 1, &sets->tonemap);
}

static void _bloom_sets_destroy(PhDeviceHandle hDevice, void *resource)
{
    BloomSets *sets = (BloomSets *)resource;
    ph_device_descriptor_sets_free(hDevice, sets->down, BLOOM_LEVELS);
    ph_device_descriptor_sets_free(hDevice, sets->up, BLOOM_LEVELS - 1);
    ph_device_descriptor_sets_free(hDevice, &sets->tonemap, 1);
    ph_device_descriptor_sets_free(hDevice, &sets->exposure, 1);
}

static PhStatus initFrameTargets(PhDeviceHandle hDevice, ScenePipelines *pipelines, FrameTargets *pOut)
{
    PhExtent2D extent;
    PH_CHECK(PH_LOG_ERROR, ph_device_extent_get(hDevice, &extent));
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1, &pOut->direct));
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1, &pOut->ambient));
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1, &pOut->reflection));
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, NORMAL_FORMAT, 1, &pOut->normal));
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, AO_FORMAT, 1, &pOut->ao));
    /* Bounce light is soft and blurred anyway: half resolution, a quarter of the cost. */
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, SSGI_DIVISOR, &pOut->gi));

    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->ssaoSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->ssaoSets, &pipelines->ssao));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->ssgiSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->ssgiSets, &pipelines->ssgi));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->compositeSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->compositeSets, &pipelines->composite));

    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1, &pOut->color));
    for (uint32_t i = 0; i < BLOOM_LEVELS; i++)
        PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 2u << i, &pOut->bloom[i]));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(BloomSets),
        _bloom_sets_create, _bloom_sets_destroy, NULL, &pOut->bloomSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->bloomSets, pipelines));

    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1, &pOut->taa));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->taaSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->taaSets, &pipelines->taa));

    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, VOLUMETRIC_DIVISOR, &pOut->volumetric));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->volumetricSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->volumetricSets, &pipelines->volumetric));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->volumetricApplySets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->volumetricApplySets, &pipelines->volumetricApply));

    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, SSR_DIVISOR, &pOut->ssr));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_register(hDevice, sizeof(PhDescriptorSet),
        _frame_set_create, _frame_set_destroy, NULL, &pOut->ssrSets));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(hDevice, pOut->ssrSets, &pipelines->ssr));
    /* A divisor this large always gives a 1x1 target. */
    PH_CHECK(PH_LOG_ERROR, _render_target_register(hDevice, extent, HDR_FORMAT, 1u << 30, &pOut->exposure));

    PhSamplerCreateInfo samplerInfo = {
        .magFilter    = VK_FILTER_NEAREST,
        .minFilter    = VK_FILTER_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_sampler_create(hDevice, &samplerInfo, &pOut->pointSampler));
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    return ph_device_sampler_create(hDevice, &samplerInfo, &pOut->linearSampler);
}

typedef struct MVP {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 cameraPosition;
    vec4 sunDirection;
    vec4 sunColor;
    mat4 lightViewProj;
    vec4 shadowParams;
    vec4 ambientColor;
    mat4 invProjection;
    vec4 displayParams;     /* x: display peak relative to SDR white, 1 for SDR */
    mat4 reprojection;      /* view space -> last frame's unjittered clip space */
    vec4 taaParams;         /* xy: projection jitter in NDC, z: frame number for noise */
    vec4 skySH[9];          /* sky light for diffuse ambient: convolved order-2 SH, rgb */
} MVP;

/* Descriptor bindings: the material's textures, then the shadow map. */
enum { MATERIAL_TEXTURE_BASE_COLOR, MATERIAL_TEXTURE_NORMAL, MATERIAL_TEXTURE_METALLIC_ROUGHNESS, MATERIAL_TEXTURE_COUNT };
#define SHADOW_MAP_BINDING MATERIAL_TEXTURE_COUNT
#define REFLECTION_MAP_BINDING (MATERIAL_TEXTURE_COUNT + 1)
#define LANTERN_SHADOW_BINDING (MATERIAL_TEXTURE_COUNT + 2)
#define DESCRIPTOR_IMAGE_COUNT (MATERIAL_TEXTURE_COUNT + 3)

typedef struct MVPDescriptorCreateParams {
    PhPipeline *pipeline;
    PhUBOPerFrame *uboPerFrame;
    PhImage *textureImages[DESCRIPTOR_IMAGE_COUNT];
    PhSampler *textureSamplers[DESCRIPTOR_IMAGE_COUNT];
} MVPDescriptorCreateParams;

typedef struct MVPData {
    MVP mvp;
    PhUBOPerFrame perFrameMVPUBO;
    PhImage whiteImage;
    PhImage flatNormalImage;
    PhSampler fallbackSampler;
    PhImage shadowImage;
    PhSampler shadowSampler;
    PhBuffer lightBuffer;
    uint32_t lightCount;
    bool hasSky;
    PhImage skyImage;
    PhSampler skySampler;
    PhDescriptorSet skySet;
    PhImage reflectionImage;    /* prefiltered sky; only with hasSky */
    GpuPointLight *lanterns;    /* CPU copy, with the shadow matrices */
    PhImage lanternShadowImage; /* only with lightCount > 0 */
    mat4 previousViewProj;  /* unjittered */
    uint32_t frameNumber;
} MVPData;

static float _halton(uint32_t index, uint32_t base)
{
    float result = 0.0f;
    float f      = 1.0f;
    for (; index > 0; index /= base)
    {
        f      /= (float)base;
        result += f * (float)(index % base);
    }
    return result;
}

static PhStatus _mvp_descriptor_create(PhDeviceHandle hDevice, void *userdata, uint32_t frameIndex, void *out)
{
    MVPDescriptorCreateParams *params = (MVPDescriptorCreateParams *)userdata;
    PhDescriptorSet *pSet = (PhDescriptorSet *)out;

    PhUBO *pUBO;
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get_at(hDevice, params->uboPerFrame->uboDataHandle, frameIndex, (void **)&pUBO));

    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_allocate(hDevice, params->pipeline->pSetLayouts, 1, pSet));

    VkDescriptorBufferInfo bufInfo = {
        .buffer = pUBO->ubo.buffer,
        .offset = 0,
        .range  = sizeof(MVP),
    };
    VkDescriptorImageInfo imageInfos[DESCRIPTOR_IMAGE_COUNT];
    PhDescriptorWrite writes[DESCRIPTOR_IMAGE_COUNT];
    for (uint32_t i = 0; i < DESCRIPTOR_IMAGE_COUNT; i++)
    {
        imageInfos[i] = (VkDescriptorImageInfo){
            .sampler     = *params->textureSamplers[i],
            .imageView   = params->textureImages[i]->defaultView,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        writes[i] = (PhDescriptorWrite){
            .set          = *pSet,
            .binding      = i,
            .arrayElement = 0,
            .type         = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .count        = 1,
            .pImageInfo   = &imageInfos[i],
        };
    }
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(hDevice, writes, PH_NUM_ELEMS(writes)));

    return PH_SUCCESS;
}

static void _mvp_descriptor_destroy(PhDeviceHandle hDevice, void *resource)
{
    PhDescriptorSet *pSet = (PhDescriptorSet *)resource;
    ph_device_descriptor_sets_free(hDevice, pSet, 1);
}

static PhStatus initMVP(PhDeviceHandle hDevice, PhPipeline *pipeline, PhMesh *meshes, uint32_t meshCount, MVPData *pOut)
{
    PhExtent2D screenDimensions;
    PH_CHECK(PH_LOG_ERROR, ph_device_extent_get(hDevice, &screenDimensions));

    glm_mat4_identity(pOut->mvp.model);

    glm_mat4_identity(pOut->mvp.view);
    glm_perspective(glm_rad(0.0f), (float)screenDimensions.width / (float)screenDimensions.height, 0.1f, 1000.0f, pOut->mvp.projection);
    pOut->mvp.projection[1][1] *= -1.0f;

    glm_vec4_copy((vec4)SUN_COLOR, pOut->mvp.sunColor);

    /* 1x1 stand-ins for textures a material doesn't have, matching glTF's defaults:
     * white for base colour and metallic-roughness (so the factors apply as-is),
     * and an unperturbed tangent-space normal. */
    PhImageCreateInfo imgInfo = {
        .width  = 1,
        .height = 1,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .usage  = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    const uint8_t white[4]      = { 255, 255, 255, 255 };
    const uint8_t flatNormal[4] = { 128, 128, 255, 255 };
    PH_CHECK(PH_LOG_ERROR, ph_device_image_create(hDevice, &imgInfo, &pOut->whiteImage));
    PH_CHECK(PH_LOG_ERROR, ph_device_image_upload(hDevice, white, sizeof(white), &pOut->whiteImage));
    PH_CHECK(PH_LOG_ERROR, ph_device_image_create(hDevice, &imgInfo, &pOut->flatNormalImage));
    PH_CHECK(PH_LOG_ERROR, ph_device_image_upload(hDevice, flatNormal, sizeof(flatNormal), &pOut->flatNormalImage));

    PhSamplerCreateInfo samplerInfo = {
        .magFilter        = VK_FILTER_LINEAR,
        .minFilter        = VK_FILTER_LINEAR,
        .addressModeU     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_TRUE,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_sampler_create(hDevice, &samplerInfo, &pOut->fallbackSampler));

    PhUBOCreateInfo createInfo = {
        .size = sizeof(pOut->mvp)
    };
    PH_CHECK(PH_LOG_ERROR, ph_ubo_per_frame_create(hDevice, &createInfo, &pOut->perFrameMVPUBO));

    for (uint32_t m = 0; m < meshCount; m++)
    {
        PhMesh *mesh = &meshes[m];
        for (uint32_t i = 0; i < mesh->materials.len; i++)
        {
            PhMaterial *mat = &mesh->materials.data[i];

            const unsigned textureTypes[MATERIAL_TEXTURE_COUNT] = {
                [MATERIAL_TEXTURE_BASE_COLOR]         = aiTextureType_DIFFUSE,
                [MATERIAL_TEXTURE_NORMAL]             = aiTextureType_NORMALS,
                [MATERIAL_TEXTURE_METALLIC_ROUGHNESS] = aiTextureType_METALNESS,
            };
            PhImage *fallbacks[MATERIAL_TEXTURE_COUNT] = {
                [MATERIAL_TEXTURE_BASE_COLOR]         = &pOut->whiteImage,
                [MATERIAL_TEXTURE_NORMAL]             = &pOut->flatNormalImage,
                [MATERIAL_TEXTURE_METALLIC_ROUGHNESS] = &pOut->whiteImage,
            };

            MVPDescriptorCreateParams descriptorParams = {
                .pipeline    = pipeline,
                .uboPerFrame = &pOut->perFrameMVPUBO,
                .textureImages[SHADOW_MAP_BINDING]   = &pOut->shadowImage,
                .textureSamplers[SHADOW_MAP_BINDING] = &pOut->shadowSampler,
                /* Without a sky, white scaled by ambientColor.w: uniform ambient reflections. */
                .textureImages[REFLECTION_MAP_BINDING]   = pOut->hasSky ? &pOut->reflectionImage : &pOut->whiteImage,
                .textureSamplers[REFLECTION_MAP_BINDING] = pOut->hasSky ? &pOut->skySampler : &pOut->fallbackSampler,
            /* Without lanterns the sun's map stands in; the shader never reads it then. */
            .textureImages[LANTERN_SHADOW_BINDING]   = pOut->lightCount ? &pOut->lanternShadowImage : &pOut->shadowImage,
            .textureSamplers[LANTERN_SHADOW_BINDING] = &pOut->shadowSampler,
            };
            for (uint32_t t = 0; t < MATERIAL_TEXTURE_COUNT; t++)
            {
                uint32_t handle = mat->textureHandles[textureTypes[t]];
                if (handle != PH_MATERIAL_NO_TEXTURE)
                {
                    descriptorParams.textureImages[t]   = &mat->textures.data[handle].image;
                    descriptorParams.textureSamplers[t] = &mat->textures.data[handle].imageSampler;
                }
                else
                {
                    descriptorParams.textureImages[t]   = fallbacks[t];
                    descriptorParams.textureSamplers[t] = &pOut->fallbackSampler;
                }
            }
            PH_CHECK(PH_LOG_ERROR,
                ph_device_per_frame_register(hDevice,
                    sizeof(PhDescriptorSet),
                    _mvp_descriptor_create,
                    _mvp_descriptor_destroy,
                    NULL,
                    &mat->descriptorHandle));
            PH_CHECK(PH_LOG_ERROR,
                ph_device_per_frame_create(hDevice, mat->descriptorHandle, &descriptorParams));
        }
    }

    return PH_SUCCESS;
}

static PhStatus createLanternLights(PhDeviceHandle hDevice, PhMesh *mesh, MVPData *pOut)
{
    GpuPointLight *lights = calloc(mesh->lights.len ? mesh->lights.len : 1, sizeof(GpuPointLight));
    PH_CHECK_OR_RETURN(PH_LOG_ERROR, lights != NULL, PH_ERR_OUT_OF_MEMORY);

    const float color[3] = LANTERN_COLOR;
    uint32_t    count    = 0;
    for (uint32_t i = 0; i < mesh->lights.len; i++)
    {
        PhLight *src = &mesh->lights.data[i];
        if (src->type != PH_LIGHT_TYPE_POINT || !src->name ||
            strncmp(src->name, LANTERN_LIGHT_PREFIX, strlen(LANTERN_LIGHT_PREFIX)) != 0)
            continue;
        GpuPointLight *dst = &lights[count++];
        for (int c = 0; c < 3; c++)
        {
            dst->position[c] = src->position[c];
            dst->color[c]    = color[c] * LANTERN_INTENSITY;
        }
        dst->radius = LANTERN_RADIUS;
    }

    /* Cube face matrices: 90-degree views along each axis, depth 0..1 out to the radius.
     * The shader picks the face by the dominant axis, so any up vector works. */
    static const float faceDirs[6][3] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } };
    static const float faceUps[6][3]  = { { 0, -1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 }, { 0, -1, 0 }, { 0, -1, 0 } };
    for (uint32_t i = 0; i < count; i++)
    {
        GpuPointLight *light = &lights[i];
        glm_vec4_copy((vec4){ (float)i, 1.0f / (float)count, 1.0f / (float)LANTERN_SHADOW_SIZE, 0.0f }, light->shadow);
        mat4 proj;
        glm_perspective_rh_zo(glm_rad(90.0f), 1.0f, LANTERN_SHADOW_NEAR, light->radius, proj);
        for (int f = 0; f < 6; f++)
        {
            vec3 eye = { light->position[0], light->position[1], light->position[2] };
            vec3 target;
            glm_vec3_add(eye, (float *)faceDirs[f], target);
            mat4 view;
            glm_lookat(eye, target, (float *)faceUps[f], view);
            glm_mat4_mul(proj, view, light->faceViewProj[f]);
        }
    }
    PH_LOG_INFO("Lantern lights: %u of the scene's %zu lights", count, (size_t)mesh->lights.len);

    pOut->lightCount = count;
    if (count > 0)
    {
        uint32_t size = count * (uint32_t)sizeof(GpuPointLight);
        PH_CHECK(PH_LOG_ERROR,
            ph_device_buffer_create(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT | PH_QUEUE_TYPE_TRANSFER_BIT, size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_SHARING_MODE_EXCLUSIVE, &pOut->lightBuffer, 0));
        PH_CHECK(PH_LOG_ERROR, ph_device_buffer_upload(hDevice, lights, size, pOut->lightBuffer));
    }
    pOut->lanterns = lights;    /* kept for rendering the shadow atlas */
    return PH_SUCCESS;
}

/* World direction of an equirectangular texel; the inverse of the mapping in sky.slang. */
static void _equirect_direction(float u, float v, vec3 out)
{
    float phi   = 2.0f * GLM_PIf * (u - 0.5f) - SKY_YAW;
    float theta = GLM_PIf * v;
    float s     = sinf(theta);
    out[0] = -s * cosf(phi);
    out[1] = cosf(theta);
    out[2] = -s * sinf(phi);
}

/* Finds the sun in an equirectangular sky: the brightness-weighted mean direction of
 * the upper-hemisphere texels within half the brightness of the brightest one. */
static bool _sky_sun_direction(const float *pixels, uint32_t width, uint32_t height, vec3 out)
{
    float maxLum = 0.0f;
    for (uint32_t y = 0; y < height / 2; y++)
        for (uint32_t x = 0; x < width; x++)
        {
            const float *p = &pixels[((size_t)y * width + x) * 4];
            maxLum = fmaxf(maxLum, 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]);
        }
    if (maxLum < SKY_SUN_MIN_RADIANCE)
        return false;

    vec3 sum = { 0.0f, 0.0f, 0.0f };
    for (uint32_t y = 0; y < height / 2; y++)
        for (uint32_t x = 0; x < width; x++)
        {
            const float *p   = &pixels[((size_t)y * width + x) * 4];
            float        lum = 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
            if (lum < 0.5f * maxLum)
                continue;
            vec3 dir;
            _equirect_direction(((float)x + 0.5f) / (float)width, ((float)y + 0.5f) / (float)height, dir);
            glm_vec3_muladds(dir, lum, sum);
        }
    if (glm_vec3_norm(sum) <= 0.0f)
        return false;
    glm_vec3_normalize_to(sum, out);
    return true;
}

static uint16_t _float_to_half(float f)
{
    if (!(f > 0.0f))
        return 0;           /* negative or NaN: radiance can't be */
    if (f >= 65504.0f)
        return 0x7BFF;      /* largest finite half */
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    int32_t  e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (e <= 0)
    {
        if (e < -10)
            return 0;
        return (uint16_t)((m | 0x800000) >> (uint32_t)(14 - e));   /* subnormal */
    }
    return (uint16_t)(((uint32_t)e << 10) | (m >> 13));
}

/* Loads the sky, uploads it as RGBA16F, and tints the ambient light with the average
 * colour of the upper hemisphere. Without a sky the ambient light stays white. */
/* ---- Sky reflection bake ------------------------------------------------- */

typedef struct EnvLevel {
    float   *rgb;
    uint32_t width;
    uint32_t height;
} EnvLevel;

/* Equirectangular direction <-> uv without the sky's yaw (the inverse of
 * _equirect_direction at yaw 0), matching sampleReflection in shading.slang. */
static void _env_direction(float u, float v, vec3 out)
{
    float phi   = 2.0f * GLM_PIf * (u - 0.5f);
    float theta = GLM_PIf * v;
    out[0] = -sinf(theta) * cosf(phi);
    out[1] = cosf(theta);
    out[2] = -sinf(theta) * sinf(phi);
}

/* uv in the sky image, which is rotated by SKY_YAW. */
static void _sky_uv(const vec3 d, float *pU, float *pV)
{
    float u = atan2f(-d[2], -d[0]) / (2.0f * GLM_PIf) + 0.5f + SKY_YAW / (2.0f * GLM_PIf);
    *pU = u - floorf(u);
    *pV = acosf(glm_clamp(d[1], -1.0f, 1.0f)) / GLM_PIf;
}

/* Bilinear, wrapping horizontally and clamped vertically. */
static void _env_sample(const EnvLevel *l, float u, float v, float out[3])
{
    float x  = u * (float)l->width - 0.5f, y = v * (float)l->height - 0.5f;
    float x0 = floorf(x), y0 = floorf(y);
    float fx = x - x0, fy = y - y0;
    out[0] = out[1] = out[2] = 0.0f;
    for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++)
        {
            int xi = ((int)x0 + dx) % (int)l->width;
            if (xi < 0)
                xi += (int)l->width;
            int yi = glm_clamp((int)y0 + dy, 0, (int)l->height - 1);
            float w = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
            const float *p = &l->rgb[((size_t)yi * l->width + (size_t)xi) * 3];
            for (int c = 0; c < 3; c++)
                out[c] += w * p[c];
        }
}

/* Trilinear over a mip pyramid. */
static void _env_sample_lod(const EnvLevel *mips, uint32_t count, const vec3 d, float lod, float out[3])
{
    float u, v;
    _sky_uv(d, &u, &v);
    lod = glm_clamp(lod, 0.0f, (float)(count - 1));
    uint32_t l0 = (uint32_t)lod, l1 = l0 + 1 < count ? l0 + 1 : l0;
    float    t  = lod - (float)l0;
    float a[3], b[3];
    _env_sample(&mips[l0], u, v, a);
    _env_sample(&mips[l1], u, v, b);
    for (int c = 0; c < 3; c++)
        out[c] = a[c] + (b[c] - a[c]) * t;
}

static float _radical_inverse(uint32_t bits)
{
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return (float)bits * 2.3283064365386963e-10f;
}

/* GGX prefilter of one direction (N = V = R), with filtered importance sampling (Křivánek
 * and Colbert, GPU Gems 3 ch. 20): each sample reads a blurrier source level where it
 * stands for a larger solid angle, which removes the noise of too few samples. */
static void _env_prefilter(const EnvLevel *mips, uint32_t count, const vec3 N, float roughness, float out[3])
{
    float alpha  = roughness * roughness;
    float a2     = alpha * alpha;
    float texelSolidAngle = 4.0f * GLM_PIf / (float)(mips[0].width * mips[0].height);

    vec3 up = { 0.0f, 1.0f, 0.0f }, T, B;
    if (fabsf(N[1]) > 0.999f)
        glm_vec3_copy((vec3){ 1.0f, 0.0f, 0.0f }, up);
    glm_vec3_cross(up, (float *)N, T);
    glm_vec3_normalize(T);
    glm_vec3_cross((float *)N, T, B);

    float sum[3] = { 0.0f, 0.0f, 0.0f }, weight = 0.0f;
    for (uint32_t i = 0; i < REFLECTION_SAMPLES; i++)
    {
        float xi0      = (float)i / (float)REFLECTION_SAMPLES;
        float xi1      = _radical_inverse(i);
        float phi      = 2.0f * GLM_PIf * xi0;
        float cosTheta = sqrtf((1.0f - xi1) / (1.0f + (a2 - 1.0f) * xi1));
        float sinTheta = sqrtf(1.0f - cosTheta * cosTheta);
        vec3  H;
        for (int c = 0; c < 3; c++)
            H[c] = T[c] * sinTheta * cosf(phi) + B[c] * sinTheta * sinf(phi) + N[c] * cosTheta;
        float NdotH = cosTheta;
        vec3  L;
        for (int c = 0; c < 3; c++)
            L[c] = 2.0f * NdotH * H[c] - N[c];
        float NdotL = glm_vec3_dot((float *)N, L);
        if (NdotL <= 0.0f)
            continue;

        /* pdf of L is D(h) / 4 with V = N; the sample covers 1 / (n * pdf) steradians. */
        float d   = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
        float D   = a2 / (GLM_PIf * d * d);
        float sampleSolidAngle = 1.0f / ((float)REFLECTION_SAMPLES * D * 0.25f + 1e-6f);
        float lod = roughness == 0.0f ? 0.0f : 0.5f * log2f(sampleSolidAngle / texelSolidAngle) + 1.0f;

        float c3[3];
        _env_sample_lod(mips, count, L, lod, c3);
        for (int c = 0; c < 3; c++)
            sum[c] += c3[c] * NdotL;
        weight += NdotL;
    }
    for (int c = 0; c < 3; c++)
        out[c] = weight > 0.0f ? sum[c] / weight : 0.0f;
}

/* Prefilters the sky into REFLECTION_LEVELS half-float RGBA levels, packed one after
 * another, and uploads them as one mipmapped image. */
/* Real spherical harmonics up to order 2, at unit direction n. */
static void _sh_basis(const vec3 n, float y[9])
{
    y[0] = 0.282095f;
    y[1] = 0.488603f * n[1];
    y[2] = 0.488603f * n[2];
    y[3] = 0.488603f * n[0];
    y[4] = 1.092548f * n[0] * n[1];
    y[5] = 1.092548f * n[1] * n[2];
    y[6] = 0.315392f * (3.0f * n[2] * n[2] - 1.0f);
    y[7] = 1.092548f * n[0] * n[2];
    y[8] = 0.546274f * (n[0] * n[0] - n[1] * n[1]);
}

/* Projects the sky onto order-2 SH and convolves it with the cosine lobe (Ramamoorthi and
 * Hanrahan, "An Efficient Representation for Irradiance Environment Maps"), divided by
 * pi: evaluated at a normal, it gives the radiance of a uniform sky that would light a
 * surface facing that way the same. */
static void _sky_sh(const EnvLevel *level, float out[9][3])
{
    double sum[9][3] = { { 0 } };
    for (uint32_t y = 0; y < level->height; y++)
    {
        float v = ((float)y + 0.5f) / (float)level->height;
        float solidAngle = (2.0f * GLM_PIf / (float)level->width) * (GLM_PIf / (float)level->height) * sinf(GLM_PIf * v);
        for (uint32_t x = 0; x < level->width; x++)
        {
            vec3 dir;
            _equirect_direction(((float)x + 0.5f) / (float)level->width, v, dir);
            float basis[9];
            _sh_basis(dir, basis);
            const float *p = &level->rgb[((size_t)y * level->width + x) * 3];
            for (int k = 0; k < 9; k++)
                for (int c = 0; c < 3; c++)
                    sum[k][c] += (double)(p[c] * basis[k] * solidAngle);
        }
    }
    const float band[9] = { 1.0f, 2.0f / 3.0f, 2.0f / 3.0f, 2.0f / 3.0f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
    for (int k = 0; k < 9; k++)
        for (int c = 0; c < 3; c++)
            out[k][c] = (float)sum[k][c] * band[k];  /* A_l / pi */
}

static PhStatus _reflection_bake(PhDeviceHandle hDevice, const float *pixels, uint32_t width, uint32_t height, PhImage *pOut,
                                 float sh[9][3])
{
    double start = glfwGetTime();

    /* Source pyramid: the sky box-filtered to twice the reflection width, then halved. */
    EnvLevel mips[16] = { 0 };
    uint32_t mipCount = 0;
    uint32_t baseW = 2 * REFLECTION_WIDTH < width ? 2 * REFLECTION_WIDTH : width;
    uint32_t baseH = baseW / 2 < height ? baseW / 2 : height;
    PhStatus status = PH_SUCCESS;
    mips[0] = (EnvLevel){ calloc((size_t)baseW * baseH * 3, sizeof(float)), baseW, baseH };
    PH_CHECK_OR_RETURN(PH_LOG_ERROR, mips[0].rgb != NULL, PH_ERR_OUT_OF_MEMORY);
    mipCount = 1;
    for (uint32_t y = 0; y < baseH; y++)
        for (uint32_t x = 0; x < baseW; x++)
        {
            uint32_t sx0 = x * width / baseW, sx1 = (x + 1) * width / baseW;
            uint32_t sy0 = y * height / baseH, sy1 = (y + 1) * height / baseH;
            float   *dst = &mips[0].rgb[((size_t)y * baseW + x) * 3];
            for (uint32_t sy = sy0; sy < sy1; sy++)
                for (uint32_t sx = sx0; sx < sx1; sx++)
                    for (int c = 0; c < 3; c++)
                        dst[c] += fminf(pixels[((size_t)sy * width + sx) * 4 + c], REFLECTION_MAX_RADIANCE);
            for (int c = 0; c < 3; c++)
                dst[c] /= (float)((sx1 - sx0) * (sy1 - sy0));
        }
    _sky_sh(&mips[0], sh);  /* without the sun, like the reflections: the sun light covers it */

    while (mipCount < PH_NUM_ELEMS(mips) && mips[mipCount - 1].width >= 8 && mips[mipCount - 1].height >= 4)
    {
        const EnvLevel *src = &mips[mipCount - 1];
        EnvLevel        dst = { calloc((size_t)(src->width / 2) * (src->height / 2) * 3, sizeof(float)), src->width / 2, src->height / 2 };
        if (!dst.rgb)
        {
            status = PH_ERR_OUT_OF_MEMORY;
            goto cleanup;
        }
        for (uint32_t y = 0; y < dst.height; y++)
            for (uint32_t x = 0; x < dst.width; x++)
                for (int c = 0; c < 3; c++)
                    dst.rgb[((size_t)y * dst.width + x) * 3 + c] = 0.25f *
                        (src->rgb[((size_t)(2 * y) * src->width + 2 * x) * 3 + c] +
                         src->rgb[((size_t)(2 * y) * src->width + 2 * x + 1) * 3 + c] +
                         src->rgb[((size_t)(2 * y + 1) * src->width + 2 * x) * 3 + c] +
                         src->rgb[((size_t)(2 * y + 1) * src->width + 2 * x + 1) * 3 + c]);
        mips[mipCount++] = dst;
    }

    /* Output levels, packed. */
    uint64_t offsets[REFLECTION_LEVELS];
    size_t   totalTexels = 0;
    uint32_t outW = REFLECTION_WIDTH < baseW ? REFLECTION_WIDTH : baseW;
    for (uint32_t l = 0; l < REFLECTION_LEVELS; l++)
    {
        uint32_t w = outW >> l ? outW >> l : 1, h = (outW / 2) >> l ? (outW / 2) >> l : 1;
        offsets[l]   = totalTexels * 4 * sizeof(uint16_t);
        totalTexels += (size_t)w * h;
    }
    uint16_t *halves = malloc(totalTexels * 4 * sizeof(uint16_t));
    if (!halves)
    {
        status = PH_ERR_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (uint32_t l = 0; l < REFLECTION_LEVELS; l++)
    {
        uint32_t  w = outW >> l ? outW >> l : 1, h = (outW / 2) >> l ? (outW / 2) >> l : 1;
        float     roughness = (float)l / (float)(REFLECTION_LEVELS - 1);
        uint16_t *dst = halves + offsets[l] / sizeof(uint16_t);
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++)
            {
                vec3 N;
                _env_direction(((float)x + 0.5f) / (float)w, ((float)y + 0.5f) / (float)h, N);
                float c3[3];
                if (l == 0)
                    _env_sample_lod(mips, mipCount, N, log2f((float)baseW / (float)w), c3);
                else
                    _env_prefilter(mips, mipCount, N, roughness, c3);
                uint16_t *h4 = &dst[((size_t)y * w + x) * 4];
                for (int c = 0; c < 3; c++)
                    h4[c] = _float_to_half(c3[c]);
                h4[3] = 0x3C00;
            }
    }

    PhImageCreateInfo info = {
        .width     = outW,
        .height    = outW / 2,
        .mipLevels = REFLECTION_LEVELS,
        .format    = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage     = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling    = VK_IMAGE_TILING_OPTIMAL,
    };
    status = ph_device_image_create(hDevice, &info, pOut);
    if (status == PH_SUCCESS)
        status = ph_device_image_upload_levels(hDevice, halves, (uint32_t)(totalTexels * 4 * sizeof(uint16_t)),
                                               offsets, REFLECTION_LEVELS, pOut);
    free(halves);
    if (status == PH_SUCCESS)
        PH_LOG_INFO("Sky reflections: %u levels from %ux%u, baked in %.0f ms", REFLECTION_LEVELS, outW, outW / 2,
                    (glfwGetTime() - start) * 1000.0);

cleanup:
    for (uint32_t i = 0; i < mipCount; i++)
        free(mips[i].rgb);
    return status;
}

static PhStatus loadSky(PhDeviceHandle hDevice, PhPipeline *skyPipeline, MVPData *pOut)
{
    glm_vec4_copy((vec4){ AMBIENT_INTENSITY, AMBIENT_INTENSITY, AMBIENT_INTENSITY, REFLECTION_INTENSITY * AMBIENT_INTENSITY },
                  pOut->mvp.ambientColor);
    /* Without a sky: uniform grey sky light. */
    for (int k = 0; k < 9; k++)
        glm_vec4_zero(pOut->mvp.skySH[k]);
    float dc = AMBIENT_INTENSITY / 0.282095f;
    glm_vec4_copy((vec4){ dc, dc, dc, 0.0f }, pOut->mvp.skySH[0]);
    pOut->hasSky = false;

    float   *pixels = NULL;
    uint32_t width = 0, height = 0;
    if (ph_hdr_image_load(SKY_PATH, &pixels, &width, &height) != PH_SUCCESS)
    {
        PH_LOG_WARN("No sky: %s didn't load", SKY_PATH);
        return PH_SUCCESS;
    }

    size_t    texelCount = (size_t)width * height;
    uint16_t *halves     = malloc(texelCount * 4 * sizeof(uint16_t));
    if (!halves)
    {
        ph_hdr_image_free(pixels);
        return PH_ERR_OUT_OF_MEMORY;
    }

    double sum[3] = { 0.0, 0.0, 0.0 }, weight = 0.0;
    double clampedLuminance = 0.0;  /* as the reflection map sees the sky: without the sun */
    for (uint32_t y = 0; y < height; y++)
    {
        /* Rows above the horizon, weighted by the solid angle each covers. */
        double w = y < height / 2 ? sin(((double)y + 0.5) / height * GLM_PI) : 0.0;
        for (uint32_t x = 0; x < width; x++)
        {
            const float *p = &pixels[((size_t)y * width + x) * 4];
            uint16_t    *h = &halves[((size_t)y * width + x) * 4];
            for (int c = 0; c < 3; c++)
            {
                h[c] = _float_to_half(p[c]);
                sum[c] += w * p[c];
            }
            clampedLuminance += w * (0.2126 * fmin(p[0], REFLECTION_MAX_RADIANCE) + 0.7152 * fmin(p[1], REFLECTION_MAX_RADIANCE) +
                                     0.0722 * fmin(p[2], REFLECTION_MAX_RADIANCE));
            h[3] = 0x3C00;  /* 1.0 */
            weight += w;
        }
    }

    vec3 sunDir;
    if (_sky_sun_direction(pixels, width, height, sunDir))
    {
        glm_vec4_copy((vec4){ sunDir[0], sunDir[1], sunDir[2], 0.0f }, pOut->mvp.sunDirection);
        PH_LOG_INFO("Sun from the sky: %.1f degrees up, direction (%.3f, %.3f, %.3f)",
                    glm_deg(asinf(sunDir[1])), sunDir[0], sunDir[1], sunDir[2]);
    }
    else
    {
        PH_LOG_WARN("No sun visible in %s; using SUN_DIRECTION", SKY_PATH);
    }
    float    sh[9][3];
    PhStatus bakeStatus = _reflection_bake(hDevice, pixels, width, height, &pOut->reflectionImage, sh);
    ph_hdr_image_free(pixels);
    if (bakeStatus != PH_SUCCESS)
    {
        free(halves);
        PH_CHECK(PH_LOG_ERROR, bakeStatus);
    }

    float avg[3] = { (float)(sum[0] / weight), (float)(sum[1] / weight), (float)(sum[2] / weight) };
    float luminance = 0.2126f * avg[0] + 0.7152f * avg[1] + 0.0722f * avg[2];
    if (luminance > 0.0f)
    {
        for (int c = 0; c < 3; c++)
            pOut->mvp.ambientColor[c] = AMBIENT_INTENSITY * avg[c] / luminance;
    }
    if (clampedLuminance > 0.0)
    {
        /* Both scaled so the open sky's average becomes AMBIENT_INTENSITY: the scene is
         * mostly enclosed, which the screen-space passes can't account for. */
        float scale = (float)(AMBIENT_INTENSITY / (clampedLuminance / weight));
        pOut->mvp.ambientColor[3] = REFLECTION_INTENSITY * scale;
        for (int k = 0; k < 9; k++)
            glm_vec4_copy((vec4){ sh[k][0] * scale, sh[k][1] * scale, sh[k][2] * scale, 0.0f }, pOut->mvp.skySH[k]);
        vec3 up = { 0.0f, 1.0f, 0.0f }, down = { 0.0f, -1.0f, 0.0f };
        float yUp[9], yDown[9];
        _sh_basis(up, yUp);
        _sh_basis(down, yDown);
        float lu[3] = { 0 }, ld[3] = { 0 };
        for (int k = 0; k < 9; k++)
            for (int c = 0; c < 3; c++)
            {
                lu[c] += pOut->mvp.skySH[k][c] * yUp[k];
                ld[c] += pOut->mvp.skySH[k][c] * yDown[k];
            }
        PH_LOG_INFO("Sky light: facing up (%.3f, %.3f, %.3f), facing down (%.3f, %.3f, %.3f)",
                    lu[0], lu[1], lu[2], ld[0], ld[1], ld[2]);
    }
    PH_LOG_INFO("Sky: %ux%u, average upper-hemisphere radiance (%.2f, %.2f, %.2f)", width, height, avg[0], avg[1], avg[2]);

    PhImageCreateInfo imageInfo = {
        .width  = width,
        .height = height,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage  = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    PhStatus status = ph_device_image_create(hDevice, &imageInfo, &pOut->skyImage);
    if (status == PH_SUCCESS)
        status = ph_device_image_upload(hDevice, halves, (uint32_t)(texelCount * 4 * sizeof(uint16_t)), &pOut->skyImage);
    free(halves);
    PH_CHECK(PH_LOG_ERROR, status);

    PhSamplerCreateInfo samplerInfo = {
        .magFilter    = VK_FILTER_LINEAR,
        .minFilter    = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_sampler_create(hDevice, &samplerInfo, &pOut->skySampler));

    /* The sky never changes, so one descriptor set serves every frame. */
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_allocate(hDevice, skyPipeline->pSetLayouts, 1, &pOut->skySet));
    VkDescriptorImageInfo skyImageInfo = {
        .sampler     = pOut->skySampler,
        .imageView   = pOut->skyImage.defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    PhDescriptorWrite write = {
        .set        = pOut->skySet,
        .binding    = 0,
        .type       = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .count      = 1,
        .pImageInfo = &skyImageInfo,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(hDevice, &write, 1));

    pOut->hasSky = true;
    return PH_SUCCESS;
}

/* Scene-specific glow for the lantern bulbs and glass, which have no emissive data. */
static void _material_emissive(const PhMaterial *mat, vec4 out);
static VkImageMemoryBarrier _image_barrier(VkImage image, VkImageAspectFlags aspect,
                                           VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                                           VkImageLayout oldLayout, VkImageLayout newLayout);

/* Distance from p to the nearest point of a box. */
static float _aabb_distance(const vec3 boxMin, const vec3 boxMax, const float p[3])
{
    float d2 = 0.0f;
    for (int c = 0; c < 3; c++)
    {
        float v = glm_clamp(p[c], boxMin[c], boxMax[c]) - p[c];
        d2 += v * v;
    }
    return sqrtf(d2);
}

/* Renders every lantern's cube shadow map into one atlas, once. Each face draws only
 * the chunks in the lantern's reach and the face's view. Blended and glowing surfaces
 * (the glass and the bulb around the light) cast no shadow. */
static PhStatus renderLanternShadows(PhDeviceHandle hDevice, PhPipeline *pipeline, PhMesh *meshes, uint32_t meshCount, MVPData *pOut)
{
    if (pOut->lightCount == 0)
        return PH_SUCCESS;
    double   start  = glfwGetTime();
    uint32_t width  = 6 * LANTERN_SHADOW_SIZE;
    uint32_t height = pOut->lightCount * LANTERN_SHADOW_SIZE;
    PhImageCreateInfo imageInfo = {
        .width  = width,
        .height = height,
        .format = SHADOW_FORMAT,
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_image_create(hDevice, &imageInfo, &pOut->lanternShadowImage));

    PhCommandBuffer cmd = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_device_command_buffer_create(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, 1, &cmd));
    VkCommandBufferBeginInfo beginInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    PH_VK_CHECK(PH_LOG_ERROR, vkBeginCommandBuffer(cmd, &beginInfo));

    VkImageMemoryBarrier toAttachment = _image_barrier(pOut->lanternShadowImage.image, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, NULL, 0, NULL, 1, &toAttachment);

    VkRenderingAttachmentInfo depthAttachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = pOut->lanternShadowImage.defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 1.0f } },
    };
    VkRenderingInfo renderingInfo = {
        .sType            = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea       = { .extent = { width, height } },
        .layerCount       = 1,
        .pDepthAttachment = &depthAttachment,
    };
    vkCmdBeginRendering(cmd, &renderingInfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);

    uint64_t triangles = 0;
    for (uint32_t i = 0; i < pOut->lightCount; i++)
    {
        const GpuPointLight *light = &pOut->lanterns[i];
        for (uint32_t f = 0; f < 6; f++)
        {
            VkViewport viewport = {
                .x = (float)(f * LANTERN_SHADOW_SIZE), .y = (float)(i * LANTERN_SHADOW_SIZE),
                .width = (float)LANTERN_SHADOW_SIZE, .height = (float)LANTERN_SHADOW_SIZE, .maxDepth = 1.0f,
            };
            VkRect2D scissor = {
                .offset = { (int32_t)(f * LANTERN_SHADOW_SIZE), (int32_t)(i * LANTERN_SHADOW_SIZE) },
                .extent = { LANTERN_SHADOW_SIZE, LANTERN_SHADOW_SIZE },
            };
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vec4 planes[6];
            glm_frustum_planes((vec4 *)light->faceViewProj[f], planes);

            for (uint32_t m = 0; m < meshCount; m++)
            {
                PhMesh        *mesh = &meshes[m];
                ShadowPushData push = { .deviceVertexBufferAddress = mesh->gpuVertexBuffer.deviceAddress };
                glm_mat4_copy((vec4 *)light->faceViewProj[f], push.lightViewProj);
                vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
                vkCmdBindIndexBuffer(cmd, mesh->gpuIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                for (uint32_t s = 0; s < mesh->subMeshes.len; s++)
                {
                    PhSubMesh  *sub = &mesh->subMeshes.data[s];
                    PhMaterial *mat = &mesh->materials.data[sub->materialHandle];
                    vec4 glow;
                    _material_emissive(mat, glow);
                    if (mat->alphaMode == PH_ALPHA_MODE_BLEND || glow[0] + glow[1] + glow[2] > 0.0f)
                        continue;
                    if (_aabb_distance(sub->boundsMin, sub->boundsMax, light->position) > light->radius)
                        continue;
                    vec3 box[2];
                    glm_vec3_copy(sub->boundsMin, box[0]);
                    glm_vec3_copy(sub->boundsMax, box[1]);
                    if (!glm_aabb_frustum(box, planes))
                        continue;
                    vkCmdDrawIndexed(cmd, sub->numIndices, 1, sub->indicesHandle, 0, 0);
                    triangles += sub->numIndices / 3;
                }
            }
        }
    }
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier toSampled = _image_barrier(pOut->lanternShadowImage.image, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, NULL, 0, NULL, 1, &toSampled);
    PH_VK_CHECK(PH_LOG_ERROR, vkEndCommandBuffer(cmd));

    VkSubmitInfo submitInfo = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &cmd,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_queue_submit(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, &submitInfo));
    PH_CHECK(PH_LOG_ERROR, ph_device_wait_idle(hDevice));
    PH_CHECK(PH_LOG_ERROR, ph_device_command_buffer_destroy(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, 1, &cmd));
    PH_LOG_INFO("Lantern shadows: %u cube maps of %u px faces in a %ux%u atlas, %.1fM triangles, %.0f ms",
                pOut->lightCount, LANTERN_SHADOW_SIZE, width, height, (double)triangles / 1e6, (glfwGetTime() - start) * 1000.0);
    return PH_SUCCESS;
}

static void _material_emissive(const PhMaterial *mat, vec4 out)
{
    const float color[3] = LANTERN_COLOR;
    float       glow     = 0.0f;
    if (mat->name && strcmp(mat->name, "light_bulb") == 0)
        glow = LANTERN_BULB_GLOW;
    else if (mat->name && strcmp(mat->name, "lamp_glass_01") == 0)
        glow = LANTERN_GLASS_GLOW;
    glm_vec4_copy((vec4){ color[0] * glow, color[1] * glow, color[2] * glow, 0.0f }, out);
}

/* Orthographic sun camera covering the whole mesh. */
static void _light_view_proj(const PhMesh *mesh, const vec4 sunDirection, mat4 out, float *pTexelWorldSize)
{
    vec3 center;
    glm_vec3_center((float *)mesh->boundsMin, (float *)mesh->boundsMax, center);
    float radius = glm_vec3_distance((float *)mesh->boundsMin, (float *)mesh->boundsMax) * 0.5f;

    vec3 toSun = { sunDirection[0], sunDirection[1], sunDirection[2] };
    glm_vec3_normalize(toSun);
    vec3 eye;
    glm_vec3_scale(toSun, radius * 2.0f, eye);
    glm_vec3_add(center, eye, eye);

    mat4 view;
    glm_lookat(eye, center, (vec3){ 0.0f, 1.0f, 0.0f }, view);

    vec3 lo = { FLT_MAX, FLT_MAX, FLT_MAX };
    vec3 hi = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    for (int i = 0; i < 8; i++)
    {
        vec3 corner = {
            (i & 1) ? mesh->boundsMax[0] : mesh->boundsMin[0],
            (i & 2) ? mesh->boundsMax[1] : mesh->boundsMin[1],
            (i & 4) ? mesh->boundsMax[2] : mesh->boundsMin[2],
        };
        vec3 p;
        glm_mat4_mulv3(view, corner, 1.0f, p);
        glm_vec3_minv(lo, p, lo);
        glm_vec3_maxv(hi, p, hi);
    }

    /* The view looks down -Z, so the nearest point has the largest z. Vulkan depth is 0..1. */
    mat4 proj;
    glm_ortho_rh_zo(lo[0], hi[0], lo[1], hi[1], -hi[2] - 1.0f, -lo[2] + 1.0f, proj);
    glm_mat4_mul(proj, view, out);
    *pTexelWorldSize = fmaxf(hi[0] - lo[0], hi[1] - lo[1]) / (float)SHADOW_MAP_SIZE;
}

/* The scene and the sun don't move, so the shadow map is rendered once at startup. */
/* The shadow map covers the first mesh, which holds the building; the others sit inside it. */
static PhStatus renderShadowMap(PhDeviceHandle hDevice, PhPipeline *pipeline, PhMesh *meshes, uint32_t meshCount, MVPData *pOut)
{
    float texelWorldSize;
    _light_view_proj(&meshes[0], pOut->mvp.sunDirection, pOut->mvp.lightViewProj, &texelWorldSize);
    glm_vec4_copy((vec4){ texelWorldSize, 1.0f / (float)SHADOW_MAP_SIZE, 0.0f, 0.0f }, pOut->mvp.shadowParams);
    PH_LOG_INFO("Shadow map: %dx%d, %.1f cm per texel", SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, texelWorldSize * 100.0f);

    PhImageCreateInfo imageInfo = {
        .width  = SHADOW_MAP_SIZE,
        .height = SHADOW_MAP_SIZE,
        .format = SHADOW_FORMAT,
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_image_create(hDevice, &imageInfo, &pOut->shadowImage));

    PhSamplerCreateInfo samplerInfo = {
        .magFilter     = VK_FILTER_LINEAR,
        .minFilter     = VK_FILTER_LINEAR,
        .addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp     = VK_COMPARE_OP_LESS_OR_EQUAL,
        .borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_sampler_create(hDevice, &samplerInfo, &pOut->shadowSampler));

    PhCommandBuffer cmd = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_device_command_buffer_create(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, 1, &cmd));
    VkCommandBufferBeginInfo beginInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    PH_VK_CHECK(PH_LOG_ERROR, vkBeginCommandBuffer(cmd, &beginInfo));

    VkImageSubresourceRange depthRange = {
        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
        .levelCount = 1,
        .layerCount = 1,
    };
    VkImageMemoryBarrier toAttachment = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask       = 0,
        .dstAccessMask       = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout           = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = pOut->shadowImage.image,
        .subresourceRange    = depthRange,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, NULL, 0, NULL, 1, &toAttachment);

    VkRenderingAttachmentInfo depthAttachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = pOut->shadowImage.defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 1.0f } },
    };
    VkExtent2D extent = { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE };
    VkRenderingInfo renderingInfo = {
        .sType            = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea       = { .extent = extent },
        .layerCount       = 1,
        .pDepthAttachment = &depthAttachment,
    };
    vkCmdBeginRendering(cmd, &renderingInfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);
    VkViewport viewport = { .width = (float)SHADOW_MAP_SIZE, .height = (float)SHADOW_MAP_SIZE, .maxDepth = 1.0f };
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor = { .extent = extent };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    for (uint32_t m = 0; m < meshCount; m++)
    {
        PhMesh        *mesh = &meshes[m];
        ShadowPushData push = { .deviceVertexBufferAddress = mesh->gpuVertexBuffer.deviceAddress };
        glm_mat4_copy(pOut->mvp.lightViewProj, push.lightViewProj);
        vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        vkCmdBindIndexBuffer(cmd, mesh->gpuIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t s = 0; s < mesh->subMeshes.len; s++)
        {
            /* Blended surfaces (decals, glass) don't cast shadows. Masked ones cast
             * shadows from their whole geometry, as the shadow pass doesn't sample textures. */
            PhSubMesh *sub = &mesh->subMeshes.data[s];
            if (mesh->materials.data[sub->materialHandle].alphaMode == PH_ALPHA_MODE_BLEND)
                continue;
            vkCmdDrawIndexed(cmd, sub->numIndices, 1, sub->indicesHandle, 0, 0);
        }
    }
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier toSampled = toAttachment;
    toSampled.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toSampled.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toSampled.oldLayout     = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    toSampled.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, NULL, 0, NULL, 1, &toSampled);
    PH_VK_CHECK(PH_LOG_ERROR, vkEndCommandBuffer(cmd));

    VkSubmitInfo submitInfo = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &cmd,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_queue_submit(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, &submitInfo));
    PH_CHECK(PH_LOG_ERROR, ph_device_wait_idle(hDevice));
    PH_CHECK(PH_LOG_ERROR, ph_device_command_buffer_destroy(hDevice, PH_QUEUE_TYPE_GRAPHICS_BIT, 1, &cmd));
    return PH_SUCCESS;
}

static PhStatus updateMVP(PhDeviceHandle hDevice, MVPData *pData, uint32_t frameIdx)
{
    PhExtent2D screenDimensions;
    PH_CHECK(PH_LOG_ERROR, ph_device_extent_get(hDevice, &screenDimensions));

    glm_mat4_identity(pData->mvp.model);

    mat4 invView;
    glm_mat4_inv(pData->mvp.view, invView);
    glm_vec4_copy(invView[3], pData->mvp.cameraPosition);

    glm_perspective(glm_rad(90.0f), (float)screenDimensions.width / (float)screenDimensions.height, 0.1f, 1000.0f, pData->mvp.projection);
    pData->mvp.projection[1][1] *= -1.0f;

    /* Reprojection for TAA, from unjittered matrices on both frames. */
    mat4 viewProj;
    glm_mat4_mul(pData->mvp.projection, pData->mvp.view, viewProj);
    if (pData->frameNumber == 0)
        glm_mat4_copy(viewProj, pData->previousViewProj);
    glm_mat4_mul(pData->previousViewProj, invView, pData->mvp.reprojection);
    glm_mat4_copy(viewProj, pData->previousViewProj);

    /* Sub-pixel jitter: shifts NDC by (jx, jy) by adding jitter * w to clip x and y. */
    float jx = 0.0f, jy = 0.0f;
    if (TAA_ENABLED)
    {
        uint32_t sample = pData->frameNumber % TAA_JITTER_SAMPLES + 1;
        jx = (_halton(sample, 2) - 0.5f) * 2.0f / (float)screenDimensions.width;
        jy = (_halton(sample, 3) - 0.5f) * 2.0f / (float)screenDimensions.height;
        for (int c = 0; c < 4; c++)
        {
            pData->mvp.projection[c][0] += jx * pData->mvp.projection[c][3];
            pData->mvp.projection[c][1] += jy * pData->mvp.projection[c][3];
        }
    }
    glm_vec4_copy((vec4){ jx, jy, (float)(pData->frameNumber % 64), 0.0f }, pData->mvp.taaParams);
    pData->frameNumber++;
    glm_mat4_inv(pData->mvp.projection, pData->mvp.invProjection);

    PhUBO *pUBO;
    PH_CHECK(PH_LOG_ERROR, ph_ubo_per_frame_get(hDevice, &pData->perFrameMVPUBO, &pUBO));
    memcpy(pUBO->ubo.hostPtr, &pData->mvp, sizeof(pData->mvp));

    return PH_SUCCESS;
}

/* Per-frame draw counts, reported with the FPS. */
typedef struct DrawStats {
    uint32_t chunksDrawn;
    uint32_t chunksCulled;
    uint64_t triangles;
    uint32_t lodHistogram[PH_MESH_MAX_LODS];
} DrawStats;

static DrawStats g_drawStats;

typedef struct ViewCull {
    vec4  planes[6];
    vec3  cameraPosition;
    float pixelsPerUnit;    /* screen pixels covered by one world unit at distance 1 */
} ViewCull;

static void _view_cull_init(const MVPData *pMVP, VkExtent2D extent, ViewCull *out)
{
    mat4 viewProj;
    glm_mat4_mul((vec4 *)pMVP->mvp.projection, (vec4 *)pMVP->mvp.view, viewProj);
    glm_frustum_planes(viewProj, out->planes);
    glm_vec3_copy((float *)pMVP->mvp.cameraPosition, out->cameraPosition);
    out->pixelsPerUnit = fabsf(pMVP->mvp.projection[1][1]) * 0.5f * (float)extent.height;
}

/* Returns the LOD to draw, or -1 if the chunk is outside the view. */
static int _submesh_lod(const ViewCull *view, const PhSubMesh *sub)
{
    vec3 box[2];
    glm_vec3_copy((float *)sub->boundsMin, box[0]);
    glm_vec3_copy((float *)sub->boundsMax, box[1]);
    if (!glm_aabb_frustum(box, (vec4 *)view->planes))
        return -1;

    /* Distance to the nearest point of the box: conservative for every triangle in it. */
    vec3 nearest;
    for (int c = 0; c < 3; c++)
        nearest[c] = glm_clamp(view->cameraPosition[c], box[0][c], box[1][c]);
    float distance = glm_vec3_distance(nearest, (float *)view->cameraPosition);
    if (distance <= 0.0f)
        return 0;

    int lod = 0;
    for (uint32_t l = 1; l < sub->lodCount; l++)
        if (sub->lods[l].error * view->pixelsPerUnit / distance <= LOD_PIXEL_ERROR)
            lod = (int)l;
    return lod;
}

static PhStatus _draw_submesh(PhDeviceHandle device, VkCommandBuffer buffer, PhPipeline *pipeline, PhPipeline **ppBound,
                              PhMesh *mesh, uint32_t subMeshIndex, uint32_t lod, PushData *pPushData)
{
    PhSubMesh  *sub = &mesh->subMeshes.data[subMeshIndex];
    PhMaterial *mat = &mesh->materials.data[sub->materialHandle];

    if (*ppBound != pipeline)
    {
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);
        *ppBound = pipeline;
    }

    PhDescriptorSet *pSet;
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, mat->descriptorHandle, (void **)&pSet));
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->layout, 0, 1, pSet, 0, NULL);

    glm_vec4_copy(mat->baseColorFactor, pPushData->baseColorFactor);
    pPushData->metallicFactor  = mat->metallicFactor;
    pPushData->roughnessFactor = mat->roughnessFactor;
    pPushData->alphaCutoff     = mat->alphaCutoff;
    pPushData->alphaMode       = (uint32_t)mat->alphaMode;
    _material_emissive(mat, pPushData->emissive);
    vkCmdPushConstants(buffer, pipeline->layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), pPushData);
    vkCmdDrawIndexed(buffer, sub->lods[lod].indexCount, 1, sub->lods[lod].indexOffset, 0, 0);
    g_drawStats.chunksDrawn++;
    g_drawStats.triangles += sub->lods[lod].indexCount / 3;
    g_drawStats.lodHistogram[lod]++;
    return PH_SUCCESS;
}

typedef struct BlendDraw {
    uint32_t mesh;
    uint32_t subMesh;
    uint32_t lod;
    float    distanceSq;
} BlendDraw;

static int _blend_draw_far_first(const void *a, const void *b)
{
    float da = ((const BlendDraw *)a)->distanceSq;
    float db = ((const BlendDraw *)b)->distanceSq;
    return (da < db) - (da > db);
}

static VkImageMemoryBarrier _image_barrier(VkImage image, VkImageAspectFlags aspect,
                                           VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                                           VkImageLayout oldLayout, VkImageLayout newLayout)
{
    return (VkImageMemoryBarrier){
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask       = srcAccess,
        .dstAccessMask       = dstAccess,
        .oldLayout           = oldLayout,
        .newLayout           = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = image,
        .subresourceRange    = { .aspectMask = aspect, .levelCount = 1, .layerCount = 1 },
    };
}

static VkRenderingAttachmentInfo _color_attachment(PhImage *image, VkAttachmentLoadOp loadOp)
{
    return (VkRenderingAttachmentInfo){
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = image->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp      = loadOp,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
    };
}

static void _set_viewport(VkCommandBuffer buffer, VkExtent2D extent)
{
    VkViewport viewport = { .width = (float)extent.width, .height = (float)extent.height, .maxDepth = 1.0f };
    vkCmdSetViewport(buffer, 0, 1, &viewport);
    VkRect2D scissor = { .extent = extent };
    vkCmdSetScissor(buffer, 0, 1, &scissor);
}

/* Points this frame's SSAO, SSGI and composite descriptor sets at this frame's targets. */
static PhStatus _post_sets_write(PhDeviceHandle device, FrameTargets *targets, PhImage *depthImage,
                                 RenderTarget *direct, RenderTarget *ambient, RenderTarget *reflection,
                                 RenderTarget *normal, RenderTarget *ao, RenderTarget *gi, RenderTarget *ssr,
                                 PhDescriptorSet *pSsaoSet, PhDescriptorSet *pSsgiSet, PhDescriptorSet *pCompositeSet)
{
    VkDescriptorImageInfo depthInfo = {
        .sampler = targets->pointSampler, .imageView = depthImage->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo directInfo = {
        targets->pointSampler, direct->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo compositeInfos[8] = {
        directInfo,
        { targets->pointSampler, ambient->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->pointSampler, ao->image.defaultView,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        depthInfo,
        { targets->linearSampler, gi->image.defaultView,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->pointSampler, reflection->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->linearSampler, ssr->image.defaultView,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->pointSampler, normal->image.defaultView,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    };
    PhDescriptorWrite writes[11] = {
        { .set = *pSsaoSet, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &depthInfo },
        { .set = *pSsgiSet, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &depthInfo },
        { .set = *pSsgiSet, .binding = 1, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &directInfo },
    };
    for (uint32_t i = 0; i < 8; i++)
        writes[3 + i] = (PhDescriptorWrite){
            .set = *pCompositeSet, .binding = i, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .count = 1, .pImageInfo = &compositeInfos[i],
        };
    return ph_device_descriptor_sets_write(device, writes, PH_NUM_ELEMS(writes));
}

/* What this frame may read from the last one: TAA, SSR and exposure keep per-frame
 * targets whose other copy holds last frame's result. Unusable on the first frame
 * and after a resize, which recreates the targets. */
typedef struct FrameHistory {
    bool     valid;
    uint32_t previousIndex; /* per-frame resource index of last frame's copy */
    float    deltaTime;     /* seconds since last frame */
} FrameHistory;

static PhStatus _frame_history_get(PhDeviceHandle device, VkExtent2D extent, FrameHistory *out)
{
    static VkExtent2D s_extent;
    static bool       s_started;
    static double     s_lastTime;

    size_t frameIndex;
    PH_CHECK(PH_LOG_ERROR, ph_device_frame_index_get(device, &frameIndex));
    double now = glfwGetTime();
    out->previousIndex = (uint32_t)((frameIndex + TAA_HISTORY_FRAMES - 1) % TAA_HISTORY_FRAMES);
    out->valid         = s_started && s_extent.width == extent.width && s_extent.height == extent.height;
    out->deltaTime     = s_started ? (float)glm_clamp(now - s_lastTime, 0.0, 0.25) : 0.0f;
    s_started  = true;
    s_extent   = extent;
    s_lastTime = now;
    return PH_SUCCESS;
}

/* TAA: blends this frame's colour into the history (the other frame's TAA target)
 * and writes the result to this frame's TAA target, which is next frame's history.
 * Expects colour as a written colour attachment and depth as read-only. */
static PhStatus _taa_resolve(PhDeviceHandle device, VkCommandBuffer buffer, ScenePipelines *pipelines,
                             FrameTargets *targets, PhUBO *pUbo, PhImage *depthImage, RenderTarget *color,
                             VkExtent2D extent, const FrameHistory *pHistory, RenderTarget **ppOut)
{
    uint32_t previousIndex = pHistory->previousIndex;

    RenderTarget    *output, *history;
    PhDescriptorSet *pSet;
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->taa, (void **)&output));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get_at(device, targets->taa, previousIndex, (void **)&history));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->taaSets, (void **)&pSet));

    bool historyValid = pHistory->valid;

    VkDescriptorImageInfo infos[3] = {
        { targets->pointSampler, color->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->linearSampler, history->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->pointSampler, depthImage->defaultView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
    };
    PhDescriptorWrite writes[3];
    for (uint32_t i = 0; i < 3; i++)
        writes[i] = (PhDescriptorWrite){ .set = *pSet, .binding = i, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         .count = 1, .pImageInfo = &infos[i] };
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(device, writes, PH_NUM_ELEMS(writes)));

    /* A valid history was left shader-readable by last frame's bloom and final passes;
     * otherwise it is only made readable, and the shader ignores it. */
    VkImageMemoryBarrier barriers[3] = {
        _image_barrier(color->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(output->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(history->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, NULL, 0, NULL, historyValid ? 2 : 3, barriers);

    VkRenderingAttachmentInfo attachment = _color_attachment(&output->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    VkRenderingInfo info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { .extent = extent }, .layerCount = 1,
        .colorAttachmentCount = 1, .pColorAttachments = &attachment,
    };
    TaaPushData push = {
        .frameAddress  = pUbo->ubo.deviceAddress,
        .currentWeight = TAA_CURRENT_WEIGHT,
        .historyValid  = historyValid,
    };
    vkCmdBeginRendering(buffer, &info);
    _set_viewport(buffer, extent);
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->taa.pipeline);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->taa.layout, 0, 1, pSet, 0, NULL);
    vkCmdPushConstants(buffer, pipelines->taa.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(buffer, 3, 1, 0, 0);
    vkCmdEndRendering(buffer);

    *ppOut = output;
    return PH_SUCCESS;
}

/* Bloom, then the final pass: downsamples colour through the bloom chain, adds each
 * level back onto the one above, then mixes the result into colour and maps it to the
 * swapchain image. Expects colour as a written colour attachment. */
static PhStatus _bloom_and_tonemap(PhDeviceHandle device, VkCommandBuffer buffer, ScenePipelines *pipelines,
                                   FrameTargets *targets, PhUBO *pUbo, RenderTarget *color, PhImage *image,
                                   const FrameHistory *pHistory)
{
    RenderTarget *levels[BLOOM_LEVELS];
    BloomSets    *sets;
    RenderTarget *exposure, *previousExposure;
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->exposure, (void **)&exposure));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get_at(device, targets->exposure, pHistory->previousIndex, (void **)&previousExposure));
    /* The exposure meters this level: small, and readable once the downsampling is done. */
    const uint32_t meterLevel = BLOOM_LEVELS - 2;
    for (uint32_t i = 0; i < BLOOM_LEVELS; i++)
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->bloom[i], (void **)&levels[i]));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->bloomSets, (void **)&sets));

    /* Point this frame's sets at this frame's targets. */
    VkDescriptorImageInfo infos[2 * BLOOM_LEVELS + 3];
    PhDescriptorWrite     writes[2 * BLOOM_LEVELS + 3];
    uint32_t              n = 0;
    for (uint32_t i = 0; i < BLOOM_LEVELS; i++)
    {
        RenderTarget *src = i == 0 ? color : levels[i - 1];
        infos[n]  = (VkDescriptorImageInfo){ targets->linearSampler, src->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[n] = (PhDescriptorWrite){ .set = sets->down[i], .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         .count = 1, .pImageInfo = &infos[n] };
        n++;
    }
    for (uint32_t i = 0; i < BLOOM_LEVELS - 1; i++)
    {
        infos[n]  = (VkDescriptorImageInfo){ targets->linearSampler, levels[i + 1]->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[n] = (PhDescriptorWrite){ .set = sets->up[i], .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         .count = 1, .pImageInfo = &infos[n] };
        n++;
    }
    infos[n]  = (VkDescriptorImageInfo){ targets->pointSampler, color->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    writes[n] = (PhDescriptorWrite){ .set = sets->tonemap, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     .count = 1, .pImageInfo = &infos[n] };
    n++;
    infos[n]  = (VkDescriptorImageInfo){ targets->linearSampler, levels[0]->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    writes[n] = (PhDescriptorWrite){ .set = sets->tonemap, .binding = 1, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     .count = 1, .pImageInfo = &infos[n] };
    n++;
    infos[n]  = (VkDescriptorImageInfo){ targets->pointSampler, exposure->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    writes[n] = (PhDescriptorWrite){ .set = sets->tonemap, .binding = 2, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     .count = 1, .pImageInfo = &infos[n] };
    n++;
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(device, writes, n));
    VkDescriptorImageInfo exposureInfos[2] = {
        { targets->linearSampler, levels[meterLevel]->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { targets->pointSampler, previousExposure->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    };
    PhDescriptorWrite exposureWrites[2] = {
        { .set = sets->exposure, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &exposureInfos[0] },
        { .set = sets->exposure, .binding = 1, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &exposureInfos[1] },
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(device, exposureWrites, PH_NUM_ELEMS(exposureWrites)));

    VkExtent2D extent = image->extent;
    const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    /* Downsample: each pass reads the level above (written just before) and writes the next. */
    for (uint32_t i = 0; i < BLOOM_LEVELS; i++)
    {
        RenderTarget *src = i == 0 ? color : levels[i - 1];
        VkImageMemoryBarrier barriers[] = {
            _image_barrier(src->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            _image_barrier(levels[i]->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        };
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, NULL, 0, NULL, PH_NUM_ELEMS(barriers), barriers);

        VkExtent2D srcExtent = _scaled_extent(extent, src->divisor);
        VkExtent2D dstExtent = _scaled_extent(extent, levels[i]->divisor);
        VkRenderingAttachmentInfo attachment = _color_attachment(&levels[i]->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { .extent = dstExtent }, .layerCount = 1,
            .colorAttachmentCount = 1, .pColorAttachments = &attachment,
        };
        BloomPushData push = {
            .sourceTexel  = { 1.0f / (float)srcExtent.width, 1.0f / (float)srcExtent.height },
            .karisAverage = i == 0,
        };
        vkCmdBeginRendering(buffer, &info);
        _set_viewport(buffer, dstExtent);
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->bloomDown.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->bloomDown.layout, 0, 1, &sets->down[i], 0, NULL);
        vkCmdPushConstants(buffer, pipelines->bloomDown.layout, stages, 0, sizeof(push), &push);
        vkCmdDraw(buffer, 3, 1, 0, 0);
        vkCmdEndRendering(buffer);
    }

    /* Auto exposure, from a small level before the upsampling adds onto it. Last
     * frame's value was left shader-readable by its final pass; without one, it is
     * only made readable, and the shader ignores it. */
    {
        VkImageMemoryBarrier barriers[] = {
            _image_barrier(exposure->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
            _image_barrier(previousExposure->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        };
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, NULL, 0, NULL, pHistory->valid ? 1 : 2, barriers);

        VkExtent2D one = { 1, 1 };
        VkRenderingAttachmentInfo attachment = _color_attachment(&exposure->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { .extent = one }, .layerCount = 1,
            .colorAttachmentCount = 1, .pColorAttachments = &attachment,
        };
        ExposurePushData push = {
            .deltaTime    = pHistory->deltaTime,
            .adaptSpeed   = EXPOSURE_ADAPT_SPEED,
            .historyValid = pHistory->valid,
        };
        vkCmdBeginRendering(buffer, &info);
        _set_viewport(buffer, one);
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->exposure.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->exposure.layout, 0, 1, &sets->exposure, 0, NULL);
        vkCmdPushConstants(buffer, pipelines->exposure.layout, stages, 0, sizeof(push), &push);
        vkCmdDraw(buffer, 3, 1, 0, 0);
        vkCmdEndRendering(buffer);
    }

    /* Upsample from the smallest level, adding each onto the next larger one. */
    for (int i = BLOOM_LEVELS - 2; i >= 0; i--)
    {
        RenderTarget *src = levels[i + 1];
        RenderTarget *dst = levels[i];
        VkImageMemoryBarrier barriers[] = {
            _image_barrier(src->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            _image_barrier(dst->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        };
        vkCmdPipelineBarrier(buffer,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, NULL, 0, NULL, PH_NUM_ELEMS(barriers), barriers);

        VkExtent2D srcExtent = _scaled_extent(extent, src->divisor);
        VkExtent2D dstExtent = _scaled_extent(extent, dst->divisor);
        VkRenderingAttachmentInfo attachment = _color_attachment(&dst->image, VK_ATTACHMENT_LOAD_OP_LOAD);
        VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { .extent = dstExtent }, .layerCount = 1,
            .colorAttachmentCount = 1, .pColorAttachments = &attachment,
        };
        BloomPushData push = {
            .sourceTexel = { 1.0f / (float)srcExtent.width, 1.0f / (float)srcExtent.height },
            .radius      = BLOOM_RADIUS,
        };
        vkCmdBeginRendering(buffer, &info);
        _set_viewport(buffer, dstExtent);
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->bloomUp.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->bloomUp.layout, 0, 1, &sets->up[i], 0, NULL);
        vkCmdPushConstants(buffer, pipelines->bloomUp.layout, stages, 0, sizeof(push), &push);
        vkCmdDraw(buffer, 3, 1, 0, 0);
        vkCmdEndRendering(buffer);
    }

    /* Final pass onto the swapchain image. Colour is already shader-readable. */
    VkImageMemoryBarrier finalBarriers[] = {
        _image_barrier(levels[0]->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(exposure->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(image->image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, NULL, 0, NULL, PH_NUM_ELEMS(finalBarriers), finalBarriers);

    VkRenderingAttachmentInfo swapchainColor = _color_attachment(image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    VkRenderingInfo info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { .extent = extent }, .layerCount = 1,
        .colorAttachmentCount = 1, .pColorAttachments = &swapchainColor,
    };
    TonemapPushData push = {
        .frameAddress  = pUbo->ubo.deviceAddress,
        .bloomStrength = BLOOM_STRENGTH,
        .bloomLevels   = (float)BLOOM_LEVELS,
        .exposureKey   = EXPOSURE_KEY,
        .minExposure   = EXPOSURE_MIN,
        .maxExposure   = EXPOSURE_MAX,
    };
    vkCmdBeginRendering(buffer, &info);
    _set_viewport(buffer, extent);
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->tonemap.pipeline);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->tonemap.layout, 0, 1, &sets->tonemap, 0, NULL);
    vkCmdPushConstants(buffer, pipelines->tonemap.layout, stages, 0, sizeof(push), &push);
    vkCmdDraw(buffer, 3, 1, 0, 0);
    vkCmdEndRendering(buffer);
    return PH_SUCCESS;
}

/* Frame: scene pass (opaque + sky into HDR direct/ambient-response targets), SSAO and
 * SSGI from depth (and direct light), composite (direct + response * (ambient * AO +
 * bounce)) into the HDR colour target with the blended surfaces on top, then bloom
 * and the final pass to the swapchain image. */
PhStatus renderTriangle(PhDeviceHandle device, ScenePipelines *pipelines, FrameTargets *targets, PhMesh *meshes, uint32_t meshCount, PhImage *image, PhImage *depthImage, PhSemaphore *pWait, PhSemaphore *pSignal, MVPData *pMVP)
{
    PhCommandBuffer buffer = { 0 };
    PhSemaphore finishedSemaphore = { 0 };
    PhUBO *pUbo = NULL;
    RenderTarget *direct, *ambient, *reflection, *normal, *ao, *gi, *color;
    PhDescriptorSet *pSsaoSet, *pSsgiSet, *pCompositeSet;

    PH_CHECK(PH_LOG_ERROR, ph_ubo_per_frame_get(device, &pMVP->perFrameMVPUBO, &pUbo));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->direct, (void **)&direct));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ambient, (void **)&ambient));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->reflection, (void **)&reflection));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->normal, (void **)&normal));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ao, (void **)&ao));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->gi, (void **)&gi));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->color, (void **)&color));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ssaoSets, (void **)&pSsaoSet));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ssgiSets, (void **)&pSsgiSet));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->compositeSets, (void **)&pCompositeSet));
    RenderTarget *ssr;
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ssr, (void **)&ssr));
    PH_CHECK(PH_LOG_ERROR, _post_sets_write(device, targets, depthImage, direct, ambient, reflection, normal, ao, gi, ssr,
                                            pSsaoSet, pSsgiSet, pCompositeSet));
    FrameHistory history;
    PH_CHECK(PH_LOG_ERROR, _frame_history_get(device, image->extent, &history));

    PushData pushData = {
        .deviceUBOAddress = pUbo->ubo.deviceAddress,
        .lightsAddress = pMVP->lightCount ? pMVP->lightBuffer.deviceAddress : 0,
        .lightCount = pMVP->lightCount,
    };

    VkCommandBufferBeginInfo beginInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_semaphore_create(device, &finishedSemaphore));
    PH_CHECK(PH_LOG_ERROR, ph_device_command_buffer_create(device, PH_QUEUE_TYPE_GRAPHICS_BIT, 1, &buffer));
    PH_VK_CHECK(PH_LOG_ERROR, vkBeginCommandBuffer(buffer, &beginInfo));

    VkExtent2D extent = image->extent;

    /* ---- Scene pass ---------------------------------------------------------- */
    VkImageMemoryBarrier sceneBarriers[] = {
        _image_barrier(direct->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(ambient->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(reflection->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(normal->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(depthImage->image, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL),
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, NULL, 0, NULL, PH_NUM_ELEMS(sceneBarriers), sceneBarriers);

    VkRenderingAttachmentInfo sceneColor[4] = {
        _color_attachment(&direct->image, VK_ATTACHMENT_LOAD_OP_CLEAR),
        _color_attachment(&ambient->image, VK_ATTACHMENT_LOAD_OP_CLEAR),
        _color_attachment(&reflection->image, VK_ATTACHMENT_LOAD_OP_CLEAR),
        _color_attachment(&normal->image, VK_ATTACHMENT_LOAD_OP_CLEAR),
    };
    VkRenderingAttachmentInfo sceneDepth = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = depthImage->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 1.0f, .stencil = 0 } },
    };
    VkRenderingInfo sceneInfo = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = { .extent = extent },
        .layerCount           = 1,
        .colorAttachmentCount = PH_NUM_ELEMS(sceneColor),
        .pColorAttachments    = sceneColor,
        .pDepthAttachment     = &sceneDepth,
    };
    vkCmdBeginRendering(buffer, &sceneInfo);
    _set_viewport(buffer, extent);

    /* Opaque and alpha-tested surfaces; blended ones are collected and drawn last,
     * from far to near, so each blends over what's behind it. */
    PhPipeline *bound          = NULL;
    size_t      totalSubMeshes = 0;
    for (uint32_t m = 0; m < meshCount; m++)
        totalSubMeshes += meshes[m].subMeshes.len;
    BlendDraw  *blendDraws = malloc(sizeof(BlendDraw) * (totalSubMeshes ? totalSubMeshes : 1));
    uint32_t    blendCount = 0;
    PH_CHECK_OR_RETURN(PH_LOG_ERROR, blendDraws != NULL, PH_ERR_OUT_OF_MEMORY);

    ViewCull view;
    _view_cull_init(pMVP, extent, &view);

    for (uint32_t m = 0; m < meshCount; m++)
    {
        PhMesh *mesh = &meshes[m];
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(buffer, 0, 1, &mesh->gpuVertexBuffer.buffer, &offset);
        vkCmdBindIndexBuffer(buffer, mesh->gpuIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        pushData.deviceVertexBufferAddress = mesh->gpuVertexBuffer.deviceAddress;

        for (uint32_t s = 0; s < mesh->subMeshes.len; s++)
        {
            PhSubMesh  *sub = &mesh->subMeshes.data[s];
            PhMaterial *mat = &mesh->materials.data[sub->materialHandle];
            int         lod = _submesh_lod(&view, sub);
            if (lod < 0)
            {
                g_drawStats.chunksCulled++;
                continue;
            }
            if (mat->alphaMode == PH_ALPHA_MODE_BLEND)
            {
                vec3 center;
                glm_vec3_center(sub->boundsMin, sub->boundsMax, center);
                blendDraws[blendCount++] = (BlendDraw){
                    .mesh       = m,
                    .subMesh    = s,
                    .lod        = (uint32_t)lod,
                    .distanceSq = glm_vec3_distance2(center, pMVP->mvp.cameraPosition),
                };
                continue;
            }
            PhPipeline *pipeline = mat->doubleSided ? &pipelines->opaqueTwoSided : &pipelines->opaque;
            PH_CHECK(PH_LOG_ERROR, _draw_submesh(device, buffer, pipeline, &bound, mesh, s, (uint32_t)lod, &pushData));
        }
    }

    /* Sky at the far plane: only passes the depth test where nothing was drawn. */
    if (pMVP->hasSky)
    {
        SkyPushData skyPush = { .intensity = SKY_INTENSITY, .yaw = SKY_YAW };
        mat4 viewProj;
        glm_mat4_mul(pMVP->mvp.projection, pMVP->mvp.view, viewProj);
        glm_mat4_inv(viewProj, skyPush.invViewProj);
        glm_vec4_copy(pMVP->mvp.cameraPosition, skyPush.cameraPosition);

        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->sky.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->sky.layout, 0, 1, &pMVP->skySet, 0, NULL);
        vkCmdPushConstants(buffer, pipelines->sky.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(skyPush), &skyPush);
        vkCmdDraw(buffer, 3, 1, 0, 0);
    }
    vkCmdEndRendering(buffer);

    /* ---- SSAO and SSGI ------------------------------------------------------- */
    VkImageMemoryBarrier ssaoBarriers[] = {
        _image_barrier(reflection->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(direct->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(gi->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        _image_barrier(depthImage->image, VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        _image_barrier(ao->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, NULL, 0, NULL, PH_NUM_ELEMS(ssaoBarriers), ssaoBarriers);

    VkRenderingAttachmentInfo aoAttachment = _color_attachment(&ao->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    VkRenderingInfo ssaoInfo = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = { .extent = extent },
        .layerCount           = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &aoAttachment,
    };
    vkCmdBeginRendering(buffer, &ssaoInfo);
    _set_viewport(buffer, extent);
    SsaoPushData ssaoPush = {
        .frameAddress = pUbo->ubo.deviceAddress,
        .radius       = SSAO_RADIUS,
        .bias         = SSAO_BIAS,
        .power        = SSAO_POWER,
        .contactLength = CONTACT_SHADOW_LENGTH,
    };
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssao.pipeline);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssao.layout, 0, 1, pSsaoSet, 0, NULL);
    vkCmdPushConstants(buffer, pipelines->ssao.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ssaoPush), &ssaoPush);
    vkCmdDraw(buffer, 3, 1, 0, 0);
    vkCmdEndRendering(buffer);

    VkRenderingAttachmentInfo giAttachment = _color_attachment(&gi->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    VkExtent2D giExtent = _scaled_extent(extent, gi->divisor);
    VkRenderingInfo ssgiInfo = ssaoInfo;
    ssgiInfo.renderArea.extent = giExtent;
    ssgiInfo.pColorAttachments = &giAttachment;
    vkCmdBeginRendering(buffer, &ssgiInfo);
    _set_viewport(buffer, giExtent);
    SsgiPushData ssgiPush = {
        .frameAddress = pUbo->ubo.deviceAddress,
        .maxDistance  = SSGI_DISTANCE,
        .thickness    = SSGI_THICKNESS,
        .maxRadiance  = SSGI_MAX_RADIANCE,
    };
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssgi.pipeline);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssgi.layout, 0, 1, pSsgiSet, 0, NULL);
    vkCmdPushConstants(buffer, pipelines->ssgi.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ssgiPush), &ssgiPush);
    vkCmdDraw(buffer, 3, 1, 0, 0);
    vkCmdEndRendering(buffer);

    /* ---- Screen-space reflections -------------------------------------------- */
    {
        /* Hits read last frame's anti-aliased colour; without one, this frame's direct
         * light is bound instead, unused. */
        RenderTarget *hitSource = direct;
        if (history.valid && TAA_ENABLED)
            PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get_at(device, targets->taa, history.previousIndex, (void **)&hitSource));
        PhDescriptorSet *pSsrSet;
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->ssrSets, (void **)&pSsrSet));
        VkDescriptorImageInfo ssrInfos[4] = {
            { targets->pointSampler, depthImage->defaultView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
            { targets->pointSampler, reflection->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { targets->linearSampler, hitSource->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            pMVP->hasSky
                ? (VkDescriptorImageInfo){ pMVP->skySampler, pMVP->reflectionImage.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
                : (VkDescriptorImageInfo){ pMVP->fallbackSampler, pMVP->whiteImage.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        };
        PhDescriptorWrite ssrWrites[4];
        for (uint32_t i = 0; i < 4; i++)
            ssrWrites[i] = (PhDescriptorWrite){ .set = *pSsrSet, .binding = i, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                .count = 1, .pImageInfo = &ssrInfos[i] };
        PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(device, ssrWrites, PH_NUM_ELEMS(ssrWrites)));

        VkImageMemoryBarrier toAttachment = _image_barrier(ssr->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, NULL, 0, NULL, 1, &toAttachment);

        VkExtent2D ssrExtent = _scaled_extent(extent, ssr->divisor);
        VkRenderingAttachmentInfo ssrAttachment = _color_attachment(&ssr->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        VkRenderingInfo ssrInfo = ssaoInfo;
        ssrInfo.renderArea.extent = ssrExtent;
        ssrInfo.pColorAttachments = &ssrAttachment;
        SsrPushData ssrPush = {
            .frameAddress = pUbo->ubo.deviceAddress,
            .maxDistance  = SSR_MAX_DISTANCE,
            .thickness    = SSR_THICKNESS,
            .maxRoughness = SSR_MAX_ROUGHNESS,
            .historyValid = history.valid && TAA_ENABLED,
        };
        vkCmdBeginRendering(buffer, &ssrInfo);
        _set_viewport(buffer, ssrExtent);
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssr.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->ssr.layout, 0, 1, pSsrSet, 0, NULL);
        vkCmdPushConstants(buffer, pipelines->ssr.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ssrPush), &ssrPush);
        vkCmdDraw(buffer, 3, 1, 0, 0);
        vkCmdEndRendering(buffer);
    }

    /* ---- Volumetric light ---------------------------------------------------- */
    RenderTarget *volumetric = NULL;
    if (VOLUMETRIC_ENABLED)
    {
        PhDescriptorSet *pMarchSet, *pApplySet;
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->volumetric, (void **)&volumetric));
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->volumetricSets, (void **)&pMarchSet));
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(device, targets->volumetricApplySets, (void **)&pApplySet));
        VkDescriptorImageInfo volumetricInfos[3] = {
            { targets->pointSampler, depthImage->defaultView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
            { pMVP->shadowSampler, pMVP->shadowImage.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { targets->linearSampler, volumetric->image.defaultView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        };
        PhDescriptorWrite volumetricWrites[3] = {
            { .set = *pMarchSet, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &volumetricInfos[0] },
            { .set = *pMarchSet, .binding = 1, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &volumetricInfos[1] },
            { .set = *pApplySet, .binding = 0, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 1, .pImageInfo = &volumetricInfos[2] },
        };
        PH_CHECK(PH_LOG_ERROR, ph_device_descriptor_sets_write(device, volumetricWrites, PH_NUM_ELEMS(volumetricWrites)));

        VkImageMemoryBarrier toAttachment = _image_barrier(volumetric->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, NULL, 0, NULL, 1, &toAttachment);

        VkExtent2D volumetricExtent = _scaled_extent(extent, volumetric->divisor);
        VkRenderingAttachmentInfo volumetricAttachment = _color_attachment(&volumetric->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        VkRenderingInfo volumetricInfo = ssaoInfo;
        volumetricInfo.renderArea.extent = volumetricExtent;
        volumetricInfo.pColorAttachments = &volumetricAttachment;
        VolumetricPushData volumetricPush = {
            .frameAddress = pUbo->ubo.deviceAddress,
            .density      = VOLUMETRIC_DENSITY,
            .anisotropy   = VOLUMETRIC_ANISOTROPY,
            .maxDistance  = VOLUMETRIC_MAX_DISTANCE,
            .stepCount    = VOLUMETRIC_STEPS,
            .sunIntensity = VOLUMETRIC_SUN_INTENSITY,
        };
        vkCmdBeginRendering(buffer, &volumetricInfo);
        _set_viewport(buffer, volumetricExtent);
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->volumetric.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->volumetric.layout, 0, 1, pMarchSet, 0, NULL);
        vkCmdPushConstants(buffer, pipelines->volumetric.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(volumetricPush), &volumetricPush);
        vkCmdDraw(buffer, 3, 1, 0, 0);
        vkCmdEndRendering(buffer);

        VkImageMemoryBarrier toRead = _image_barrier(volumetric->image.image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, NULL, 0, NULL, 1, &toRead);

        /* The apply pass runs inside the final rendering pass; keep its set for then. */
        targets->currentVolumetricApplySet = *pApplySet;
    }

    /* ---- Composite, then blended surfaces ------------------------------------- */
    VkImageMemoryBarrier compositeBarriers[] = {
        _image_barrier(normal->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(ssr->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(gi->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(ambient->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(ao->image.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        _image_barrier(color->image.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, NULL, 0, NULL, PH_NUM_ELEMS(compositeBarriers), compositeBarriers);

    VkRenderingAttachmentInfo colorAttachment = _color_attachment(&color->image, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    /* Depth stays read-only: blended surfaces test against it without writing. */
    VkRenderingAttachmentInfo readOnlyDepth = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = depthImage->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp     = VK_ATTACHMENT_STORE_OP_NONE,
    };
    VkRenderingInfo finalInfo = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = { .extent = extent },
        .layerCount           = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &colorAttachment,
        .pDepthAttachment     = &readOnlyDepth,
    };
    vkCmdBeginRendering(buffer, &finalInfo);
    _set_viewport(buffer, extent);

    CompositePushData compositePush = {
        .frameAddress = pUbo->ubo.deviceAddress,
        .aoStrength   = AO_STRENGTH,
        .giStrength   = GI_STRENGTH,
    };
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->composite.pipeline);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->composite.layout, 0, 1, pCompositeSet, 0, NULL);
    vkCmdPushConstants(buffer, pipelines->composite.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(compositePush), &compositePush);
    vkCmdDraw(buffer, 3, 1, 0, 0);

    bound = NULL;
    qsort(blendDraws, blendCount, sizeof(BlendDraw), _blend_draw_far_first);
    uint32_t boundMesh = UINT32_MAX;
    for (uint32_t i = 0; i < blendCount; i++)
    {
        PhMesh *mesh = &meshes[blendDraws[i].mesh];
        if (blendDraws[i].mesh != boundMesh)
        {
            vkCmdBindIndexBuffer(buffer, mesh->gpuIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            pushData.deviceVertexBufferAddress = mesh->gpuVertexBuffer.deviceAddress;
            boundMesh = blendDraws[i].mesh;
        }
        PH_CHECK(PH_LOG_ERROR, _draw_submesh(device, buffer, &pipelines->blend, &bound, mesh, blendDraws[i].subMesh,
                                               blendDraws[i].lod, &pushData));
    }
    free(blendDraws);

    /* Scattering over everything: scene * transmittance + scattered light. Blended
     * surfaces aren't in the depth buffer, so they get the fog of what's behind them. */
    if (volumetric)
    {
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->volumetricApply.pipeline);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->volumetricApply.layout, 0, 1,
                                &targets->currentVolumetricApplySet, 0, NULL);
        vkCmdDraw(buffer, 3, 1, 0, 0);
    }
    vkCmdEndRendering(buffer);

    RenderTarget *resolved = color;
    if (TAA_ENABLED)
        PH_CHECK(PH_LOG_ERROR, _taa_resolve(device, buffer, pipelines, targets, pUbo, depthImage, color, extent, &history, &resolved));
    PH_CHECK(PH_LOG_ERROR, _bloom_and_tonemap(device, buffer, pipelines, targets, pUbo, resolved, image, &history));
    PH_VK_CHECK(PH_LOG_ERROR, vkEndCommandBuffer(buffer));

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submitInfo = {
        .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount   = 1,
        .pWaitSemaphores      = pWait,
        .pWaitDstStageMask    = &waitStage,
        .commandBufferCount   = 1,
        .pCommandBuffers      = &buffer,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores    = &finishedSemaphore,
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_queue_submit(device, PH_QUEUE_TYPE_GRAPHICS_BIT, &submitInfo));

    *pSignal = finishedSemaphore;
    return PH_SUCCESS;
}

int main(void) {
    PhInstanceHandle hInstance                  = { 0 };
    PhWindowHandle hWindow                      = { 0 };
    PhCapability deviceCaps                     = { 0 };
    PhDeviceInfoSpan deviceInfos                = { 0 };
    PhPresentOptions presentOptions             = { 0 };
    PhDeviceHandle chosenDevice                 = { 0 };
    PhShaderModule triangleShader               = { 0 };
    PhShaderModule shadowShader                 = { 0 };
    PhPipeline shadowPipeline                   = { 0 };
    PhGraphicsPipelineOptions pipelineOptions   = PH_PIPELINE_OPTIONS_DEFAULT;
    ScenePipelines pipelines                    = { 0 };
    FrameTargets frameTargets                   = { 0 };
    PhImage presentImage                        = { 0 };
    PhPerFrameResourceHandle depthImageHandle   = 0;
    PhMesh  meshes[PH_NUM_ELEMS(k_sceneMeshes)]  = { 0 };
    MVPData mvp                                 = { 0 };
    size_t frameIdx                             = 0;
    size_t frameCount                           = 0;
    double lastTime                             = 0;

    PhInstanceSettings instanceSettings = {
        .appName = "Farcaster",
        .appVersion = 1,
        .enableDebug = true,
    };
    PH_CHECK(PH_LOG_ERROR, ph_create_instance(&instanceSettings, &hInstance));

    PhWindowSettings windowSettings = {
        .height = 1080,
        .width = 1920,
        .resizable = true,
        .title = "Farcaster",
        .hInstance = hInstance
    };
    PH_CHECK(PH_LOG_ERROR, ph_create_window(&windowSettings, &hWindow));

    deviceCaps = (PhCapability) {
#ifndef __APPLE__
        .asyncComputeQueue = true,
        .dedicatedTransfer = true,
        .rtCapable = true,
        .discrete = true,
#endif
        .bufferDeviceAddress = true,
        .swapchain = true,
        .graphicsQueue = true,
        .samplerAnisotropy = true,
        .textureCompressionBC = true,
        .minimumImageDimensions = {
            .height = 1080,
            .width = 1920,
        },
        .timelineSemaphore = true,
        .synchronization2 = true,
        .descriptorIndexing = true,
        .dynamicRendering = true,
    };

    PH_CHECK(PH_LOG_ERROR, ph_devices_enumerate(hInstance, deviceCaps, &deviceInfos));

    chosenDevice = deviceInfos.ptr[0].handle;

    /* Linear extended sRGB: 1.0 is SDR white, larger values are brighter than it. */
    VkSurfaceFormatKHR hdrFormat = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT };
    VkSurfaceFormatKHR sdrFormat = { VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    bool hdr = false;
    if (HDR_OUTPUT)
        PH_CHECK(PH_LOG_ERROR, ph_device_surface_format_supported(chosenDevice, hWindow, hdrFormat, &hdr));
    float displayPeak = hdr ? HDR_PEAK : 1.0f;
    PH_LOG_INFO("Output: %s", hdr ? "HDR (extended linear sRGB)" : "SDR");

    presentOptions = (PhPresentOptions) {
        .format = hdr ? hdrFormat : sdrFormat,
        .mode = VK_PRESENT_MODE_FIFO_KHR
    };
    PH_CHECK(PH_LOG_ERROR, ph_device_window_attach(chosenDevice, hWindow, presentOptions));
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(deviceInfos.ptr[0].handle, SHADER_DIR "/triangle.spv", &triangleShader));

    VkFormat colorFormat = presentOptions.format.format;
    PhColorBlendAttachmentOptions blendAttachment = PH_COLOR_BLEND_ATTACHMENT_OPTIONS_DEFAULT;
    /* The scene pass writes direct light, ambient response, reflectance and the normal. */
    VkFormat sceneFormats[4] = { HDR_FORMAT, HDR_FORMAT, HDR_FORMAT, NORMAL_FORMAT };
    PhColorBlendAttachmentOptions sceneBlends[4] = { blendAttachment, blendAttachment, blendAttachment, blendAttachment };

    VkVertexInputAttributeDescription vertexAttributes[] = {
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(PhVertex, position) },
        { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(PhVertex, normal)   },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(PhVertex, texCoord) },
        { 3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(PhVertex, tangent) },
    };

    VkVertexInputBindingDescription vertexBinding = {
        .binding = 0,
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        .stride = sizeof(PhVertex),
    };

    pipelineOptions.inputStateInfo.pVertexAttributeDescriptions = vertexAttributes;
    pipelineOptions.inputStateInfo.vertexAttributeDescriptionCount = PH_NUM_ELEMS(vertexAttributes);
    pipelineOptions.inputStateInfo.pVertexBindingDescriptions = &vertexBinding;
    pipelineOptions.inputStateInfo.vertexBindingDescriptionCount = 1;

    pipelineOptions.rasterStateInfo.cullMode           = VK_CULL_MODE_FRONT_BIT;
    pipelineOptions.stencilStateInfo.depthTestEnable   = VK_TRUE;
    pipelineOptions.stencilStateInfo.depthWriteEnable  = VK_TRUE;
    pipelineOptions.stencilStateInfo.depthCompareOp    = VK_COMPARE_OP_LESS;
    pipelineOptions.depthAttachmentFormat              = DEPTH_FORMAT;
    pipelineOptions.pShaders                = &triangleShader;
    pipelineOptions.shaderCount             = 1UL;
    pipelineOptions.pColorAttachmentFormats = sceneFormats;
    pipelineOptions.colorAttachmentCount    = PH_NUM_ELEMS(sceneFormats);
    pipelineOptions.pColorBlendAttachments  = sceneBlends;

    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, pipelineOptions, &pipelines.opaque));

    pipelineOptions.rasterStateInfo.cullMode = VK_CULL_MODE_NONE;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, pipelineOptions, &pipelines.opaqueTwoSided));

    /* Straight (non-premultiplied) alpha, as glTF specifies. */
    PhColorBlendAttachmentOptions alphaBlend = blendAttachment;
    alphaBlend.blendEnable         = VK_TRUE;
    alphaBlend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    alphaBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    alphaBlend.colorBlendOp        = VK_BLEND_OP_ADD;
    alphaBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    alphaBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    alphaBlend.alphaBlendOp        = VK_BLEND_OP_ADD;
    /* Blended surfaces are forward-shaded onto the composited HDR colour target. */
    VkFormat hdrTargetFormat = HDR_FORMAT;
    PhShaderModule forwardShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/forward.spv", &forwardShader));
    pipelineOptions.pShaders                          = &forwardShader;
    pipelineOptions.pColorAttachmentFormats           = &hdrTargetFormat;
    pipelineOptions.colorAttachmentCount              = 1;
    pipelineOptions.pColorBlendAttachments            = &alphaBlend;
    pipelineOptions.stencilStateInfo.depthWriteEnable = VK_FALSE;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, pipelineOptions, &pipelines.blend));

    /* Sky: depth-tested against the far plane (LESS_OR_EQUAL, as it sits at depth 1),
     * no depth writes, no vertex input. */
    PhShaderModule skyShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/sky.spv", &skyShader));
    PhGraphicsPipelineOptions skyOptions = PH_PIPELINE_OPTIONS_DEFAULT;
    skyOptions.rasterStateInfo.cullMode           = VK_CULL_MODE_NONE;
    skyOptions.stencilStateInfo.depthTestEnable   = VK_TRUE;
    skyOptions.stencilStateInfo.depthWriteEnable  = VK_FALSE;
    skyOptions.stencilStateInfo.depthCompareOp    = VK_COMPARE_OP_LESS_OR_EQUAL;
    skyOptions.depthAttachmentFormat              = DEPTH_FORMAT;
    skyOptions.pShaders                           = &skyShader;
    skyOptions.shaderCount                        = 1;
    skyOptions.pColorAttachmentFormats            = sceneFormats;
    skyOptions.colorAttachmentCount               = PH_NUM_ELEMS(sceneFormats);
    skyOptions.pColorBlendAttachments             = sceneBlends;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, skyOptions, &pipelines.sky));

    /* SSAO: full-screen, writes the AO target, no depth attachment. */
    PhShaderModule ssaoShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/ssao.spv", &ssaoShader));
    VkFormat aoFormat = AO_FORMAT;
    PhGraphicsPipelineOptions ssaoOptions = PH_PIPELINE_OPTIONS_DEFAULT;
    ssaoOptions.rasterStateInfo.cullMode  = VK_CULL_MODE_NONE;
    ssaoOptions.pShaders                  = &ssaoShader;
    ssaoOptions.shaderCount               = 1;
    ssaoOptions.pColorAttachmentFormats   = &aoFormat;
    ssaoOptions.colorAttachmentCount      = 1;
    ssaoOptions.pColorBlendAttachments    = &blendAttachment;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, ssaoOptions, &pipelines.ssao));

    /* SSGI: full-screen, writes the HDR bounce target, no depth attachment. */
    PhShaderModule ssgiShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/ssgi.spv", &ssgiShader));
    VkFormat giFormat = HDR_FORMAT;
    PhGraphicsPipelineOptions ssgiOptions = ssaoOptions;
    ssgiOptions.pShaders                = &ssgiShader;
    ssgiOptions.pColorAttachmentFormats = &giFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, ssgiOptions, &pipelines.ssgi));

    /* Composite: full-screen onto the HDR colour target. Shares its rendering pass with the
     * blended surfaces, so it declares the (read-only) depth attachment, untested. */
    PhShaderModule compositeShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/composite.spv", &compositeShader));
    PhGraphicsPipelineOptions compositeOptions = PH_PIPELINE_OPTIONS_DEFAULT;
    compositeOptions.rasterStateInfo.cullMode  = VK_CULL_MODE_NONE;
    compositeOptions.depthAttachmentFormat     = DEPTH_FORMAT;
    compositeOptions.pShaders                  = &compositeShader;
    compositeOptions.shaderCount               = 1;
    compositeOptions.pColorAttachmentFormats   = &hdrTargetFormat;
    compositeOptions.colorAttachmentCount      = 1;
    compositeOptions.pColorBlendAttachments    = &blendAttachment;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, compositeOptions, &pipelines.composite));

    /* Bloom chain: full-screen into HDR levels; upsampling adds onto what's there. */
    PhShaderModule bloomDownShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/bloom_down.spv", &bloomDownShader));
    PhGraphicsPipelineOptions bloomOptions = ssaoOptions;
    bloomOptions.pShaders                = &bloomDownShader;
    bloomOptions.pColorAttachmentFormats = &hdrTargetFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, bloomOptions, &pipelines.bloomDown));

    PhShaderModule bloomUpShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/bloom_up.spv", &bloomUpShader));
    PhColorBlendAttachmentOptions additiveBlend = blendAttachment;
    additiveBlend.blendEnable         = VK_TRUE;
    additiveBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    additiveBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    additiveBlend.colorBlendOp        = VK_BLEND_OP_ADD;
    additiveBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    additiveBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    additiveBlend.alphaBlendOp        = VK_BLEND_OP_ADD;
    bloomOptions.pShaders               = &bloomUpShader;
    bloomOptions.pColorBlendAttachments = &additiveBlend;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, bloomOptions, &pipelines.bloomUp));

    /* Volumetric light: full-screen into the reduced-resolution target, then blended onto
     * colour in the composite pass (which declares the read-only depth attachment). */
    PhShaderModule volumetricShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/volumetric.spv", &volumetricShader));
    PhGraphicsPipelineOptions volumetricOptions = ssaoOptions;
    volumetricOptions.pShaders                = &volumetricShader;
    volumetricOptions.pColorAttachmentFormats = &hdrTargetFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, volumetricOptions, &pipelines.volumetric));

    PhShaderModule volumetricApplyShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/volumetric_apply.spv", &volumetricApplyShader));
    PhColorBlendAttachmentOptions transmittanceBlend = blendAttachment;
    transmittanceBlend.blendEnable         = VK_TRUE;
    transmittanceBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    transmittanceBlend.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    transmittanceBlend.colorBlendOp        = VK_BLEND_OP_ADD;
    transmittanceBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    transmittanceBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    transmittanceBlend.alphaBlendOp        = VK_BLEND_OP_ADD;
    PhGraphicsPipelineOptions volumetricApplyOptions = compositeOptions;
    volumetricApplyOptions.pShaders               = &volumetricApplyShader;
    volumetricApplyOptions.pColorBlendAttachments = &transmittanceBlend;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, volumetricApplyOptions, &pipelines.volumetricApply));

    /* SSR: full-screen into the reduced-resolution HDR target. */
    PhShaderModule ssrShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/ssr.spv", &ssrShader));
    PhGraphicsPipelineOptions ssrOptions = ssaoOptions;
    ssrOptions.pShaders                = &ssrShader;
    ssrOptions.pColorAttachmentFormats = &hdrTargetFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, ssrOptions, &pipelines.ssr));

    /* Exposure: one pixel. */
    PhShaderModule exposureShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/exposure.spv", &exposureShader));
    PhGraphicsPipelineOptions exposureOptions = ssaoOptions;
    exposureOptions.pShaders                = &exposureShader;
    exposureOptions.pColorAttachmentFormats = &hdrTargetFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, exposureOptions, &pipelines.exposure));

    /* TAA: full-screen into the HDR TAA target. */
    PhShaderModule taaShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/taa.spv", &taaShader));
    PhGraphicsPipelineOptions taaOptions = ssaoOptions;
    taaOptions.pShaders                = &taaShader;
    taaOptions.pColorAttachmentFormats = &hdrTargetFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, taaOptions, &pipelines.taa));

    /* Final pass: full-screen onto the swapchain. */
    PhShaderModule tonemapShader = { 0 };
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/tonemap.spv", &tonemapShader));
    PhGraphicsPipelineOptions tonemapOptions = ssaoOptions;
    tonemapOptions.pShaders                = &tonemapShader;
    tonemapOptions.pColorAttachmentFormats = &colorFormat;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, tonemapOptions, &pipelines.tonemap));
    PH_CHECK(PH_LOG_ERROR, ph_device_create_staging_buffer(chosenDevice, 1024*1024*256));
    for (uint32_t m = 0; m < SCENE_MESH_COUNT; m++)
        PH_CHECK(PH_LOG_ERROR, ph_mesh_create_from_file(chosenDevice, k_sceneMeshes[m], &meshes[m]));

    PhExtent2D extent;
    PH_CHECK(PH_LOG_ERROR, ph_device_extent_get(chosenDevice, &extent));
    PH_CHECK(PH_LOG_ERROR,
        ph_device_per_frame_register(chosenDevice, sizeof(PhImage),
            _depth_image_create, _depth_image_destroy, _depth_image_recreate, &depthImageHandle));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(chosenDevice, depthImageHandle, &extent));
    PH_CHECK(PH_LOG_ERROR, initFrameTargets(chosenDevice, &pipelines, &frameTargets));

    PhGraphicsPipelineOptions shadowOptions = PH_PIPELINE_OPTIONS_DEFAULT;
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(chosenDevice, SHADER_DIR "/shadow.spv", &shadowShader));
    shadowOptions.rasterStateInfo.cullMode                = VK_CULL_MODE_NONE;
    shadowOptions.rasterStateInfo.depthBiasEnable         = VK_TRUE;
    shadowOptions.rasterStateInfo.depthBiasConstantFactor = 1.0f;
    shadowOptions.rasterStateInfo.depthBiasSlopeFactor    = 1.5f;
    shadowOptions.stencilStateInfo.depthTestEnable        = VK_TRUE;
    shadowOptions.stencilStateInfo.depthWriteEnable       = VK_TRUE;
    shadowOptions.stencilStateInfo.depthCompareOp         = VK_COMPARE_OP_LESS;
    shadowOptions.depthAttachmentFormat                   = SHADOW_FORMAT;
    shadowOptions.pShaders                                = &shadowShader;
    shadowOptions.shaderCount                             = 1;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, shadowOptions, &shadowPipeline));
    PH_CHECK(PH_LOG_ERROR, createLanternLights(chosenDevice, &meshes[0], &mvp));
    /* The sky may replace this with the direction of the sun it shows. */
    glm_vec4_copy((vec4)SUN_DIRECTION, mvp.mvp.sunDirection);
    PH_CHECK(PH_LOG_ERROR, loadSky(chosenDevice, &pipelines.sky, &mvp));
    /* Also waits for the light buffer and sky uploads. */
    PH_CHECK(PH_LOG_ERROR, renderShadowMap(chosenDevice, &shadowPipeline, meshes, SCENE_MESH_COUNT, &mvp));
    PH_CHECK(PH_LOG_ERROR, renderLanternShadows(chosenDevice, &shadowPipeline, meshes, SCENE_MESH_COUNT, &mvp));

    PH_CHECK(PH_LOG_ERROR, initMVP(chosenDevice, &pipelines.opaque, meshes, SCENE_MESH_COUNT, &mvp));
    mvp.mvp.displayParams[0] = displayPeak;


    while(!ph_window_should_close(hWindow))
    {
        PhSemaphore renderSemaphore;
        PH_CHECK(PH_LOG_ERROR, ph_device_frame_index_get(chosenDevice, &frameIdx));
        PhStatus presentStatus = ph_device_present_image_get_next(chosenDevice, &presentImage);
        while (presentStatus == PH_ERR_SWAPCHAIN_OUT_OF_DATE || presentStatus == PH_ERR_SWAPCHAIN_SUBOPTIMAL)
        {
            PH_CHECK(PH_LOG_ERROR, ph_device_swapchain_recreate(chosenDevice));
            presentStatus = ph_device_present_image_get_next(chosenDevice, &presentImage);
        }
        PhImage *pDepthImage;
        PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_get(chosenDevice, depthImageHandle, (void **)&pDepthImage));
        PH_CHECK(PH_LOG_ERROR, ph_device_camera_view_get(chosenDevice, mvp.mvp.view));
        if (hdr)
            mvp.mvp.displayParams[0] = _display_peak();
        PH_CHECK(PH_LOG_ERROR, updateMVP(chosenDevice, &mvp, frameIdx));
        memset(&g_drawStats, 0, sizeof(g_drawStats));
        PH_CHECK(PH_LOG_ERROR, renderTriangle(chosenDevice, &pipelines, &frameTargets, meshes, SCENE_MESH_COUNT, &presentImage, pDepthImage, &presentImage.readySemaphore, &renderSemaphore, &mvp));
        PH_CHECK(PH_LOG_ERROR, ph_device_present(chosenDevice, &renderSemaphore, 1UL));
        ph_window_poll_events(hWindow);

        frameCount++;
        double now = glfwGetTime();
        if (now - lastTime >= 1.0) {
            const DrawStats *st = &g_drawStats;
            printf("FPS: %lu | chunks %u drawn, %u culled | %.2fM tris | LOD %u/%u/%u/%u\n", frameCount,
                   st->chunksDrawn, st->chunksCulled, (double)st->triangles / 1e6, st->lodHistogram[0],
                   st->lodHistogram[1], st->lodHistogram[2], st->lodHistogram[3]);
            frameCount = 0;
            lastTime = now;
        }
    }

    return 0;
}
