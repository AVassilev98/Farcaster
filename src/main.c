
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
#include <math.h>

#define DEPTH_FORMAT VK_FORMAT_D32_SFLOAT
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
} GpuPointLight;

/* Variants of the scene pipeline; they share one shader and pipeline layout. */
typedef struct ScenePipelines {
    PhPipeline opaque;          /* back faces culled */
    PhPipeline opaqueTwoSided;  /* no culling, for double-sided materials */
    PhPipeline blend;           /* no culling, alpha blending, no depth writes */
    PhPipeline sky;             /* full-screen sky at the far plane */
} ScenePipelines;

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

/* Equirectangular sky; the HDRI_SKY marker in the glTF stands for this environment. */
#define SKY_PATH        ASSET_DIR "/sponza/main_sponza/textures/kloppenheim_05_4k.hdr"
#define SKY_INTENSITY   1.0f
#define SKY_YAW         0.0f    /* radians */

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
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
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
        .usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
    };
    return ph_device_image_create(hDevice, &info, pImage);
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
} MVP;

/* Descriptor bindings: the material's textures, then the shadow map. */
enum { MATERIAL_TEXTURE_BASE_COLOR, MATERIAL_TEXTURE_NORMAL, MATERIAL_TEXTURE_METALLIC_ROUGHNESS, MATERIAL_TEXTURE_COUNT };
#define SHADOW_MAP_BINDING MATERIAL_TEXTURE_COUNT
#define DESCRIPTOR_IMAGE_COUNT (MATERIAL_TEXTURE_COUNT + 1)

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
} MVPData;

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

static PhStatus initMVP(PhDeviceHandle hDevice, PhPipeline *pipeline, PhMesh *mesh, MVPData *pOut)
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
    free(lights);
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
static PhStatus loadSky(PhDeviceHandle hDevice, PhPipeline *skyPipeline, MVPData *pOut)
{
    glm_vec4_copy((vec4){ AMBIENT_INTENSITY, AMBIENT_INTENSITY, AMBIENT_INTENSITY, 0.0f }, pOut->mvp.ambientColor);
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
    ph_hdr_image_free(pixels);

    float avg[3] = { (float)(sum[0] / weight), (float)(sum[1] / weight), (float)(sum[2] / weight) };
    float luminance = 0.2126f * avg[0] + 0.7152f * avg[1] + 0.0722f * avg[2];
    if (luminance > 0.0f)
        for (int c = 0; c < 3; c++)
            pOut->mvp.ambientColor[c] = AMBIENT_INTENSITY * avg[c] / luminance;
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
static PhStatus renderShadowMap(PhDeviceHandle hDevice, PhPipeline *pipeline, PhMesh *mesh, MVPData *pOut)
{
    float texelWorldSize;
    _light_view_proj(mesh, pOut->mvp.sunDirection, pOut->mvp.lightViewProj, &texelWorldSize);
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

    PhUBO *pUBO;
    PH_CHECK(PH_LOG_ERROR, ph_ubo_per_frame_get(hDevice, &pData->perFrameMVPUBO, &pUBO));
    memcpy(pUBO->ubo.hostPtr, &pData->mvp, sizeof(pData->mvp));

    return PH_SUCCESS;
}

static PhStatus _draw_submesh(PhDeviceHandle device, VkCommandBuffer buffer, PhPipeline *pipeline, PhPipeline **ppBound,
                              PhMesh *mesh, uint32_t subMeshIndex, PushData *pPushData)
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
    vkCmdDrawIndexed(buffer, sub->numIndices, 1, sub->indicesHandle, 0, 0);
    return PH_SUCCESS;
}

typedef struct BlendDraw {
    uint32_t subMesh;
    float    distanceSq;
} BlendDraw;

static int _blend_draw_far_first(const void *a, const void *b)
{
    float da = ((const BlendDraw *)a)->distanceSq;
    float db = ((const BlendDraw *)b)->distanceSq;
    return (da < db) - (da > db);
}

PhStatus renderTriangle(PhDeviceHandle device, ScenePipelines *pipelines, PhMesh *mesh, PhImage *image, PhImage *depthImage, PhSemaphore *pWait, PhSemaphore *pSignal, MVPData *pMVP)
{
    PhCommandBuffer buffer = { 0 };
    uint32_t imageIndex = 0;
    PhSemaphore finishedSemaphore = { 0 };
    PhUBO *pUbo = NULL;

    PH_CHECK(PH_LOG_ERROR, ph_ubo_per_frame_get(device, &pMVP->perFrameMVPUBO, &pUbo));

    PushData pushData = {
        .deviceUBOAddress = pUbo->ubo.deviceAddress,
        .deviceVertexBufferAddress = mesh->gpuVertexBuffer.deviceAddress,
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

    VkImageMemoryBarrier barriers[] = {
        {
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask       = 0,
            .dstAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = image->image,
            .subresourceRange    = {
                .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel   = 0,
                .levelCount     = 1,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
        },
        {
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask       = 0,
            .dstAccessMask       = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = depthImage->image,
            .subresourceRange    = {
                .aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel   = 0,
                .levelCount     = 1,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
        },
    };
    vkCmdPipelineBarrier(buffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        0, 0, NULL, 0, NULL, 2, barriers);

    VkRenderingAttachmentInfo colorAttachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = image->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
    };
    VkRenderingAttachmentInfo depthAttachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = depthImage->defaultView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue  = { .depthStencil = { .depth = 1.0f, .stencil = 0 } },
    };
    VkRenderingInfo renderingInfo = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = { .offset = { 0, 0 }, .extent = image->extent },
        .layerCount           = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &colorAttachment,
        .pDepthAttachment     = &depthAttachment,
    };

    vkCmdBeginRendering(buffer, &renderingInfo);

    VkViewport viewport = {
        .x        = 0.0f,
        .y        = 0.0f,
       .width    = (float)image->extent.width,
        .height   = (float)image->extent.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(buffer, 0, 1, &viewport);

    VkRect2D scissor = { .offset = { 0, 0 }, .extent = image->extent };
    vkCmdSetScissor(buffer, 0, 1, &scissor);

    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(buffer, 0, 1, &mesh->gpuVertexBuffer.buffer, &offset);
    vkCmdBindIndexBuffer(buffer, mesh->gpuIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

    /* Opaque and alpha-tested surfaces first, then blended ones from far to near so
     * each blends over what's behind it. Distances are to submesh bounds centres. */
    PhPipeline *bound      = NULL;
    BlendDraw  *blendDraws = malloc(sizeof(BlendDraw) * (mesh->subMeshes.len ? mesh->subMeshes.len : 1));
    uint32_t    blendCount = 0;
    PH_CHECK_OR_RETURN(PH_LOG_ERROR, blendDraws != NULL, PH_ERR_OUT_OF_MEMORY);

    for (uint32_t s = 0; s < mesh->subMeshes.len; s++)
    {
        PhSubMesh  *sub = &mesh->subMeshes.data[s];
        PhMaterial *mat = &mesh->materials.data[sub->materialHandle];
        if (mat->alphaMode == PH_ALPHA_MODE_BLEND)
        {
            vec3 center;
            glm_vec3_center(sub->boundsMin, sub->boundsMax, center);
            blendDraws[blendCount++] = (BlendDraw){
                .subMesh    = s,
                .distanceSq = glm_vec3_distance2(center, pMVP->mvp.cameraPosition),
            };
            continue;
        }
        PhPipeline *pipeline = mat->doubleSided ? &pipelines->opaqueTwoSided : &pipelines->opaque;
        PH_CHECK(PH_LOG_ERROR, _draw_submesh(device, buffer, pipeline, &bound, mesh, s, &pushData));
    }

    /* Sky behind everything opaque: it's drawn at the far plane and only passes the
     * depth test where nothing was drawn. Before blended surfaces, so they blend over it. */
    if (pMVP->hasSky)
    {
        SkyPushData skyPush = { .intensity = SKY_INTENSITY, .yaw = SKY_YAW };
        mat4 viewProj;
        glm_mat4_mul(pMVP->mvp.projection, pMVP->mvp.view, viewProj);
        glm_mat4_inv(viewProj, skyPush.invViewProj);
        glm_vec4_copy(pMVP->mvp.cameraPosition, skyPush.cameraPosition);

        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->sky.pipeline);
        bound = &pipelines->sky;
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines->sky.layout, 0, 1, &pMVP->skySet, 0, NULL);
        vkCmdPushConstants(buffer, pipelines->sky.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(skyPush), &skyPush);
        vkCmdDraw(buffer, 3, 1, 0, 0);
    }

    qsort(blendDraws, blendCount, sizeof(BlendDraw), _blend_draw_far_first);
    for (uint32_t i = 0; i < blendCount; i++)
        PH_CHECK(PH_LOG_ERROR, _draw_submesh(device, buffer, &pipelines->blend, &bound, mesh, blendDraws[i].subMesh, &pushData));
    free(blendDraws);

    vkCmdEndRendering(buffer);
    PH_VK_CHECK(PH_LOG_ERROR, vkEndCommandBuffer(buffer));


    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkSubmitInfo submitInfo = {
        .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext                = NULL,
        .waitSemaphoreCount   = 1,
        .pWaitSemaphores      = pWait,
        .pWaitDstStageMask    = &waitStage,
        .commandBufferCount   = 1,
        .pCommandBuffers      = &buffer,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores    = &finishedSemaphore,
    };

    PH_CHECK(PH_LOG_ERROR, 
        ph_device_queue_submit(device, PH_QUEUE_TYPE_GRAPHICS_BIT, &submitInfo));
    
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
    PhImage presentImage                        = { 0 };
    PhPerFrameResourceHandle depthImageHandle   = 0;
    PhMesh  mesh                                = { 0 };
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

    presentOptions = (PhPresentOptions) {
        .format = {
            .format = VK_FORMAT_B8G8R8A8_SRGB,
            .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        },
        .mode = VK_PRESENT_MODE_FIFO_KHR
    };
    chosenDevice = deviceInfos.ptr[0].handle;
    PH_CHECK(PH_LOG_ERROR, ph_device_window_attach(chosenDevice, hWindow, presentOptions));
    PH_CHECK(PH_LOG_ERROR, ph_create_shader_module(deviceInfos.ptr[0].handle, SHADER_DIR "/triangle.spv", &triangleShader));

    VkFormat colorFormat = VK_FORMAT_B8G8R8A8_SRGB;
    PhColorBlendAttachmentOptions blendAttachment = PH_COLOR_BLEND_ATTACHMENT_OPTIONS_DEFAULT;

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
    pipelineOptions.pColorAttachmentFormats = &colorFormat;
    pipelineOptions.colorAttachmentCount    = 1;
    pipelineOptions.pColorBlendAttachments  = &blendAttachment;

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
    skyOptions.pColorAttachmentFormats            = &colorFormat;
    skyOptions.colorAttachmentCount               = 1;
    skyOptions.pColorBlendAttachments             = &blendAttachment;
    PH_CHECK(PH_LOG_ERROR, ph_create_graphics_pipeline(chosenDevice, skyOptions, &pipelines.sky));
    PH_CHECK(PH_LOG_ERROR, ph_device_create_staging_buffer(chosenDevice, 1024*1024*256));
    PH_CHECK(PH_LOG_ERROR, ph_mesh_create_from_file(chosenDevice, ASSET_DIR "/sponza/main_sponza/NewSponza_Main_glTF_003.gltf", &mesh));

    PhExtent2D extent;
    PH_CHECK(PH_LOG_ERROR, ph_device_extent_get(chosenDevice, &extent));
    PH_CHECK(PH_LOG_ERROR,
        ph_device_per_frame_register(chosenDevice, sizeof(PhImage),
            _depth_image_create, _depth_image_destroy, _depth_image_recreate, &depthImageHandle));
    PH_CHECK(PH_LOG_ERROR, ph_device_per_frame_create(chosenDevice, depthImageHandle, &extent));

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
    PH_CHECK(PH_LOG_ERROR, createLanternLights(chosenDevice, &mesh, &mvp));
    /* The sky may replace this with the direction of the sun it shows. */
    glm_vec4_copy((vec4)SUN_DIRECTION, mvp.mvp.sunDirection);
    PH_CHECK(PH_LOG_ERROR, loadSky(chosenDevice, &pipelines.sky, &mvp));
    /* Also waits for the light buffer and sky uploads. */
    PH_CHECK(PH_LOG_ERROR, renderShadowMap(chosenDevice, &shadowPipeline, &mesh, &mvp));

    PH_CHECK(PH_LOG_ERROR, initMVP(chosenDevice, &pipelines.opaque, &mesh, &mvp));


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
        PH_CHECK(PH_LOG_ERROR, updateMVP(chosenDevice, &mvp, frameIdx));
        PH_CHECK(PH_LOG_ERROR, renderTriangle(chosenDevice, &pipelines, &mesh, &presentImage, pDepthImage, &presentImage.readySemaphore, &renderSemaphore, &mvp));
        PH_CHECK(PH_LOG_ERROR, ph_device_present(chosenDevice, &renderSemaphore, 1UL));
        ph_window_poll_events(hWindow);

        frameCount++;
        double now = glfwGetTime();
        if (now - lastTime >= 1.0) {
            printf("FPS: %lu\n", frameCount);
            frameCount = 0;
            lastTime = now;
        }
    }

    return 0;
}
