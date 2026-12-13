// Combines the scene targets into the HDR colour target:
// direct (contact-shadowed) + response * (sky light * AO + bounce light)
// + reflectance * reflected light * AO, with AO and bounce blurred.
#include "screenspace.slang"

struct CompositePushData
{
    Frame *pFrame;
    float aoStrength; // 0: no AO, 1: full
    float giStrength; // scale of the bounce light
};

[[vk::push_constant]]
CompositePushData pushData;

// Nearest filtering unless noted
[[vk::binding(0, 0)]]
Sampler2D directTexture;
[[vk::binding(1, 0)]]
Sampler2D ambientTexture;
[[vk::binding(2, 0)]]
Sampler2D aoTexture;
[[vk::binding(3, 0)]]
Sampler2D depthTexture;
[[vk::binding(4, 0)]]
Sampler2D giTexture; // lower resolution, bilinear filtering
[[vk::binding(5, 0)]]
Sampler2D reflectanceTexture; // rgb: share of reflected light returned, a: roughness
[[vk::binding(6, 0)]]
Sampler2D ssrTexture; // lower resolution, bilinear: light arriving along the reflection
[[vk::binding(7, 0)]]
Sampler2D normalTexture; // octahedral world-space normal

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

float viewDepth(Frame frame, float2 uv)
{
    float d = depthTexture.SampleLevel(uv, 0.0).r;
    float4 p = mul(frame.invProjection, float4(uv * 2.0 - 1.0, d, 1.0));
    return p.z / p.w;
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float4 directSample = directTexture.SampleLevel(input.uv, 0.0);
    float3 direct = directSample.rgb;
    float3 response = ambientTexture.SampleLevel(input.uv, 0.0).rgb;

    // 3x3 blurs of the noisy AO and bounce light, weighted down across depth
    // discontinuities; TAA does most of the denoising over time. Bounce light is
    // noisier and at lower resolution, so its taps are two pixels apart.
    uint width, height;
    aoTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    float centerZ = viewDepth(frame, input.uv);
    float2 aoSum = float2(0.0);
    float aoWeightSum = 0.0;
    float3 giSum = float3(0.0);
    float giWeightSum = 0.0;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            float2 uv = input.uv + float2(x, y) * texel;
            float w = 1.0 / (1.0 + 40.0 * abs(viewDepth(frame, uv) - centerZ) / max(abs(centerZ), 0.1));
            aoSum += aoTexture.SampleLevel(uv, 0.0).rg * w;
            aoWeightSum += w;

            float2 giUv = input.uv + float2(x, y) * texel * 2.0;
            float giW = 1.0 / (1.0 + 40.0 * abs(viewDepth(frame, giUv) - centerZ) / max(abs(centerZ), 0.1));
            giSum += giTexture.SampleLevel(giUv, 0.0).rgb * giW;
            giWeightSum += giW;
        }
    }
    float2 occlusion = aoSum / aoWeightSum;
    float ao = lerp(1.0, occlusion.x, pushData.aoStrength);
    // Contact shadows darken only the sunlit share of the direct light.
    direct *= 1.0 - directSample.a * (1.0 - occlusion.y);
    float3 bounce = giSum / giWeightSum * pushData.giStrength;

    // Reflections are occluded like ambient light: a crude but cheap specular occlusion.
    float3 reflectance = reflectanceTexture.SampleLevel(input.uv, 0.0).rgb;
    float3 reflection = reflectance * ssrTexture.SampleLevel(input.uv, 0.0).rgb * ao;
    float3 skyLight = skyAmbient(frame, octDecode(normalTexture.SampleLevel(input.uv, 0.0).rg));
    float3 color = direct + response * (skyLight * ao + bounce) + reflection;
    return float4(color, 1.0);
}
