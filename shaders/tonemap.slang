// Final pass: mixes bloom into the HDR scene, applies the auto exposure and maps the
// result to the display.
#include "screenspace.slang"

struct TonemapPushData
{
    Frame *pFrame;
    float bloomStrength; // fraction of light scattered into the bloom
    float bloomLevels;   // levels summed into the bloom texture
    float exposureKey;   // the brightness the scene's average luminance is mapped to
    float minExposure;
    float maxExposure;
    float _pad;
};

[[vk::push_constant]]
TonemapPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D sceneTexture; // nearest
[[vk::binding(1, 0)]]
Sampler2D bloomTexture; // half resolution, bilinear
[[vk::binding(2, 0)]]
Sampler2D exposureTexture; // 1x1, r: adapted average log2 luminance

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float3 scene = sceneTexture.SampleLevel(input.uv, 0.0).rgb;
    float3 bloom = min(bloomTexture.SampleLevel(input.uv, 0.0).rgb, 60000.0) / pushData.bloomLevels;
    float averageLog = exposureTexture.SampleLevel(float2(0.5, 0.5), 0.0).r;
    float exposure = clamp(pushData.exposureKey / exp2(averageLog), pushData.minExposure, pushData.maxExposure);
    float3 color = lerp(scene, bloom, pushData.bloomStrength) * exposure;
    return float4(tonemapDisplay(color, frame.displayParams.x), 1.0);
}
