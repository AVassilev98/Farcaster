// Final pass: mixes bloom into the HDR scene and maps it to the display.
#include "screenspace.slang"

struct TonemapPushData
{
    Frame *pFrame;
    float bloomStrength; // fraction of light scattered into the bloom
    float bloomLevels;   // levels summed into the bloom texture
};

[[vk::push_constant]]
TonemapPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D sceneTexture; // nearest
[[vk::binding(1, 0)]]
Sampler2D bloomTexture; // half resolution, bilinear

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
    float3 color = lerp(scene, bloom, pushData.bloomStrength);
    return float4(tonemapDisplay(color, frame.displayParams.x), 1.0);
}
