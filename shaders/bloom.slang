#pragma once
// Shared by the bloom passes, which each read one lower or higher level of the chain.
#include "screenspace.slang"

struct BloomPushData
{
    float2 sourceTexel; // 1 / source resolution
    float radius;       // upsample: filter radius in source texels
    uint karisAverage;  // downsample: 1 on the first level, against fireflies
};

[[vk::push_constant]]
BloomPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D sourceTexture; // bilinear, clamped

// Half-float targets can hold infinities from very bright sky pixels; keep them finite.
float3 sampleSource(float2 uv)
{
    return min(sourceTexture.SampleLevel(uv, 0.0).rgb, 60000.0);
}

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}
