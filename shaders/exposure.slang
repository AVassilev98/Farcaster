// Auto exposure, into a 1x1 target. Meters the scene's average log luminance from a small
// level of the bloom chain, weighting the centre of the screen more, and moves the
// stored value towards it over time, the way eyes adapt.
// Output r: adapted average log2 luminance.
#include "screenspace.slang"

struct ExposurePushData
{
    float deltaTime;   // seconds since last frame
    float adaptSpeed;  // per second: higher adapts faster
    uint historyValid; // 0: no previous value, take the metered one directly
    float _pad;
};

[[vk::push_constant]]
ExposurePushData pushData;

[[vk::binding(0, 0)]]
Sampler2D sceneTexture;    // small bloom level, bilinear
[[vk::binding(1, 0)]]
Sampler2D previousTexture; // last frame's result, 1x1

static const uint GRID_X = 32;
static const uint GRID_Y = 20;

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    float sum = 0.0;
    float weightSum = 0.0;
    for (uint y = 0; y < GRID_Y; y++)
    {
        for (uint x = 0; x < GRID_X; x++)
        {
            float2 uv = (float2(x, y) + 0.5) / float2(GRID_X, GRID_Y);
            float3 c = min(sceneTexture.SampleLevel(uv, 0.0).rgb, 60000.0);
            float luminance = max(dot(c, float3(0.2126, 0.7152, 0.0722)), 1e-4);
            // Centre-weighted: the middle counts four times as much as the corners.
            float w = lerp(1.0, 0.25, saturate(length(uv - 0.5) * 1.414));
            sum += log2(luminance) * w;
            weightSum += w;
        }
    }
    float metered = sum / weightSum;
    if (pushData.historyValid == 0)
        return float4(metered, 0.0, 0.0, 1.0);

    float previous = previousTexture.SampleLevel(float2(0.5, 0.5), 0.0).r;
    float blend = 1.0 - exp(-pushData.deltaTime * pushData.adaptSpeed);
    return float4(lerp(previous, metered, blend), 0.0, 0.0, 1.0);
}
