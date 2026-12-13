// Temporal anti-aliasing. Each frame is rendered with a different sub-pixel offset of
// the projection; this pass blends it into the accumulated history, reprojected by the
// camera's motion (the scene itself is static). History is clipped to the range of
// colours around the pixel this frame, so it can't drag stale colours (ghosting).
// Blending happens on colours compressed by 1 / (1 + luminance), so a single very
// bright sample can't dominate the average and flicker.
#include "screenspace.slang"

struct TaaPushData
{
    Frame *pFrame;
    float currentWeight; // share of this frame in the result
    uint historyValid;   // 0 on the first frame and after a resize
};

[[vk::push_constant]]
TaaPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D currentTexture; // nearest
[[vk::binding(1, 0)]]
Sampler2D historyTexture; // bilinear
[[vk::binding(2, 0)]]
Sampler2D depthTexture;   // nearest

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

float luminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 compress(float3 c)
{
    return c / (1.0 + luminance(c));
}

float3 decompress(float3 c)
{
    return c / max(1.0 - luminance(c), 1e-4);
}

float3 rgbToYCoCg(float3 c)
{
    return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0.0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25)));
}

float3 yCoCgToRgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Pulls q towards the centre of the box until it lies inside it.
float3 clipToBox(float3 boxMin, float3 boxMax, float3 q)
{
    float3 center = 0.5 * (boxMax + boxMin);
    float3 extent = 0.5 * (boxMax - boxMin) + 1e-5;
    float3 v = q - center;
    float3 units = abs(v / extent);
    float m = max(units.x, max(units.y, units.z));
    return m > 1.0 ? center + v / m : q;
}

// Catmull-Rom filtered history in 5 bilinear taps (after Jorge Jimenez / MJP); sharper
// than bilinear, so repeated resampling doesn't blur the image.
float3 sampleHistory(float2 uv, float2 size)
{
    float2 position = uv * size;
    float2 center = floor(position - 0.5) + 0.5;
    float2 f = position - center;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 tc0 = (center - 1.0) / size;
    float2 tc3 = (center + 2.0) / size;
    float2 tc12 = (center + w2 / w12) / size;

    float3 result = historyTexture.SampleLevel(float2(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y)
                  + historyTexture.SampleLevel(float2(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y)
                  + historyTexture.SampleLevel(float2(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y)
                  + historyTexture.SampleLevel(float2(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y)
                  + historyTexture.SampleLevel(float2(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    float weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(result / weight, 0.0);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    uint width, height;
    currentTexture.GetDimensions(width, height);
    float2 size = float2(width, height);
    float2 texel = 1.0 / size;

    // Colour range of the 3x3 neighbourhood (mean and standard deviation), and its
    // nearest depth, so edges move with the foreground object.
    float3 current = float3(0.0);
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float nearestDepth = 1.0;
    float2 nearestUv = input.uv;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            float2 uv = input.uv + float2(x, y) * texel;
            float3 c = compress(min(currentTexture.SampleLevel(uv, 0.0).rgb, 60000.0));
            if (x == 0 && y == 0)
                current = c;
            float3 ycocg = rgbToYCoCg(c);
            m1 += ycocg;
            m2 += ycocg * ycocg;
            float d = depthTexture.SampleLevel(uv, 0.0).r;
            if (d < nearestDepth)
            {
                nearestDepth = d;
                nearestUv = uv;
            }
        }
    }

    if (pushData.historyValid == 0)
        return float4(decompress(current), 1.0);

    // Where this surface was last frame. Positions are unjittered on both sides, so a
    // still camera gives no motion.
    float3 viewPos = viewPosition(frame, nearestUv, nearestDepth);
    float4 previousClip = mul(frame.reprojection, float4(viewPos, 1.0));
    float2 previousNdc = previousClip.xy / previousClip.w;
    float2 currentNdc = nearestUv * 2.0 - 1.0 - frame.taaParams.xy;
    float2 historyUv = input.uv + (previousNdc - currentNdc) * 0.5;
    if (any(historyUv < 0.0) || any(historyUv > 1.0))
        return float4(decompress(current), 1.0);

    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
    float3 history = rgbToYCoCg(compress(sampleHistory(historyUv, size)));
    history = yCoCgToRgb(clipToBox(mean - sigma * 1.25, mean + sigma * 1.25, history));

    float3 result = lerp(history, current, pushData.currentWeight);
    return float4(decompress(result), 1.0);
}
