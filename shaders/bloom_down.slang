// Bloom downsample: 13 bilinear taps (Jimenez, "Next Generation Post Processing in
// Call of Duty: Advanced Warfare"), halving the resolution without aliasing.
#include "bloom.slang"

float karisWeight(float3 c)
{
    return 1.0 / (1.0 + dot(c, float3(0.2126, 0.7152, 0.0722)));
}

float3 weightedAverage(float3 a, float3 b, float3 c, float3 d)
{
    float wa = karisWeight(a), wb = karisWeight(b), wc = karisWeight(c), wd = karisWeight(d);
    return (a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    float2 t = pushData.sourceTexel;
    float2 uv = input.uv;
    float3 a = sampleSource(uv + t * float2(-2.0, 2.0));
    float3 b = sampleSource(uv + t * float2(0.0, 2.0));
    float3 c = sampleSource(uv + t * float2(2.0, 2.0));
    float3 d = sampleSource(uv + t * float2(-2.0, 0.0));
    float3 e = sampleSource(uv);
    float3 f = sampleSource(uv + t * float2(2.0, 0.0));
    float3 g = sampleSource(uv + t * float2(-2.0, -2.0));
    float3 h = sampleSource(uv + t * float2(0.0, -2.0));
    float3 i = sampleSource(uv + t * float2(2.0, -2.0));
    float3 j = sampleSource(uv + t * float2(-1.0, 1.0));
    float3 k = sampleSource(uv + t * float2(1.0, 1.0));
    float3 l = sampleSource(uv + t * float2(-1.0, -1.0));
    float3 m = sampleSource(uv + t * float2(1.0, -1.0));

    // Five overlapping 2x2 boxes: the inner one weighted 0.5, the corner ones 0.125.
    // On the first level each box is averaged by inverse luminance, so a single very
    // bright pixel (the sun, a specular glint) can't flicker into a large blob.
    float3 result;
    if (pushData.karisAverage != 0)
    {
        result = weightedAverage(j, k, l, m) * 0.5
               + (weightedAverage(a, b, d, e) + weightedAverage(b, c, e, f)
                + weightedAverage(d, e, g, h) + weightedAverage(e, f, h, i)) * 0.125;
    }
    else
    {
        result = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    return float4(result, 1.0);
}
