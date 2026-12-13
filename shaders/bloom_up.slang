// Bloom upsample: a 3x3 tent filter over the smaller level, added onto the larger
// one (the pipeline blends additively), so each level sums every level below it.
#include "bloom.slang"

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    float2 r = pushData.sourceTexel * pushData.radius;
    float2 uv = input.uv;
    float3 sum = sampleSource(uv) * 4.0;
    sum += (sampleSource(uv + float2(-r.x, 0.0)) + sampleSource(uv + float2(r.x, 0.0))
          + sampleSource(uv + float2(0.0, -r.y)) + sampleSource(uv + float2(0.0, r.y))) * 2.0;
    sum += sampleSource(uv + float2(-r.x, -r.y)) + sampleSource(uv + float2(r.x, -r.y))
         + sampleSource(uv + float2(-r.x, r.y)) + sampleSource(uv + float2(r.x, r.y));
    return float4(sum / 16.0, 1.0);
}
