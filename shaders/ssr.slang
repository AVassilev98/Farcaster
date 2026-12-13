// Screen-space reflections at reduced resolution. Each pixel marches its reflection ray
// in view space against the depth buffer; where the ray hits something on screen, the
// light it brings back is read from last frame's image (reprojected, so it includes
// all lighting). Elsewhere it falls back to the prefiltered sky, dimmed like the
// ambient light. Rough surfaces jitter the ray within their GGX lobe, a different
// direction each frame, and TAA averages the result into a blurred reflection.
// Output rgb: light arriving along the reflection, before the surface's reflectance.
#include "screenspace.slang"

struct SsrPushData
{
    Frame *pFrame;
    float maxDistance;  // metres a reflection ray travels
    float thickness;    // metres a surface is assumed to extend behind its depth
    float maxRoughness; // rougher surfaces reflect only the sky
    uint historyValid;  // 0: no last frame to read hits from
};

[[vk::push_constant]]
SsrPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D depthTexture; // nearest
[[vk::binding(1, 0)]]
Sampler2D reflectanceTexture; // nearest; rgb: reflectance, a: roughness
[[vk::binding(2, 0)]]
Sampler2D historyTexture; // last frame's colour, bilinear
[[vk::binding(3, 0)]]
Sampler2D reflectionMap; // prefiltered sky, as in shading.slang

static const uint STEP_COUNT = 24;
static const uint REFINE_COUNT = 4;

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

float3 skyReflection(float3 worldR, float roughness)
{
    uint width, height, levels;
    reflectionMap.GetDimensions(0, width, height, levels);
    float u = atan2(-worldR.z, -worldR.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(worldR.y, -1.0, 1.0)) / PI;
    return reflectionMap.SampleLevel(float2(u, v), roughness * float(levels - 1)).rgb;
}

// How far the scene surface at S's screen position is in front of S (positive: S is
// behind it); a large value means no usable surface there.
float depthDifference(Frame frame, float3 S, out float2 uv)
{
    uv = projectToUv(frame, S);
    float sceneDepth = depthTexture.SampleLevel(uv, 0.0).r;
    if (sceneDepth >= 1.0)
        return -1e6;
    return viewPosition(frame, uv, sceneDepth).z - S.z;
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float depth = depthTexture.SampleLevel(input.uv, 0.0).r;
    float4 surface = reflectanceTexture.SampleLevel(input.uv, 0.0);
    if (depth >= 1.0 || max(surface.r, max(surface.g, surface.b)) < 1e-3)
        return float4(0.0, 0.0, 0.0, 1.0);
    float roughness = surface.a;

    uint width, height;
    depthTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    float3 P = viewPosition(frame, input.uv, depth);
    float3 N = reconstructNormal(frame, depthTexture, input.uv, P, texel);
    float3 V = normalize(-P);

    // GGX-distributed half vector around N, so rough surfaces scatter their rays.
    float noise = animatedNoise(frame, input.sv_position.xy);
    float noise2 = frac(noise * 7.13 + 0.37);
    float alpha = roughness * roughness;
    float cosTheta = sqrt((1.0 - noise2) / (1.0 + (alpha * alpha - 1.0) * noise2));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    float3 T, B;
    basisAround(N, 0.0, T, B);
    float phi = 2.0 * PI * noise;
    float3 H = normalize(T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + N * cosTheta);
    float3 R = reflect(-V, H);
    if (dot(R, N) <= 0.0)
        R = reflect(-V, N);

    // World-space direction: the inverse of the view's rotation is its transpose.
    float3 sky = skyReflection(mul(R, float3x3(frame.view)), roughness) * frame.ambientColor.w;
    if (pushData.historyValid == 0 || roughness > pushData.maxRoughness)
        return float4(sky, 1.0);

    // Steps grow with distance: fine near the surface, where most hits are.
    float previousT = 0.0;
    float hitT = -1.0;
    float2 hitUv = float2(0.0);
    for (uint i = 1; i <= STEP_COUNT; i++)
    {
        float s = (float(i) - 1.0 + noise) / float(STEP_COUNT);
        float t = pushData.maxDistance * s * s + 0.02;
        float3 S = P + R * t;
        if (S.z > -0.05)
            break; // behind the camera
        float2 uv;
        float difference = depthDifference(frame, S, uv);
        if (any(uv < 0.0) || any(uv > 1.0))
            break;
        if (difference > 0.0 && difference < pushData.thickness + t * 0.02)
        {
            // Binary search between the last step in front and this one.
            float lo = previousT, hi = t;
            for (uint j = 0; j < REFINE_COUNT; j++)
            {
                float mid = 0.5 * (lo + hi);
                float2 midUv;
                if (depthDifference(frame, P + R * mid, midUv) > 0.0)
                    hi = mid;
                else
                    lo = mid;
            }
            hitT = hi;
            depthDifference(frame, P + R * hi, hitUv);
            break;
        }
        previousT = t;
    }
    if (hitT < 0.0)
        return float4(sky, 1.0);

    // Where the hit point was last frame.
    float4 previousClip = mul(frame.reprojection, float4(P + R * hitT, 1.0));
    float2 previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;
    if (previousClip.w <= 0.0 || any(previousUv < 0.0) || any(previousUv > 1.0))
        return float4(sky, 1.0);
    float3 hitColor = min(historyTexture.SampleLevel(previousUv, 0.0).rgb, 60000.0);

    // Trust the hit less near the screen edges, far along the ray, and on rough surfaces.
    float2 edge = min(hitUv, 1.0 - hitUv);
    float confidence = smoothstep(0.0, 0.08, min(edge.x, edge.y));
    confidence *= 1.0 - smoothstep(0.5, 1.0, hitT / pushData.maxDistance);
    confidence *= 1.0 - smoothstep(pushData.maxRoughness * 0.6, pushData.maxRoughness, roughness);
    return float4(lerp(sky, hitColor, confidence), 1.0);
}
