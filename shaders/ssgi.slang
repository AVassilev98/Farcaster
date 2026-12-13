// Screen-space global illumination: one bounce of light from on-screen surfaces.
// Each pixel marches a few cosine-distributed rays through the depth buffer; where a
// ray passes behind a surface, that surface's direct light is what arrives along it.
// Output is irradiance / pi, so the composite multiplies it by albedo for bounce light.
#include "screenspace.slang"

struct SsgiPushData
{
    Frame *pFrame;
    float maxDistance; // metres a ray travels
    float thickness;   // metres a surface is assumed to extend behind its depth
    float maxRadiance; // firefly clamp: brightest radiance one ray may bring back
    uint _pad;
};

[[vk::push_constant]]
SsgiPushData pushData;

// Nearest filtering
[[vk::binding(0, 0)]]
Sampler2D depthTexture;
[[vk::binding(1, 0)]]
Sampler2D directTexture;

// Few rays: the noise changes every frame and TAA averages it over many frames.
static const uint RAY_COUNT = 3;
static const uint STEP_COUNT = 12;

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
    float depth = depthTexture.SampleLevel(input.uv, 0.0).r;
    if (depth >= 1.0)
        return float4(0.0, 0.0, 0.0, 1.0); // sky

    uint width, height;
    depthTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);

    float3 P = viewPosition(frame, input.uv, depth);
    float3 N = reconstructNormal(frame, depthTexture, input.uv, P, texel);
    float noise = animatedNoise(frame, input.sv_position.xy);
    float3 T, B;
    basisAround(N, noise * 2.0 * PI, T, B);

    float3 sum = float3(0.0);
    for (uint r = 0; r < RAY_COUNT; r++)
    {
        // Cosine-weighted direction: radius from a stratified sequence, angle offset per ray
        float u = (float(r) + frac(noise * 7.0 + 0.5)) / float(RAY_COUNT);
        float phi = float(r) * 2.39996323;
        float s = sqrt(u);
        float3 dir = T * (s * cos(phi)) + B * (s * sin(phi)) + N * sqrt(1.0 - u);

        float3 origin = P + N * 0.05;
        for (uint i = 0; i < STEP_COUNT; i++)
        {
            // Quadratic step spacing: fine near the surface, coarse further out
            float t = (float(i) + noise) / float(STEP_COUNT);
            float3 S = origin + dir * (pushData.maxDistance * t * t);
            float2 uv = projectToUv(frame, S);
            if (any(uv < 0.0) || any(uv > 1.0))
                break;
            float sceneDepth = depthTexture.SampleLevel(uv, 0.0).r;
            if (sceneDepth >= 1.0)
                continue;
            float sceneZ = viewPosition(frame, uv, sceneDepth).z;
            float behind = sceneZ - S.z; // > 0: the ray point is behind the visible surface
            if (behind > 0.02 && behind < pushData.thickness)
            {
                // Clamp rare very bright hits (bulbs, sunlit patches): with few rays per
                // pixel they would otherwise show up as speckles
                float3 radiance = directTexture.SampleLevel(uv, 0.0).rgb;
                float luminance = dot(radiance, float3(0.2126, 0.7152, 0.0722));
                if (luminance > pushData.maxRadiance)
                    radiance *= pushData.maxRadiance / luminance;
                sum += radiance;
                break;
            }
        }
    }
    return float4(sum / float(RAY_COUNT), 1.0);
}
