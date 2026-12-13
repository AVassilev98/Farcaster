// Screen-space ambient occlusion from the depth buffer: the fraction of a hemisphere
// above each pixel that scene geometry blocks within `radius`. Also contact shadows:
// whether geometry blocks a short ray towards the sun, for small-scale shadows the
// shadow map is too coarse to resolve.
// Output r: ambient occlusion, g: sun visibility (1 lit, 0 shadowed).
#include "screenspace.slang"

struct SsaoPushData
{
    Frame *pFrame;
    float radius; // world units (metres)
    float bias;   // metres; ignores occluders closer than this to the sample
    float power;  // contrast of the result
    float contactLength; // metres a contact shadow ray travels
};

[[vk::push_constant]]
SsaoPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D depthTexture; // nearest filtering

// Few samples: the noise changes every frame and TAA averages it over many frames.
static const uint SAMPLE_COUNT = 8;
static const uint CONTACT_STEPS = 12;
static const float CONTACT_THICKNESS = 0.15; // metres an occluder is assumed to extend behind its depth

// Marches from P towards the sun in view space; 0 if the depth buffer blocks the way.
float contactShadow(Frame frame, float3 P, float3 N, float noise)
{
    float3 L = normalize(mul(float3x3(frame.view), frame.sunDirection.xyz));
    if (dot(N, L) <= 0.0)
        return 1.0; // facing away: no sunlight to shadow
    // Depth precision falls with distance, so the bias grows with it.
    float bias = 0.01 + 0.002 * abs(P.z);
    float3 start = P + N * bias;
    for (uint i = 0; i < CONTACT_STEPS; i++)
    {
        float t = (float(i) + noise) / float(CONTACT_STEPS) * pushData.contactLength;
        float3 S = start + L * t;
        float2 uv = projectToUv(frame, S);
        if (any(uv < 0.0) || any(uv > 1.0) || S.z > -0.05)
            break;
        float sceneDepth = depthTexture.SampleLevel(uv, 0.0).r;
        if (sceneDepth >= 1.0)
            continue;
        float difference = viewPosition(frame, uv, sceneDepth).z - S.z;
        if (difference > bias && difference < CONTACT_THICKNESS)
            return 0.0;
    }
    return 1.0;
}

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

[shader("fragment")]
float2 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float depth = depthTexture.SampleLevel(input.uv, 0.0).r;
    if (depth >= 1.0)
        return float2(1.0, 1.0); // sky

    uint width, height;
    depthTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);

    // View-space position; the camera looks down -Z
    float3 P = viewPosition(frame, input.uv, depth);
    float3 N = reconstructNormal(frame, depthTexture, input.uv, P, texel);

    // Randomly rotated basis around the normal
    float3 T, B;
    float noise = animatedNoise(frame, input.sv_position.xy);
    basisAround(N, noise * 2.0 * PI, T, B);

    float occlusion = 0.0;
    for (uint i = 0; i < SAMPLE_COUNT; i++)
    {
        // Golden-angle spiral over the hemisphere; lengths spread so more samples sit close
        float t = (float(i) + 0.5) / float(SAMPLE_COUNT);
        float phi = float(i) * 2.39996323;
        float r = sqrt(t);
        float3 h = float3(r * cos(phi), r * sin(phi), sqrt(1.0 - t));
        float s = (float((i * 7) % SAMPLE_COUNT) + 0.5) / float(SAMPLE_COUNT);
        float3 S = P + (T * h.x + B * h.y + N * h.z) * pushData.radius * lerp(0.1, 1.0, s * s);

        float2 uv = projectToUv(frame, S);
        if (any(uv < 0.0) || any(uv > 1.0))
            continue;
        float sceneDepth = depthTexture.SampleLevel(uv, 0.0).r;
        if (sceneDepth >= 1.0)
            continue;
        float sceneZ = viewPosition(frame, uv, sceneDepth).z;

        // Only count occluders within the radius, fading out beyond it
        float range = smoothstep(0.0, 1.0, pushData.radius / abs(P.z - sceneZ));
        occlusion += (sceneZ >= S.z + pushData.bias ? 1.0 : 0.0) * range;
    }

    float ao = pow(saturate(1.0 - occlusion / float(SAMPLE_COUNT)), pushData.power);
    return float2(ao, contactShadow(frame, P, N, frac(noise * 3.7 + 0.31)));
}
