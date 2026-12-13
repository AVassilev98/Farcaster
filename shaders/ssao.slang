// Screen-space ambient occlusion from the depth buffer: the fraction of a hemisphere
// above each pixel that scene geometry blocks within `radius`.
#include "common.slang"

struct SsaoPushData
{
    Frame *pFrame;
    float radius; // world units (metres)
    float bias;   // metres; ignores occluders closer than this to the sample
    float power;  // contrast of the result
    uint _pad;
};

[[vk::push_constant]]
SsaoPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D depthTexture; // nearest filtering

static const uint SAMPLE_COUNT = 16;

struct VertexOutput
{
    float4 sv_position : SV_Position;
    float2 uv : TEXCOORD;
};

[shader("vertex")]
VertexOutput vertMain(uint vertexID: SV_VertexID)
{
    float2 ndc = fullscreenNdc(vertexID);
    VertexOutput output;
    output.sv_position = float4(ndc, 0.0, 1.0);
    output.uv = ndc * 0.5 + 0.5;
    return output;
}

float3 viewPosition(Frame frame, float2 uv, float depth)
{
    float4 p = mul(frame.invProjection, float4(uv * 2.0 - 1.0, depth, 1.0));
    return p.xyz / p.w;
}

float3 viewPositionAt(Frame frame, float2 uv)
{
    return viewPosition(frame, uv, depthTexture.SampleLevel(uv, 0.0).r);
}

// Interleaved gradient noise (Jimenez 2014): cheap per-pixel rotation
float interleavedGradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

[shader("fragment")]
float fragMain(VertexOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float depth = depthTexture.SampleLevel(input.uv, 0.0).r;
    if (depth >= 1.0)
        return 1.0; // sky

    uint width, height;
    depthTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);

    // View-space position; the camera looks down -Z
    float3 P = viewPosition(frame, input.uv, depth);

    // Normal from neighbouring depths, using the nearer neighbour on each axis so
    // silhouettes don't bend it
    float3 Pr = viewPositionAt(frame, input.uv + float2(texel.x, 0.0));
    float3 Pl = viewPositionAt(frame, input.uv - float2(texel.x, 0.0));
    float3 Pd = viewPositionAt(frame, input.uv + float2(0.0, texel.y));
    float3 Pu = viewPositionAt(frame, input.uv - float2(0.0, texel.y));
    float3 dx = abs(Pr.z - P.z) < abs(P.z - Pl.z) ? Pr - P : P - Pl;
    float3 dy = abs(Pd.z - P.z) < abs(P.z - Pu.z) ? Pd - P : P - Pu;
    float3 N = normalize(cross(dy, dx));
    if (dot(N, -P) < 0.0)
        N = -N;

    // Randomly rotated basis around the normal
    float angle = interleavedGradientNoise(input.sv_position.xy) * 2.0 * PI;
    float3 random = float3(cos(angle), sin(angle), 0.0);
    float3 T = random - N * dot(random, N);
    T = dot(T, T) > 1e-6 ? normalize(T) : normalize(cross(N, float3(0.0, 1.0, 0.0)));
    float3 B = cross(N, T);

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

        float4 clip = mul(frame.projection, float4(S, 1.0));
        float2 uv = clip.xy / clip.w * 0.5 + 0.5;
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

    return pow(saturate(1.0 - occlusion / float(SAMPLE_COUNT)), pushData.power);
}
