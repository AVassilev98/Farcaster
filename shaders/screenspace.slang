#pragma once
// Helpers for passes that work from the depth buffer.
#include "common.slang"

float3 viewPosition(Frame frame, float2 uv, float depth)
{
    float4 p = mul(frame.invProjection, float4(uv * 2.0 - 1.0, depth, 1.0));
    return p.xyz / p.w;
}

float3 viewPositionAt(Frame frame, Sampler2D depthTexture, float2 uv)
{
    return viewPosition(frame, uv, depthTexture.SampleLevel(uv, 0.0).r);
}

float2 projectToUv(Frame frame, float3 viewPos)
{
    float4 clip = mul(frame.projection, float4(viewPos, 1.0));
    return clip.xy / clip.w * 0.5 + 0.5;
}

// View-space normal from neighbouring depths, using the nearer neighbour on each axis
// so silhouettes don't bend it. Faces the camera (at the origin).
float3 reconstructNormal(Frame frame, Sampler2D depthTexture, float2 uv, float3 P, float2 texel)
{
    float3 Pr = viewPositionAt(frame, depthTexture, uv + float2(texel.x, 0.0));
    float3 Pl = viewPositionAt(frame, depthTexture, uv - float2(texel.x, 0.0));
    float3 Pd = viewPositionAt(frame, depthTexture, uv + float2(0.0, texel.y));
    float3 Pu = viewPositionAt(frame, depthTexture, uv - float2(0.0, texel.y));
    float3 dx = abs(Pr.z - P.z) < abs(P.z - Pl.z) ? Pr - P : P - Pl;
    float3 dy = abs(Pd.z - P.z) < abs(P.z - Pu.z) ? Pd - P : P - Pu;
    float3 N = normalize(cross(dy, dx));
    return dot(N, -P) < 0.0 ? -N : N;
}

// Orthonormal basis around N, rotated by angle
void basisAround(float3 N, float angle, out float3 T, out float3 B)
{
    float3 random = float3(cos(angle), sin(angle), 0.0);
    T = random - N * dot(random, N);
    T = dot(T, T) > 1e-6 ? normalize(T) : normalize(cross(N, float3(0.0, 1.0, 0.0)));
    B = cross(N, T);
}

// Interleaved gradient noise (Jimenez 2014): cheap per-pixel randomness
float interleavedGradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// The same noise, shifted each frame so temporal anti-aliasing averages it away.
float animatedNoise(Frame frame, float2 pixel)
{
    return interleavedGradientNoise(pixel + 5.588238 * frame.taaParams.z);
}

struct FullscreenOutput
{
    float4 sv_position : SV_Position;
    float2 uv : TEXCOORD;
};

FullscreenOutput fullscreenVertex(uint vertexID)
{
    float2 ndc = fullscreenNdc(vertexID);
    FullscreenOutput output;
    output.sv_position = float4(ndc, 0.0, 1.0);
    output.uv = ndc * 0.5 + 0.5;
    return output;
}
