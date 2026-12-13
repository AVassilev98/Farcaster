#pragma once

struct Vertex
{
    float3 position;
    float3 normal;
    float2 texCoord;
    float4 tangent;
};

static const float PI = 3.14159265359;

// Narkowicz's ACES fit; input is linear HDR, output linear [0, 1].
// The fit expects its input pre-scaled by 0.6.
float3 tonemapACES(float3 x)
{
    x *= 0.6;
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

struct Frame
{
    float4x4 model;
    float4x4 view;
    float4x4 projection;
    float4 cameraPosition;
    float4 sunDirection; // xyz: direction towards the sun
    float4 sunColor;     // rgb: radiance
    float4x4 lightViewProj;
    float4 shadowParams; // x: shadow map texel size in world units, y: 1 / shadow map resolution
    float4 ambientColor; // rgb: constant ambient radiance, tinted by the sky
    float4x4 invProjection;
};

// One triangle covering the screen; ndc runs -1..1 across it. Vertex IDs 0, 1, 2.
float2 fullscreenNdc(uint vertexID)
{
    return float2((vertexID << 1) & 2, vertexID & 2) * 2.0 - 1.0;
}
