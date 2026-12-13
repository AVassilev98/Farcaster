#pragma once

struct Vertex
{
    float3 position;
    float3 normal;
    float2 texCoord;
    float4 tangent;
};

static const float PI = 3.14159265359;

// Narkowicz's ACES fit, unclamped; it approaches 1.03. The fit expects its input
// pre-scaled by 0.6, which the derivative below accounts for.
static const float ACES_SCALE = 0.6;

float3 acesCurve(float3 x)
{
    x *= ACES_SCALE;
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
}

// Where HDR output leaves the SDR curve, as an output level: everything darker
// looks the same in SDR and HDR.
static const float HDR_KNEE = 0.5;

// Scene radiance to display values, linear. 1.0 is SDR white; peak is the
// display's brightest value relative to it (1 for SDR output).
float3 tonemapDisplay(float3 x, float peak)
{
    if (peak <= 1.0)
        return saturate(acesCurve(x));

    // Input where the curve reaches the knee: the root of a quadratic in 0.6 x.
    float a = 2.51 - 2.43 * HDR_KNEE;
    float b = 0.03 - 0.59 * HDR_KNEE;
    float c = -0.14 * HDR_KNEE;
    float u = (-b + sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
    float n = u * (2.51 * u + 0.03);
    float d = u * (2.43 * u + 0.59) + 0.14;
    float slope = ((5.02 * u + 0.03) * d - n * (4.86 * u + 0.59)) / (d * d) * ACES_SCALE;
    float kneeInput = u / ACES_SCALE;

    // Above the knee, an exponential shoulder with matching slope that approaches peak.
    float range = peak - HDR_KNEE;
    float3 shoulder = HDR_KNEE + range * (1.0 - exp(-(x - kneeInput) * slope / range));
    return max(select(x < kneeInput, acesCurve(x), shoulder), 0.0);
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
    float4 ambientColor; // rgb: constant ambient radiance, tinted by the sky; w: reflection map scale
    float4x4 invProjection;
    float4 displayParams; // x: display peak relative to SDR white, 1 for SDR output
    float4x4 reprojection; // view space -> last frame's unjittered clip space
    float4 taaParams;      // xy: this frame's projection jitter in NDC, z: frame number for noise
};

// One triangle covering the screen; ndc runs -1..1 across it. Vertex IDs 0, 1, 2.
float2 fullscreenNdc(uint vertexID)
{
    return float2((vertexID << 1) & 2, vertexID & 2) * 2.0 - 1.0;
}
