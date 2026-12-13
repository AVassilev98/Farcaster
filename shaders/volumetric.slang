// Sunlight scattered by the air (light shafts), at reduced resolution. Each pixel marches
// its view ray up to the visible surface, testing the shadow map at every step, and
// integrates in-scattering (energy-conserving per step, after Hillaire, "Physically
// Based and Unified Volumetric Rendering in Frostbite"). Step positions are offset by
// per-pixel noise that changes every frame, for TAA to average.
// Output rgb: light scattered towards the camera; a: transmittance to the surface.
#include "screenspace.slang"

struct VolumetricPushData
{
    Frame *pFrame;
    float density;     // scattering coefficient, per metre
    float anisotropy;  // Henyey-Greenstein g: 0 scatters evenly, towards 1 mostly forwards
    float maxDistance; // metres marched, for rays that hit the sky
    uint stepCount;
    float sunIntensity; // scales sunlight scattered by the air, without thickening it
    float _pad;
};

[[vk::push_constant]]
VolumetricPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D depthTexture; // nearest
[[vk::binding(1, 0)]]
Sampler2DShadow shadowMap;

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

float henyeyGreenstein(float cosTheta, float g)
{
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

float sunVisibilityAt(Frame frame, float3 worldPosition)
{
    float4 ls = mul(frame.lightViewProj, float4(worldPosition, 1.0));
    float3 ndc = ls.xyz / ls.w;
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
        return 1.0;
    return shadowMap.SampleCmpLevelZero(uv, ndc.z);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;

    float3 viewPos = viewPositionAt(frame, depthTexture, input.uv);
    float distance = min(length(viewPos), pushData.maxDistance);
    // View space to world: the inverse of the view's rotation is its transpose.
    float3 direction = normalize(mul(normalize(viewPos), float3x3(frame.view)));
    float3 origin = frame.cameraPosition.xyz;

    float sigma = pushData.density;
    float stepLength = distance / float(pushData.stepCount);
    float3 sunScatter = frame.sunColor.rgb * pushData.sunIntensity * henyeyGreenstein(dot(direction, normalize(frame.sunDirection.xyz)), pushData.anisotropy);
    // Uniform ambient light scatters the same in every direction: 1 / (4 pi) over 4 pi.
    float3 ambientScatter = frame.ambientColor.rgb / (4.0 * PI);

    float stepTransmittance = exp(-sigma * stepLength);
    float offset = animatedNoise(frame, input.sv_position.xy);
    float3 scattered = float3(0.0);
    float transmittance = 1.0;
    for (uint i = 0; i < pushData.stepCount; i++)
    {
        float3 p = origin + direction * ((float(i) + offset) * stepLength);
        float3 inScatter = sigma * (sunScatter * sunVisibilityAt(frame, p) + ambientScatter);
        // Light scattered within this step, integrated over it, then attenuated.
        scattered += transmittance * inScatter * (1.0 - stepTransmittance) / max(sigma, 1e-6);
        transmittance *= stepTransmittance;
    }
    return float4(scattered, transmittance);
}
