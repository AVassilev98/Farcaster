#include "common.slang"

struct SkyPushData
{
    float4x4 invViewProj;
    float4 cameraPosition;
    float intensity;
    float yaw; // radians, rotates the sky about the vertical axis
    float2 _pad;
};

[[vk::push_constant]]
SkyPushData pushData;

[[vk::binding(0, 0)]]
Sampler2D skyTexture; // equirectangular

struct VertexOutput
{
    float4 sv_position : SV_Position;
    float2 ndc : TEXCOORD;
};

// One triangle covering the screen, at the far plane
[shader("vertex")]
VertexOutput vertMain(uint vertexID: SV_VertexID)
{
    float2 ndc = float2((vertexID << 1) & 2, vertexID & 2) * 2.0 - 1.0;
    VertexOutput output;
    output.sv_position = float4(ndc, 1.0, 1.0);
    output.ndc = ndc;
    return output;
}

[shader("fragment")]
float4 fragMain(VertexOutput input)
    : SV_Target
{
    float4 world = mul(pushData.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 dir = normalize(world.xyz / world.w - pushData.cameraPosition.xyz);

    // Blender's equirectangular mapping, with glTF's Y-up axes
    float u = atan2(-dir.z, -dir.x) / (2.0 * PI) + 0.5 + pushData.yaw / (2.0 * PI);
    float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    // Explicit LOD: the wrap-around seam in u would otherwise pick a tiny mip
    float3 radiance = skyTexture.SampleLevel(float2(u, v), 0.0).rgb * pushData.intensity;
    return float4(tonemapACES(radiance), 1.0);
}
