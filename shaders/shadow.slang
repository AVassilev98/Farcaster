#include "common.slang"

struct ShadowPushData
{
    float4x4 lightViewProj;
    Vertex *pVertexBuffer;
    uint2 _pad;
};

[[vk::push_constant]]
ShadowPushData pushData;

[shader("vertex")]
float4 vertMain(uint vertexID: SV_VertexID) : SV_Position
{
    Vertex vin = pushData.pVertexBuffer[vertexID];
    return mul(pushData.lightViewProj, float4(vin.position, 1.0));
}
