// Combines the scene targets: direct + ambient * blurred AO, then tonemaps to the screen.
#include "common.slang"

struct CompositePushData
{
    Frame *pFrame;
    float aoStrength; // 0: no AO, 1: full
    uint _pad;
};

[[vk::push_constant]]
CompositePushData pushData;

// All nearest filtering
[[vk::binding(0, 0)]]
Sampler2D directTexture;
[[vk::binding(1, 0)]]
Sampler2D ambientTexture;
[[vk::binding(2, 0)]]
Sampler2D aoTexture;
[[vk::binding(3, 0)]]
Sampler2D depthTexture;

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

float viewDepth(Frame frame, float2 uv)
{
    float d = depthTexture.SampleLevel(uv, 0.0).r;
    float4 p = mul(frame.invProjection, float4(uv * 2.0 - 1.0, d, 1.0));
    return p.z / p.w;
}

[shader("fragment")]
float4 fragMain(VertexOutput input)
    : SV_Target
{
    Frame frame = *pushData.pFrame;
    float3 direct = directTexture.SampleLevel(input.uv, 0.0).rgb;
    float3 ambient = ambientTexture.SampleLevel(input.uv, 0.0).rgb;

    // 5x5 blur of the noisy AO, weighted down across depth discontinuities
    uint width, height;
    aoTexture.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    float centerZ = viewDepth(frame, input.uv);
    float sum = 0.0;
    float weightSum = 0.0;
    for (int y = -2; y <= 2; y++)
    {
        for (int x = -2; x <= 2; x++)
        {
            float2 uv = input.uv + float2(x, y) * texel;
            float z = viewDepth(frame, uv);
            float w = 1.0 / (1.0 + 40.0 * abs(z - centerZ) / max(abs(centerZ), 0.1));
            sum += aoTexture.SampleLevel(uv, 0.0).r * w;
            weightSum += w;
        }
    }
    float ao = lerp(1.0, sum / weightSum, pushData.aoStrength);

    return float4(tonemapACES(direct + ambient * ao), 1.0);
}
