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
