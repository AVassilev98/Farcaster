#include "common.slang"

struct PointLight
{
    float3 position;
    float radius;   // light falls to zero here
    float3 color;   // radiant intensity, includes brightness
    float _pad;
};

struct Frame
{
    float4x4 model;
    float4x4 view;
    float4x4 projection;
    float4 cameraPosition;
    float4 sunDirection; // xyz: direction towards the sun
    float4 sunColor;     // rgb: radiance, w: ambient intensity
    float4x4 lightViewProj;
    float4 shadowParams; // x: shadow map texel size in world units, y: 1 / shadow map resolution
};

struct PushData
{
    Vertex *pVertexBuffer;
    Frame *pFrame;
    float4 baseColorFactor;
    float metallicFactor;
    float roughnessFactor;
    float alphaCutoff;
    uint alphaMode;
    float4 emissive; // rgb: emitted radiance
    // Here rather than in Frame: MoltenVK can't translate a by-value copy of a struct
    // holding a buffer pointer.
    PointLight *pLights;
    uint lightCount;
    uint _pad2;
};

static const uint ALPHA_MODE_OPAQUE = 0;
static const uint ALPHA_MODE_MASK = 1;
static const uint ALPHA_MODE_BLEND = 2;

[[vk::push_constant]]
PushData pushData;

[[vk::binding(0, 0)]]
Sampler2D baseColorTexture;
[[vk::binding(1, 0)]]
Sampler2D normalTexture;
[[vk::binding(2, 0)]]
Sampler2D metallicRoughnessTexture;
[[vk::binding(3, 0)]]
Sampler2DShadow shadowMap;

struct VertexOutput
{
    float4 sv_position : SV_Position;
    float3 worldPosition : POSITION;
    float3 normal : NORMAL;
    float4 tangent : TANGENT;
    float2 texCoord : TEXCOORD;
};

static const float PI = 3.14159265359;

[shader("vertex")]
VertexOutput vertMain(uint vertexID: SV_VertexID)
{
    Vertex vin = pushData.pVertexBuffer[vertexID];
    Frame frame = *pushData.pFrame;

    float4 world = mul(frame.model, float4(vin.position, 1.0));
    float3x3 model3 = float3x3(frame.model);

    VertexOutput output;
    output.sv_position = mul(frame.projection, mul(frame.view, world));
    output.worldPosition = world.xyz;
    output.normal = mul(model3, vin.normal);
    output.tangent = float4(mul(model3, vin.tangent.xyz), vin.tangent.w);
    output.texCoord = vin.texCoord;
    return output;
}

// GGX / Trowbridge-Reitz normal distribution
float distributionGGX(float NdotH, float alpha)
{
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Smith-GGX height-correlated visibility term: G / (4 NdotL NdotV)
float visibilitySmithGGX(float NdotL, float NdotV, float alpha)
{
    float a2 = alpha * alpha;
    float ggxV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float ggxL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-5);
}

float3 fresnelSchlick(float VdotH, float3 f0)
{
    return f0 + (1.0 - f0) * pow(1.0 - VdotH, 5.0);
}

// Cook-Torrance GGX specular + Lambert diffuse, times NdotL, for one light direction
float3 shadeLight(float3 N, float3 V, float3 L, float3 baseColor, float metallic, float alpha, float3 f0)
{
    float3 H = normalize(V + L);
    float NdotL = saturate(dot(N, L));
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = saturate(dot(N, H));
    float VdotH = saturate(dot(V, H));

    float3 F = fresnelSchlick(VdotH, f0);
    float3 specular = F * distributionGGX(NdotH, alpha) * visibilitySmithGGX(NdotL, NdotV, alpha);
    float3 diffuse = (1.0 - F) * (1.0 - metallic) * baseColor / PI;
    return (diffuse + specular) * NdotL;
}

// Fraction of sunlight reaching a point: 3x3 PCF over hardware-filtered depth compares
float sunVisibility(Frame frame, float3 worldPosition, float3 geometricNormal, float NdotL)
{
    // Push the lookup off the surface, further at grazing angles, to avoid shadow acne
    float offset = frame.shadowParams.x * (1.5 + 2.0 * (1.0 - NdotL));
    float4 ls = mul(frame.lightViewProj, float4(worldPosition + geometricNormal * offset, 1.0));
    float3 ndc = ls.xyz / ls.w;
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
        return 1.0;

    float texel = frame.shadowParams.y;
    float sum = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            sum += shadowMap.SampleCmpLevelZero(uv + float2(x, y) * texel, ndc.z);
    return sum / 9.0;
}

// Narkowicz's ACES fit; input is linear HDR, output linear [0, 1].
// The fit expects its input pre-scaled by 0.6.
float3 tonemapACES(float3 x)
{
    x *= 0.6;
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[shader("fragment")]
float4 fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
    : SV_Target
{
    Frame frame = *pushData.pFrame;

    float4 baseColor = baseColorTexture.Sample(input.texCoord) * pushData.baseColorFactor;
    float opacity = baseColor.a;
    if (pushData.alphaMode == ALPHA_MODE_MASK)
    {
        if (opacity < pushData.alphaCutoff)
            discard;
        opacity = 1.0;
    }
    else if (pushData.alphaMode == ALPHA_MODE_OPAQUE)
    {
        opacity = 1.0;
    }
    // glTF packs roughness in G and metalness in B
    float4 mr = metallicRoughnessTexture.Sample(input.texCoord);
    float roughness = clamp(mr.g * pushData.roughnessFactor, 0.045, 1.0);
    float metallic = saturate(mr.b * pushData.metallicFactor);

    // The projection flips Y, so outward faces rasterize as Vulkan back faces and the
    // opaque pipeline culls Vulkan front faces. A front face here is therefore the
    // inside of a double-sided surface: turn its normal around.
    float3 geometricNormal = normalize(input.normal);
    if (isFrontFace)
        geometricNormal = -geometricNormal;

    // Tangent space -> world space normal
    float3 N = geometricNormal;
    float3 T = input.tangent.xyz - N * dot(N, input.tangent.xyz);
    T = dot(T, T) > 1e-8 ? normalize(T) : float3(0.0);
    float3 B = cross(N, T) * input.tangent.w;
    float3 tn = normalTexture.Sample(input.texCoord).xyz * 2.0 - 1.0;
    float3 mapped = T * tn.x + B * tn.y + N * tn.z;
    if (dot(mapped, mapped) > 1e-8)
        N = normalize(mapped);

    float3 V = normalize(frame.cameraPosition.xyz - input.worldPosition);

    float alpha = roughness * roughness;
    float3 f0 = lerp(float3(0.04), baseColor.rgb, metallic);

    // Sun
    float3 L = normalize(frame.sunDirection.xyz);
    float NdotL = saturate(dot(N, L));
    float shadow = NdotL > 0.0 ? sunVisibility(frame, input.worldPosition, geometricNormal, NdotL) : 0.0;
    float3 color = shadeLight(N, V, L, baseColor.rgb, metallic, alpha, f0) * frame.sunColor.rgb * shadow;

    // Point lights: inverse-square falloff, windowed to reach zero at the light's radius
    for (uint i = 0; i < pushData.lightCount; i++)
    {
        PointLight light = pushData.pLights[i];
        float3 toLight = light.position - input.worldPosition;
        float distSq = dot(toLight, toLight);
        float window = saturate(1.0 - pow(distSq / (light.radius * light.radius), 2.0));
        if (window <= 0.0)
            continue;
        float3 Lp = toLight * rsqrt(distSq);
        float3 radiance = light.color * (window * window / max(distSq, 0.01));
        color += shadeLight(N, V, Lp, baseColor.rgb, metallic, alpha, f0) * radiance;
    }

    // Constant ambient until there is image-based lighting
    float3 ambientDiffuse = baseColor.rgb * (1.0 - metallic);
    float3 ambientSpecular = f0 * (1.0 - roughness * 0.5);
    color += (ambientDiffuse + ambientSpecular) * frame.sunColor.w;
    color += pushData.emissive.rgb;

    return float4(tonemapACES(color), opacity);
}
