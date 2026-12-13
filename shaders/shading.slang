#pragma once
#include "common.slang"

struct PointLight
{
    float3 position;
    float radius;   // light falls to zero here
    float3 color;   // radiant intensity, includes brightness
    float _pad;
    // Cube shadow map in the lantern shadow atlas: x: atlas row (negative: none),
    // y: 1 / atlas rows, z: 1 / face resolution
    float4 shadow;
    float4x4 faceViewProj[6]; // +X, -X, +Y, -Y, +Z, -Z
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
[[vk::binding(4, 0)]]
Sampler2D reflectionMap; // the sky prefiltered for GGX: level i is roughness i / (levels - 1)
[[vk::binding(5, 0)]]
Sampler2DShadow lanternShadowAtlas; // a row of six cube faces per lantern

struct VertexOutput
{
    float4 sv_position : SV_Position;
    float3 worldPosition : POSITION;
    float3 normal : NORMAL;
    float4 tangent : TANGENT;
    float2 texCoord : TEXCOORD;
};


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

// Sky reflection along R for the given roughness, from the prefiltered reflection map
// (equirectangular, without the sky's yaw, which the bake applied).
float3 sampleReflection(float3 R, float roughness)
{
    uint width, height, levels;
    reflectionMap.GetDimensions(0, width, height, levels);
    float u = atan2(-R.z, -R.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(R.y, -1.0, 1.0)) / PI;
    return reflectionMap.SampleLevel(float2(u, v), roughness * float(levels - 1)).rgb;
}

// Split-sum environment BRDF, analytic fit (Karis, "Physically Based Shading on
// Mobile"): the share of the prefiltered reflection a surface returns, by f0,
// roughness and view angle. Fresnel brightens it at grazing angles.
float3 environmentBRDF(float3 f0, float roughness, float NdotV)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

// Fraction of a lantern's light reaching a point, from the cube face the point lies in.
float lanternVisibility(uint index, float3 worldPosition, float3 geometricNormal, float3 L, float distance)
{
    float4 shadow = pushData.pLights[index].shadow;
    if (shadow.x < 0.0)
        return 1.0;
    // Off the surface by about 1.5 texels, which grow with distance (a face spans 90 degrees).
    float NdotL = saturate(dot(geometricNormal, L));
    float texelSize = 2.0 * distance * shadow.z;
    float3 p = worldPosition + geometricNormal * texelSize * (1.5 + 2.0 * (1.0 - NdotL));
    float3 d = p - pushData.pLights[index].position;
    float3 a = abs(d);
    uint face = a.x >= a.y && a.x >= a.z ? (d.x > 0.0 ? 0 : 1) : (a.y >= a.z ? (d.y > 0.0 ? 2 : 3) : (d.z > 0.0 ? 4 : 5));
    float4 ls = mul(pushData.pLights[index].faceViewProj[face], float4(p, 1.0));
    float3 ndc = ls.xyz / ls.w;
    // Keep the bilinear compare inside this face's tile.
    float2 uv = clamp(ndc.xy * 0.5 + 0.5, shadow.z, 1.0 - shadow.z);
    float2 atlasUv = (float2(float(face), shadow.x) + uv) * float2(1.0 / 6.0, shadow.y);
    return lanternShadowAtlas.SampleCmpLevelZero(atlasUv, ndc.z);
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

struct SurfaceLight
{
    float3 direct;  // sun, point lights and emission
    float3 ambient; // response to ambient and bounce light (roughly albedo); lit in composite
    float3 reflection; // sky reflection (the forward pass uses it; opaque surfaces get theirs from SSR)
    float3 specularWeight; // share of incoming reflected light returned, including horizon fade
    float roughness;
    float sunFraction; // share of `direct` that is sunlight, for contact shadows
    float3 normal;     // world space, with the normal map applied
    float opacity;
};

// Lights a surface fragment. Discards fragments an alpha mask cuts away.
SurfaceLight shadeSurface(VertexOutput input, bool isFrontFace)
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
    SurfaceLight result;
    result.opacity = opacity;
    float3 sun = shadeLight(N, V, L, baseColor.rgb, metallic, alpha, f0) * frame.sunColor.rgb * shadow;
    float3 color = sun;

    // Point lights: inverse-square falloff, windowed to reach zero at the light's radius
    for (uint i = 0; i < pushData.lightCount; i++)
    {
        float3 toLight = pushData.pLights[i].position - input.worldPosition;
        float radius = pushData.pLights[i].radius;
        float distSq = dot(toLight, toLight);
        float window = saturate(1.0 - pow(distSq / (radius * radius), 2.0));
        if (window <= 0.0)
            continue;
        float3 Lp = toLight * rsqrt(distSq);
        if (dot(N, Lp) <= 0.0)
            continue;
        float visibility = lanternVisibility(i, input.worldPosition, geometricNormal, Lp, sqrt(distSq));
        float3 radiance = pushData.pLights[i].color * (window * window / max(distSq, 0.01) * visibility);
        color += shadeLight(N, V, Lp, baseColor.rgb, metallic, alpha, f0) * radiance;
    }

    // Ambient: diffuse response to the constant ambient light, and the sky's reflection,
    // scaled like the ambient light so interiors aren't lit by the full open sky.
    // Reflections pointing below the surface's own plane fade out (horizon occlusion).
    float NdotV = max(dot(N, V), 1e-4);
    float3 R = reflect(-V, N);
    float horizon = saturate(1.0 + 1.1 * dot(R, geometricNormal));
    float3 specularWeight = environmentBRDF(f0, roughness, NdotV);
    result.ambient = baseColor.rgb * (1.0 - metallic) * (1.0 - specularWeight);
    result.specularWeight = specularWeight * (horizon * horizon);
    result.roughness = roughness;
    result.reflection = sampleReflection(R, roughness) * result.specularWeight * frame.ambientColor.w;
    result.normal = N;
    result.direct = color + pushData.emissive.rgb;
    float directLuminance = dot(result.direct, float3(0.2126, 0.7152, 0.0722));
    result.sunFraction = directLuminance > 0.0 ? saturate(dot(sun, float3(0.2126, 0.7152, 0.0722)) / directLuminance) : 0.0;
    return result;
}
