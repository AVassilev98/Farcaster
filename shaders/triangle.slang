// Opaque and alpha-masked surfaces. Direct light (alpha: its sunlit share), the ambient
// response and the reflectance (alpha: roughness) go to separate HDR targets; the composite lights the latter with AO-scaled ambient light
// and screen-space bounce light.
#include "shading.slang"

struct SceneOutput
{
    float4 direct : SV_Target0;
    float4 ambient : SV_Target1;
    float4 reflection : SV_Target2;
    float2 normal : SV_Target3; // octahedral world-space normal
};

[shader("fragment")]
SceneOutput fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
{
    SurfaceLight light = shadeSurface(input, isFrontFace);
    SceneOutput output;
    output.direct = float4(light.direct, light.sunFraction);
    output.ambient = float4(light.ambient, 1.0);
    output.reflection = float4(light.specularWeight, light.roughness);
    output.normal = octEncode(light.normal);
    return output;
}
