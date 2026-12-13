// Opaque and alpha-masked surfaces. Direct light and the ambient response go to
// separate HDR targets; the composite lights the latter with AO-scaled ambient light
// and screen-space bounce light.
#include "shading.slang"

struct SceneOutput
{
    float4 direct : SV_Target0;
    float4 ambient : SV_Target1;
};

[shader("fragment")]
SceneOutput fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
{
    SurfaceLight light = shadeSurface(input, isFrontFace);
    SceneOutput output;
    output.direct = float4(light.direct, 1.0);
    output.ambient = float4(light.ambient, 1.0);
    return output;
}
