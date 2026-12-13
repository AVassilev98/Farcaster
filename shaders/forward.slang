// Alpha-blended surfaces, drawn straight onto the tonemapped image after compositing.
// They get no ambient occlusion: the depth buffer doesn't contain them.
#include "shading.slang"

[shader("fragment")]
float4 fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
    : SV_Target
{
    SurfaceLight light = shadeSurface(input, isFrontFace);
    return float4(tonemapACES(light.direct + light.ambient), light.opacity);
}
