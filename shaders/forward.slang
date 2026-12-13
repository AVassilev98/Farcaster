// Alpha-blended surfaces, drawn straight onto the composited HDR image after compositing.
// They get no ambient occlusion or bounce light: the depth buffer doesn't contain them.
#include "shading.slang"

[shader("fragment")]
float4 fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
    : SV_Target
{
    SurfaceLight light = shadeSurface(input, isFrontFace);
    Frame frame = *pushData.pFrame;
    float3 color = light.direct + light.ambient * skyAmbient(frame, light.normal) + light.reflection;
    return float4(color, light.opacity);
}
