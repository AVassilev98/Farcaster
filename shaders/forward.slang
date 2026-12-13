// Alpha-blended surfaces, drawn straight onto the display-mapped image after compositing.
// They get no ambient occlusion or bounce light: the depth buffer doesn't contain them.
#include "shading.slang"

[shader("fragment")]
float4 fragMain(VertexOutput input, bool isFrontFace: SV_IsFrontFace)
    : SV_Target
{
    SurfaceLight light = shadeSurface(input, isFrontFace);
    Frame frame = *pushData.pFrame;
    float3 color = light.direct + light.ambient * frame.ambientColor.rgb;
    return float4(tonemapDisplay(color, frame.displayParams.x), light.opacity);
}
