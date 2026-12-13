// Applies the scattering to the scene: colour * transmittance + scattered light, through
// the blend unit (source ONE, destination SOURCE_ALPHA).
#include "screenspace.slang"

[[vk::binding(0, 0)]]
Sampler2D volumetricTexture; // lower resolution, bilinear

[shader("vertex")]
FullscreenOutput vertMain(uint vertexID: SV_VertexID)
{
    return fullscreenVertex(vertexID);
}

[shader("fragment")]
float4 fragMain(FullscreenOutput input)
    : SV_Target
{
    return volumetricTexture.SampleLevel(input.uv, 0.0);
}
