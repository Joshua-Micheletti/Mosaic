struct VertexOutput {
    float4 pos : SV_Position;
    float3 color;
    float2 uv;
};

// binding 2: texture + sampler (bindings 0/1 are the model/camera UBOs)
[[vk::binding(2, 0)]]
Sampler2D texture;


[shader("fragment")]
float4 main(VertexOutput inVert) : SV_Target
{
    float3 color = inVert.color;  
    //return float4(color, 1.0);
    //return float4(inVert.uv, 0.0, 1.0);

    return texture.Sample(inVert.uv);
}