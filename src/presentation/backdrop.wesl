import bevy_sprite_render::mesh2d::vertex_output::VertexOutput;
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var backdrop: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var backdrop_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var<uniform> settings: vec4<f32>;
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    var color=vec4<f32>(0.0);
    if settings.z > 0.0 {
        var total=0.0;
        for(var x:i32=-3; x<=3; x=x+1) {
            for(var y:i32=-3; y<=3; y=y+1) {
                let p=vec2<f32>(f32(x),f32(y));
                let weight=exp(-dot(p,p)/4.0);
                color+=textureSample(backdrop,backdrop_sampler,in.uv+p*settings.xy*settings.z)*weight;
                total+=weight;
            }
        }
        color/=total;
    } else {
        color=textureSample(backdrop,backdrop_sampler,in.uv);
    }
    let point=(in.uv-vec2<f32>(0.5))*2.0;
    let vignette=1.0-settings.w*(0.34*point.x*point.x*point.y*point.y+0.065*dot(point,point));
    return vec4<f32>(color.rgb*vignette,color.a);
}
