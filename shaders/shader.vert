#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_sun_shadow_position;
layout(location = 4) out vec4 out_spot_shadow_position;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 sun_shadow_matrix;
    mat4 spot_shadow_matrix;
    vec3 camera_position;
    vec3 directional_light_direction;
    vec3 directional_light_color;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    int spot_shadow_index;
    uint shadow_flags;
} scene_uniforms;

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float alpha;
    float emissive;
    float uv_density;
    uint uv_mode;
} model_uniforms;

const uint UV_RAW = 0u;      
const uint UV_BOX = 1u;      
const uint UV_SCALED = 2u;   

void main() {
    vec4 world_position = model_uniforms.model * vec4(in_position, 1.0);
    out_world_position = world_position.xyz;
    out_world_normal = mat3(transpose(inverse(model_uniforms.model))) * in_normal;

    vec2 uv = in_uv;
    if (model_uniforms.uv_mode == UV_BOX) {
        vec3 s = vec3(length(model_uniforms.model[0].xyz),
                      length(model_uniforms.model[1].xyz),
                      length(model_uniforms.model[2].xyz));
        vec3 n = abs(in_normal);
        vec2 face_size = n.x > 0.5 ? s.zy : (n.y > 0.5 ? s.xz : s.xy);
        uv = in_uv * face_size * model_uniforms.uv_density;
    } else if (model_uniforms.uv_mode == UV_SCALED) {
        uv = in_uv * model_uniforms.uv_density;
    }
    out_uv = uv;

    out_sun_shadow_position = scene_uniforms.sun_shadow_matrix * world_position;
    out_spot_shadow_position = scene_uniforms.spot_shadow_matrix * world_position;

    gl_Position = scene_uniforms.view_projection * world_position;
}
