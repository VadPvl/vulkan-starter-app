#version 450 core

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_sun_shadow_position;
layout(location = 4) in vec4 in_spot_shadow_position;

layout(location = 0) out vec4 out_color;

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

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;
layout(set = 1, binding = 2) uniform sampler2D specular_texture;
layout(set = 1, binding = 3) uniform sampler2D emissive_texture;

layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow_texture;
layout(set = 0, binding = 4) uniform sampler2DShadow spot_shadow_texture;

layout(push_constant) uniform PushConstants {
    uint flags;
    float time;
    float effect_scale;
    float effect_mix;
} pc;

const uint FLAG_NONTRIVIAL_SAMPLING = 1u;

const uint SHADOW_SUN = 1u;
const uint SHADOW_SPOT = 2u;
const uint SHADOW_PCF = 4u;

struct PointLight {
    vec3 position;
    vec3 color;
};

struct SpotLight {
    vec3 position;
    float cos_inner;
    vec3 color;
    float cos_outer;
    vec3 direction;
    float padding;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

vec3 sample_nontrivial(sampler2D tex, vec2 uv, float t) {
    vec2 uv_flow = uv + vec2(0.05, 0.03) * t;

    float angle = 0.4 * t;
    float s = sin(angle);
    float c = cos(angle);
    vec2 uv_swirl = mat2(c, -s, s, c) * (uv - vec2(0.5)) * pc.effect_scale + vec2(0.5);

    return mix(texture(tex, uv_flow).rgb, texture(tex, uv_swirl).rgb, pc.effect_mix);
}

vec3 sample_material(sampler2D tex, vec2 uv, bool nontrivial) {
    return nontrivial ? sample_nontrivial(tex, uv, pc.time) : texture(tex, uv).rgb;
}

float shadow_lookup(sampler2DShadow shadow_map, vec4 shadow_position, bool pcf) {
    if (shadow_position.w <= 0.0) {
        return 1.0;
    }

    vec3 p = shadow_position.xyz / shadow_position.w;
    if (p.z > 1.0 || p.z < 0.0) {
        return 1.0;
    }

    vec2 uv = p.xy * 0.5 + 0.5;

    if (!pcf) {
        return texture(shadow_map, vec3(uv, p.z));
    }

    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float sum = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            sum += texture(shadow_map, vec3(uv + vec2(x, y) * texel, p.z));
        }
    }
    return sum / 9.0;
}

vec3 blinn_phong(vec3 n, vec3 v, vec3 l, vec3 E, vec3 albedo, vec3 specular) {
    float cos_theta = max(dot(n, l), 0.0);
    if (cos_theta == 0.0) {
        return vec3(0.0);
    }

    vec3 h = normalize(l + v);
    float cos_phi = max(dot(n, h), 0.0);
    float spec = pow(cos_phi, model_uniforms.alpha);

    return E * (cos_theta * albedo + spec * specular);
}

void main() {
    bool nontrivial = (pc.flags & FLAG_NONTRIVIAL_SAMPLING) != 0u;

    vec3 albedo = sample_material(albedo_texture, in_uv, nontrivial) * model_uniforms.albedo;
    vec3 specular = sample_material(specular_texture, in_uv, nontrivial) * model_uniforms.specular;
    vec3 emissive = sample_material(emissive_texture, in_uv, nontrivial) * model_uniforms.emissive;

    if (nontrivial) {
        albedo *= 0.65 + 0.35 * cos(pc.time * 1.3 + vec3(0.0, 2.094, 4.188));
        emissive *= 0.8 + 0.2 * sin(pc.time * 2.0);
    }

    bool pcf = (scene_uniforms.shadow_flags & SHADOW_PCF) != 0u;

    vec3 n = normalize(in_world_normal);
    vec3 v = normalize(scene_uniforms.camera_position - in_world_position);

    vec3 color = scene_uniforms.ambient_light * albedo;

    float sun_shadow = 1.0;
    if ((scene_uniforms.shadow_flags & SHADOW_SUN) != 0u) {
        sun_shadow = shadow_lookup(sun_shadow_texture, in_sun_shadow_position, pcf);
    }

    vec3 l_dir = -normalize(scene_uniforms.directional_light_direction);
    color += sun_shadow * blinn_phong(n, v, l_dir, scene_uniforms.directional_light_color,
                                      albedo, specular);

    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        vec3 to_light = point_lights[i].position - in_world_position;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 l = to_light * inversesqrt(dist2);
        color += blinn_phong(n, v, l, point_lights[i].color / dist2, albedo, specular);
    }

    float spot_shadow = 1.0;
    if ((scene_uniforms.shadow_flags & SHADOW_SPOT) != 0u && scene_uniforms.spot_shadow_index >= 0) {
        spot_shadow = shadow_lookup(spot_shadow_texture, in_spot_shadow_position, pcf);
    }

    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        vec3 to_light = spot_lights[i].position - in_world_position;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 l = to_light * inversesqrt(dist2);

        float cos_gamma = dot(-l, normalize(spot_lights[i].direction));

        float range = max(spot_lights[i].cos_inner - spot_lights[i].cos_outer, 1e-4);
        float edge = clamp((cos_gamma - spot_lights[i].cos_outer) / range, 0.0, 1.0);

        float visibility = (int(i) == scene_uniforms.spot_shadow_index) ? spot_shadow : 1.0;

        color += visibility * blinn_phong(n, v, l, spot_lights[i].color * edge / dist2, albedo, specular);
    }

    out_color = vec4(color + emissive, 1.0);
}
