#version 450 core

// Проход карты теней: единственный шейдер конвейера (слайды 6-9 лекции №8).
// Нужна только позиция вершины; фрагментного шейдера нет.
layout(location = 0) in vec3 in_position;

// set = 0: набор дескрипторов теневого прохода, в нём лежит ТОЛЬКО матрица света.
layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
    mat4 light_view_projection;
} shadow_uniforms;

// set = 1: тот же динамический uniform буфер моделей, что и в основном проходе.
// Блок объявлен короче, чем структура на стороне CPU: матрица модели лежит первой.
layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
} model_uniforms;

void main() {
    gl_Position = shadow_uniforms.light_view_projection * model_uniforms.model * vec4(in_position, 1.0);
}
