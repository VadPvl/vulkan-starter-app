#include "application.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <math.h>

#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4100 4189 4244 4456 4457 4701 4702 4706)
#endif
#include "lodepng.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ico_math.hpp"

namespace application {

namespace {

#ifdef _WIN32
void showInitializationError(const char* message) {
        MessageBoxA(nullptr, message, "Lab 4: initialization failed",
                    MB_OK | MB_ICONERROR);
}
#endif

auto& context = graphics::internal::context;

struct Vertex {
        float position[3];
        float normal[3];
        float uv[2];
};

struct MarkerVertex {
        float position[3];
        float color[3];
};

static_assert(sizeof(Vertex) == 32 && sizeof(MarkerVertex) == 24);
static_assert(offsetof(Vertex, normal) == 12 && offsetof(Vertex, uv) == 24);
static_assert(offsetof(MarkerVertex, color) == 12);

struct SceneUniforms {
        float view_projection[4][4];
        float sun_shadow_matrix[4][4];    
        float spot_shadow_matrix[4][4];   
        alignas(16) float camera_position[3];
        alignas(16) float directional_light_direction[3];
        alignas(16) float directional_light_color[3];
        alignas(16) float ambient_light[3];
        uint32_t point_light_count;
        uint32_t spot_light_count;
        int32_t spot_shadow_index;        
        uint32_t shadow_flags;            
};
static_assert(sizeof(SceneUniforms) == 272);
static_assert(offsetof(SceneUniforms, camera_position) == 192);
static_assert(offsetof(SceneUniforms, point_light_count) == 252);
static_assert(offsetof(SceneUniforms, spot_shadow_index) == 260);

struct ModelUniform {
        float model[4][4];
        alignas(16) float albedo[3];
        alignas(16) float specular[3];
        float alpha;
        float emissive;
        float uv_density;   
        uint32_t uv_mode;   
        uint32_t _padding;
};
static_assert(sizeof(ModelUniform) == 112);
static_assert(offsetof(ModelUniform, alpha) == 92);
static_assert(offsetof(ModelUniform, emissive) == 96);
static_assert(offsetof(ModelUniform, uv_density) == 100);
static_assert(offsetof(ModelUniform, uv_mode) == 104);

struct PointLightGpu {
        alignas(16) float position[3];
        alignas(16) float color[3];
};
static_assert(sizeof(PointLightGpu) == 32);

struct SpotLightGpu {
        alignas(16) float position[3];
        float cos_inner;
        alignas(16) float color[3];
        float cos_outer;
        alignas(16) float direction[3];
        float padding;
};
static_assert(sizeof(SpotLightGpu) == 48);

struct PushConstants {
        uint32_t flags;
        float time;
        float effect_scale;
        float effect_mix;
};
static_assert(sizeof(PushConstants) == 16);

const float positions[][3] = {
        { -0.525731f, +0.850651f, +0.000000f },
        { +0.525731f, +0.850651f, +0.000000f },
        { -0.525731f, -0.850651f, +0.000000f },
        { +0.525731f, -0.850651f, +0.000000f },
        { +0.000000f, -0.525731f, +0.850651f },
        { +0.000000f, +0.525731f, +0.850651f },
        { +0.000000f, -0.525731f, -0.850651f },
        { +0.000000f, +0.525731f, -0.850651f },
        { +0.850651f, +0.000000f, -0.525731f },
        { +0.850651f, +0.000000f, +0.525731f },
        { -0.850651f, +0.000000f, -0.525731f },
        { -0.850651f, +0.000000f, +0.525731f },
};

const uint32_t face_indices[] = {
        0, 11, 5,   0, 5, 1,    0, 1, 7,    0, 7, 10,   0, 10, 11,
        1, 5, 9,    5, 11, 4,   11, 10, 2,  10, 7, 6,   7, 1, 8,
        3, 9, 4,    3, 4, 2,    3, 2, 6,    3, 6, 8,    3, 8, 9,
        4, 9, 5,    2, 4, 11,   6, 2, 10,   8, 6, 7,    9, 8, 1,
};
constexpr uint32_t index_count = sizeof(face_indices) / sizeof(face_indices[0]);

struct MeshRange {
        uint32_t first_index;
        uint32_t index_count;
};

constexpr int geometry_icosahedron = 0;
constexpr int geometry_floor = 1;
constexpr int geometry_box = 2;      
constexpr int geometry_sphere = 3;   
constexpr int geometry_pyramid = 4;  
constexpr int geometry_count = 5;

constexpr uint32_t icosahedron_vertex_count = index_count;
constexpr uint32_t floor_vertex_count = 4;
constexpr uint32_t floor_index_count = 6;
constexpr float floor_uv_repeat = 4.0f;
constexpr uint32_t box_vertex_count = 24;
constexpr uint32_t box_index_count = 36;
constexpr uint32_t sphere_segments = 32;
constexpr uint32_t sphere_rings = 16;
constexpr uint32_t sphere_vertex_count = (sphere_segments + 1) * (sphere_rings + 1);
constexpr uint32_t sphere_index_count = sphere_segments * sphere_rings * 6;
constexpr uint32_t pyramid_vertex_count = 16;
constexpr uint32_t pyramid_index_count = 18;

constexpr uint32_t mesh_vertex_count = icosahedron_vertex_count + floor_vertex_count +
                                       box_vertex_count + sphere_vertex_count + pyramid_vertex_count;
constexpr uint32_t mesh_index_count = index_count + floor_index_count +
                                      box_index_count + sphere_index_count + pyramid_index_count;

Vertex mesh_vertices[mesh_vertex_count];
uint32_t mesh_indices[mesh_index_count];
MeshRange mesh_ranges[geometry_count];

constexpr float pi = 3.14159265f;
constexpr float to_radians = pi / 180.0f;
constexpr float near_plane = 0.1f;
constexpr float far_plane = 100.0f;

float camera_position[3] = { 0.0f, 1.5f, -9.0f };
float camera_yaw_degrees = 0.0f;
float camera_pitch_degrees = 12.0f;
float fov_degrees = 60.0f;
float camera_speed = 3.0f;

bool animation_playing = true;
float animation_speed = 1.0f;
float orbit_radius = 1.0f;
float wave_amplitude = 0.5f;
int wave_count = 3;
float spin_speed = 1.0f;
float animation_time = 0.0f;
double previous_time = 0.0;

enum ObjectKind {
        OBJECT_ICOSAHEDRON,
        OBJECT_FLOOR,
        OBJECT_PILLAR,
        OBJECT_PROP,
};

constexpr uint32_t uv_mode_raw = 0;     
constexpr uint32_t uv_mode_box = 1;     
constexpr uint32_t uv_mode_scaled = 2;  

struct SceneObject {
        int kind;
        int geometry;
        int material;
        float position[3];
        float rotation_degrees[3];
        float scale[3];
        bool grounded;

        float albedo_tint[3];
        float specular_tint[3];
        float shininess;
        float emissive_strength;

        uint32_t uv_mode;
        float uv_density;

        bool nontrivial_sampling;
        float effect_scale;
        float effect_mix;
};

constexpr int object_ico = 0;
constexpr int object_floor = 1;
constexpr int max_objects = 64;

SceneObject makeObject(int kind, int geometry, int material) {
        SceneObject object = {};
        object.kind = kind;
        object.geometry = geometry;
        object.material = material;
        for (int k = 0; k < 3; k++) {
                object.scale[k] = 1.0f;
                object.albedo_tint[k] = 1.0f;
                object.specular_tint[k] = 1.0f;
        }
        object.shininess = 32.0f;
        object.uv_density = 1.0f;
        object.effect_scale = 1.0f;
        return object;
}

SceneObject makePillar(float x, float z, float width, float depth, float height,
                       float yaw_degrees, float r, float g, float b) {
        SceneObject object = makeObject(OBJECT_PILLAR, geometry_box, 0);
        object.position[0] = x;
        object.position[2] = z;
        object.rotation_degrees[1] = yaw_degrees;
        object.scale[0] = width;
        object.scale[1] = height;
        object.scale[2] = depth;
        object.grounded = true;
        object.albedo_tint[0] = r;
        object.albedo_tint[1] = g;
        object.albedo_tint[2] = b;
        object.shininess = 24.0f;
        object.uv_mode = uv_mode_box;
        object.uv_density = 1.0f;
        return object;
}

SceneObject makeProp(int shape, int material, float x, float z, float size) {
        SceneObject object = makeObject(OBJECT_PROP, geometry_box + shape, material);
        object.position[0] = x;
        object.position[2] = z;
        object.scale[0] = object.scale[1] = object.scale[2] = size;
        object.grounded = true;
        object.shininess = 48.0f;
        object.uv_mode = shape == 0 ? uv_mode_box : uv_mode_scaled;
        object.uv_density = shape == 0 ? 1.0f : 2.0f;
        return object;
}

SceneObject makeIcosahedron() {
        SceneObject object = makeObject(OBJECT_ICOSAHEDRON, geometry_icosahedron, 1);
        object.emissive_strength = 1.0f;
        object.nontrivial_sampling = true;
        object.effect_scale = 2.0f;
        object.effect_mix = 0.45f;
        return object;
}

SceneObject makeFloor() {
        SceneObject object = makeObject(OBJECT_FLOOR, geometry_floor, 0);
        object.position[1] = -2.0f;
        object.scale[0] = 14.0f;
        object.scale[2] = 14.0f;
        object.shininess = 16.0f;
        return object;
}

SceneObject objects[max_objects] = {};
int object_count = 0;

void createDefaultScene() {
        object_count = 0;
        objects[object_count++] = makeIcosahedron();
        objects[object_count++] = makeFloor();

        objects[object_count++] = makePillar(-4.0f, 3.0f, 0.9f, 0.9f, 4.0f, 0.0f, 1.0f, 0.80f, 0.60f);
        objects[object_count++] = makePillar(3.5f, 4.0f, 1.4f, 1.0f, 2.5f, 20.0f, 0.70f, 0.80f, 1.0f);
        objects[object_count++] = makePillar(0.0f, 7.0f, 0.7f, 0.7f, 5.5f, 0.0f, 0.80f, 1.0f, 0.80f);
        objects[object_count++] = makePillar(6.0f, 1.0f, 0.6f, 2.5f, 3.0f, 0.0f, 1.0f, 1.0f, 1.0f);

        
        objects[object_count++] = makeProp(0, 2, 2.0f, -1.5f, 1.0f);
}

float ambient_color[3] = { 0.1f, 0.1f, 0.1f };

float directional_direction[3] = { 0.7f, -0.6f, 0.4f };
float directional_color[3] = { 1.0f, 1.0f, 1.0f };
float directional_intensity = 0.7f;

struct PointLightUi {
        float position[3];
        float color[3];
        float intensity;
};

struct SpotLightUi {
        float position[3];
        float color[3];
        float intensity;
        float direction[3];
        float inner_degrees;
        float outer_degrees;
};

constexpr int max_point_lights = 16;
constexpr int max_spot_lights = 16;

PointLightUi point_lights[max_point_lights] = {
        { { 2.0f, 1.0f, -2.0f }, { 1.0f, 0.6f, 0.3f }, 10.0f },
};
int point_light_count = 1;

SpotLightUi spot_lights[max_spot_lights] = {
        { { -2.0f, 2.0f, -3.0f }, { 0.3f, 0.6f, 1.0f }, 30.0f, { 0.5f, -0.5f, 0.75f }, 15.0f, 25.0f },
};
int spot_light_count = 1;

const PointLightUi new_point_light = { { 0.0f, 2.0f, -2.0f }, { 1.0f, 1.0f, 1.0f }, 10.0f };
const SpotLightUi new_spot_light = { { 0.0f, 2.5f, -2.5f }, { 1.0f, 1.0f, 1.0f }, 30.0f,
                                     { 0.0f, -0.7f, 0.7f }, 15.0f, 25.0f };

bool show_light_markers = true;
constexpr float marker_half_size = 0.07f;
constexpr float cone_length = 1.5f;
constexpr int cone_ring_segments = 24;
constexpr int cone_spoke_step = 3;

constexpr uint32_t cube_vertex_count = 36;
constexpr uint32_t cone_line_vertex_count = 2 * cone_ring_segments +
                                            2 * (cone_ring_segments / cone_spoke_step) + 2;
constexpr uint32_t max_marker_cube_vertices = (max_point_lights + max_spot_lights) * cube_vertex_count;
constexpr uint32_t sun_volume_line_vertex_count = 24;
constexpr uint32_t max_marker_line_vertices = max_spot_lights * cone_line_vertex_count +
                                              sun_volume_line_vertex_count;

uint32_t marker_cube_vertices_used = 0;
uint32_t marker_line_vertices_used = 0;

struct Texture {
        std::string name;
        uint32_t width;
        uint32_t height;
        VkImage image;
        VkImageView view;
        VmaAllocation allocation;
};

struct Material {
        const char* name;
        int albedo_texture;
        int specular_texture;
        int emissive_texture;
};

constexpr int max_materials = 8;
constexpr int max_models = max_objects;
constexpr int texture_black = 0;

VkSampler vk_texture_sampler;
std::vector<Texture> textures;
std::vector<Material> materials;
std::vector<const char*> material_names;
std::vector<VkDescriptorSet> vk_material_sets;
uint32_t model_uniform_stride = 0;

int texture_index_checker = texture_black;
int texture_index_stone = texture_black;
int texture_index_stone_specular = texture_black;
int texture_index_stone_emissive = texture_black;

VkCommandPool vk_upload_command_pool;

constexpr uint32_t sun_shadow_map_size = 4096;
constexpr uint32_t spot_shadow_map_size = 2048;
constexpr float spot_shadow_near = 0.2f;
constexpr float spot_shadow_far = 40.0f;

constexpr uint32_t shadow_flag_sun = 1u << 0;
constexpr uint32_t shadow_flag_spot = 1u << 1;
constexpr uint32_t shadow_flag_pcf = 1u << 2;

bool sun_shadow_enabled = true;
float sun_shadow_center[3] = { 0.0f, -1.0f, 2.0f };
float sun_shadow_half_size = 10.0f;
float sun_shadow_distance = 25.0f;
float sun_bias_constant = 1.25f;
float sun_bias_slope = 2.0f;

int spot_shadow_light = 0;
float spot_bias_constant = 1.25f;
float spot_bias_slope = 2.0f;

bool shadow_cull_front = true; 
bool shadow_pcf = true;        
bool show_sun_volume = false;  

struct ShadowMap {
        uint32_t size;
        VkImage image;
        VmaAllocation allocation;
        VkImageView view;

        VkBuffer matrix_buffer;
        VmaAllocation matrix_allocation;
        void* matrix_memory;
        VkDescriptorSet pass_set;

        float matrix[4][4];
};

ShadowMap sun_shadow = { .size = sun_shadow_map_size };
ShadowMap spot_shadow = { .size = spot_shadow_map_size };

VkFormat shadow_format = VK_FORMAT_UNDEFINED;
VkSampler vk_shadow_sampler;

VkShaderModule vk_shadow_vertex_shader;
VkDescriptorSetLayout vk_shadow_set_layout;
VkPipelineLayout vk_shadow_pipeline_layout;
VkPipeline vk_shadow_pipeline_front_cull;
VkPipeline vk_shadow_pipeline_back_cull;

VkShaderModule vk_vertex_shader;
VkShaderModule vk_fragment_shader;
VkShaderModule vk_marker_vertex_shader;
VkShaderModule vk_marker_fragment_shader;

VkDescriptorSetLayout vk_scene_set_layout;
VkDescriptorSetLayout vk_model_set_layout;
VkPipelineLayout vk_pipeline_layout;

VkPipeline vk_pipeline;
VkPipeline vk_marker_triangle_pipeline;
VkPipeline vk_marker_line_pipeline;

VkDescriptorPool vk_descriptor_pool;
VkDescriptorSet vk_scene_set;

VkBuffer vk_vertex_buffer;
VmaAllocation vk_vertex_buffer_allocation;

VkBuffer vk_index_buffer;
VmaAllocation vk_index_buffer_allocation;

VkBuffer vk_scene_buffer;
VmaAllocation vk_scene_buffer_allocation;
void* vk_scene_buffer_memory;

VkBuffer vk_model_buffer;
VmaAllocation vk_model_buffer_allocation;
void* vk_model_buffer_memory;

VkBuffer vk_point_lights_buffer;
VmaAllocation vk_point_lights_buffer_allocation;
void* vk_point_lights_buffer_memory;

VkBuffer vk_spot_lights_buffer;
VmaAllocation vk_spot_lights_buffer_allocation;
void* vk_spot_lights_buffer_memory;

VkBuffer vk_marker_cube_buffer;
VmaAllocation vk_marker_cube_buffer_allocation;
MarkerVertex* vk_marker_cube_buffer_memory;

VkBuffer vk_marker_line_buffer;
VmaAllocation vk_marker_line_buffer_allocation;
MarkerVertex* vk_marker_line_buffer_memory;

VkShaderModule loadShaderModule(const char path[]) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
                std::cerr << "Failed to open shader file " << path << '\n';
                return VK_NULL_HANDLE;
        }

        const size_t size = static_cast<size_t>(file.tellg());
        std::vector<uint32_t> buffer(size / sizeof(uint32_t));

        file.seekg(0);
        file.read(reinterpret_cast<char*>(buffer.data()), size);
        file.close();

        const VkShaderModuleCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .codeSize = size,
                .pCode = buffer.data(),
        };

        VkShaderModule result;
        if (vkCreateShaderModule(context.device, &info, nullptr, &result) != VK_SUCCESS) {
                return VK_NULL_HANDLE;
        }

        return result;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation, void** mapped) {
        const VkBufferCreateInfo buffer_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        const VmaAllocationCreateInfo allocation_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VmaAllocationInfo result_info;
        if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
                            &buffer, &allocation, &result_info) != VK_SUCCESS) {
                return false;
        }

        *mapped = result_info.pMappedData;
        return true;
}

struct VertexInputLayout {
        uint32_t stride;
        const VkVertexInputAttributeDescription* attributes;
        uint32_t attribute_count;
};

const VkVertexInputAttributeDescription mesh_vertex_attributes[] = {
        {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = 0,
        },
        {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = 12,
        },
        {
                .location = 2,
                .binding = 0,
                .format = VK_FORMAT_R32G32_SFLOAT,
                .offset = 24,
        },
};

const VkVertexInputAttributeDescription marker_vertex_attributes[] = {
        {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = 0,
        },
        {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = 12,
        },
};

const VertexInputLayout mesh_input_layout = { sizeof(Vertex), mesh_vertex_attributes, 3 };
const VertexInputLayout marker_input_layout = { sizeof(MarkerVertex), marker_vertex_attributes, 2 };

bool createPipeline(VkShaderModule vertex_shader, VkShaderModule fragment_shader,
                    VkPrimitiveTopology topology, VkCullModeFlags cull_mode,
                    const VertexInputLayout& input_layout, VkPipeline& pipeline) {
        const VkPipelineShaderStageCreateInfo stage_infos[] = {
                {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .stage = VK_SHADER_STAGE_VERTEX_BIT,
                        .module = vertex_shader,
                        .pName = "main",
                },
                {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                        .module = fragment_shader,
                        .pName = "main",
                },
        };

        const VkVertexInputBindingDescription vertex_bindings[] = {
                {
                        .binding = 0,
                        .stride = input_layout.stride,
                        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
                },
        };

        const VkPipelineVertexInputStateCreateInfo vertex_input_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = sizeof(vertex_bindings) / sizeof(vertex_bindings[0]),
                .pVertexBindingDescriptions = vertex_bindings,
                .vertexAttributeDescriptionCount = input_layout.attribute_count,
                .pVertexAttributeDescriptions = input_layout.attributes,
        };

        const VkPipelineInputAssemblyStateCreateInfo assembly_state_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = topology,
        };

        const VkPipelineViewportStateCreateInfo viewport_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                .viewportCount = 1,
                .scissorCount = 1,
        };

        const VkPipelineRasterizationStateCreateInfo raster_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = cull_mode,
                .frontFace = VK_FRONT_FACE_CLOCKWISE,
                .lineWidth = 1.0f,
        };

        const VkPipelineMultisampleStateCreateInfo sample_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };

        const VkPipelineDepthStencilStateCreateInfo depth_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = true,
                .depthWriteEnable = true,
                .depthCompareOp = VK_COMPARE_OP_LESS,
        };

        const VkPipelineColorBlendAttachmentState attachment_info = {
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                  VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT |
                                  VK_COLOR_COMPONENT_A_BIT,
        };

        const VkPipelineColorBlendStateCreateInfo blend_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 1,
                .pAttachments = &attachment_info,
        };

        const VkDynamicState dynamic_states[] = {
                VK_DYNAMIC_STATE_VIEWPORT,
                VK_DYNAMIC_STATE_SCISSOR,
        };

        const VkPipelineDynamicStateCreateInfo dynamic_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                .dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
                .pDynamicStates = dynamic_states,
        };

        const VkGraphicsPipelineCreateInfo pipeline_info = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .stageCount = sizeof(stage_infos) / sizeof(stage_infos[0]),
                .pStages = stage_infos,
                .pVertexInputState = &vertex_input_state,
                .pInputAssemblyState = &assembly_state_info,
                .pViewportState = &viewport_info,
                .pRasterizationState = &raster_info,
                .pMultisampleState = &sample_info,
                .pDepthStencilState = &depth_info,
                .pColorBlendState = &blend_info,
                .pDynamicState = &dynamic_state,
                .layout = vk_pipeline_layout,
                .renderPass = context.render_pass,
                .subpass = 0,
        };

        return vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
                                         nullptr, &pipeline) == VK_SUCCESS;
}

ico::Vec3 toVec3(const float v[3]) {
        return { v[0], v[1], v[2] };
}

ico::Vec3 directionOf(const float v[3]) {
        const ico::Vec3 d = toVec3(v);
        if (ico::vlength(d) < 1e-4f) {
                return { 0.0f, -1.0f, 0.0f };
        }
        return ico::vnormalize(d);
}

struct LightFrame {
        ico::Vec3 eye;
        ico::Vec3 forward;
        ico::Vec3 right;
        ico::Vec3 up;
};

LightFrame sun_frame = {};

LightFrame makeLightFrame(ico::Vec3 eye, ico::Vec3 target) {
        LightFrame frame = {};
        frame.eye = eye;
        frame.forward = ico::vnormalize(ico::vsub(target, eye));

        const ico::Vec3 helper = fabsf(frame.forward.y) < 0.99f ? ico::Vec3{ 0.0f, 1.0f, 0.0f }
                                                                : ico::Vec3{ 1.0f, 0.0f, 0.0f };
        frame.right = ico::vnormalize(ico::vcross(helper, frame.forward));
        frame.up = ico::vcross(frame.forward, frame.right);
        return frame;
}

ico::Mat4 lookAt(const LightFrame& frame) {
        ico::Mat4 m = ico::identity();

        m.m[0][0] = frame.right.x;   m.m[1][0] = frame.right.y;   m.m[2][0] = frame.right.z;
        m.m[3][0] = -ico::vdot(frame.right, frame.eye);

        m.m[0][1] = frame.up.x;      m.m[1][1] = frame.up.y;      m.m[2][1] = frame.up.z;
        m.m[3][1] = -ico::vdot(frame.up, frame.eye);

        m.m[0][2] = frame.forward.x; m.m[1][2] = frame.forward.y; m.m[2][2] = frame.forward.z;
        m.m[3][2] = -ico::vdot(frame.forward, frame.eye);

        return m;
}

int activeSpotShadow() {
        return (spot_shadow_light >= 0 && spot_shadow_light < spot_light_count) ? spot_shadow_light : -1;
}

void updateShadowMatrices() {
        const ico::Vec3 sun_direction = directionOf(directional_direction);
        const ico::Vec3 center = toVec3(sun_shadow_center);
        const float distance = sun_shadow_distance;
        const float half_size = sun_shadow_half_size;

        sun_frame = makeLightFrame(ico::vsub(center, ico::vscale(sun_direction, distance)), center);

        const ico::Mat4 sun_projection = ico::orthographic(-half_size, half_size, -half_size, half_size,
                                                           0.0f, 2.0f * distance);
        const ico::Mat4 sun_matrix = ico::mul(sun_projection, lookAt(sun_frame));
        std::memcpy(sun_shadow.matrix, sun_matrix.m, sizeof(sun_matrix.m));

        ico::Mat4 spot_matrix = ico::identity();
        const int spot = activeSpotShadow();
        if (spot >= 0) {
                const SpotLightUi& light = spot_lights[spot];
                const ico::Vec3 position = toVec3(light.position);
                const ico::Vec3 direction = directionOf(light.direction);

                const LightFrame frame = makeLightFrame(position, ico::vadd(position, direction));

                const float fov = fminf(170.0f, 2.0f * light.outer_degrees + 2.0f) * to_radians;
                const ico::Mat4 spot_projection = ico::perspective(fov, 1.0f, spot_shadow_near,
                                                                   spot_shadow_far);
                spot_matrix = ico::mul(spot_projection, lookAt(frame));
        }
        std::memcpy(spot_shadow.matrix, spot_matrix.m, sizeof(spot_matrix.m));

        std::memcpy(sun_shadow.matrix_memory, sun_shadow.matrix, sizeof(sun_shadow.matrix));
        vmaFlushAllocation(context.allocator, sun_shadow.matrix_allocation, 0, VK_WHOLE_SIZE);
        std::memcpy(spot_shadow.matrix_memory, spot_shadow.matrix, sizeof(spot_shadow.matrix));
        vmaFlushAllocation(context.allocator, spot_shadow.matrix_allocation, 0, VK_WHOLE_SIZE);
}

uint32_t addVertex(uint32_t& vertex_cursor, ico::Vec3 position, ico::Vec3 normal, float u, float v) {
        mesh_vertices[vertex_cursor] = {
                .position = { position.x, position.y, position.z },
                .normal = { normal.x, normal.y, normal.z },
                .uv = { u, v },
        };
        return vertex_cursor++;
}

void addOrientedTriangle(uint32_t& index_cursor, uint32_t ia, uint32_t ib, uint32_t ic,
                         ico::Vec3 outward) {
        const ico::Vec3 a = toVec3(mesh_vertices[ia].position);
        const ico::Vec3 b = toVec3(mesh_vertices[ib].position);
        const ico::Vec3 c = toVec3(mesh_vertices[ic].position);

        const ico::Vec3 normal = ico::vcross(ico::vsub(b, a), ico::vsub(c, a));
        if (ico::vdot(normal, outward) < 0.0f) {
                const uint32_t swap = ib;
                ib = ic;
                ic = swap;
        }

        mesh_indices[index_cursor++] = ia;
        mesh_indices[index_cursor++] = ib;
        mesh_indices[index_cursor++] = ic;
}

void generateBox(uint32_t& vertex_cursor, uint32_t& index_cursor) {
        struct Face {
                ico::Vec3 normal;
                ico::Vec3 u_axis;
                ico::Vec3 v_axis;
        };

        const Face faces[6] = {
                { { +1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f } },
                { { -1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f } },
                { { 0.0f, +1.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
                { { 0.0f, -1.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
                { { 0.0f, 0.0f, +1.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
                { { 0.0f, 0.0f, -1.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
        };

        const uint32_t first_index = index_cursor;

        for (const Face& face : faces) {
                uint32_t ids[4];
                for (int k = 0; k < 4; k++) {
                        const float su = (k & 1) ? 0.5f : -0.5f;
                        const float sv = (k & 2) ? 0.5f : -0.5f;

                        ico::Vec3 position = ico::vscale(face.normal, 0.5f);
                        position = ico::vadd(position, ico::vscale(face.u_axis, su));
                        position = ico::vadd(position, ico::vscale(face.v_axis, sv));

                        ids[k] = addVertex(vertex_cursor, position, face.normal,
                                           (k & 1) ? 1.0f : 0.0f, (k & 2) ? 1.0f : 0.0f);
                }

                addOrientedTriangle(index_cursor, ids[0], ids[1], ids[3], face.normal);
                addOrientedTriangle(index_cursor, ids[0], ids[3], ids[2], face.normal);
        }

        mesh_ranges[geometry_box] = { first_index, index_cursor - first_index };
}

void generateSphere(uint32_t& vertex_cursor, uint32_t& index_cursor) {
        const uint32_t first_vertex = vertex_cursor;
        const uint32_t first_index = index_cursor;

        for (uint32_t ring = 0; ring <= sphere_rings; ring++) {
                const float phi = pi * (float)ring / (float)sphere_rings;
                for (uint32_t segment = 0; segment <= sphere_segments; segment++) {
                        const float theta = 2.0f * pi * (float)segment / (float)sphere_segments;
                        const ico::Vec3 direction = {
                                sinf(phi) * cosf(theta), cosf(phi), sinf(phi) * sinf(theta),
                        };
                        addVertex(vertex_cursor, ico::vscale(direction, 0.5f), direction,
                                  (float)segment / (float)sphere_segments,
                                  (float)ring / (float)sphere_rings);
                }
        }

        for (uint32_t ring = 0; ring < sphere_rings; ring++) {
                for (uint32_t segment = 0; segment < sphere_segments; segment++) {
                        const uint32_t i0 = first_vertex + ring * (sphere_segments + 1) + segment;
                        const uint32_t i1 = i0 + 1;
                        const uint32_t i2 = i0 + (sphere_segments + 1);
                        const uint32_t i3 = i2 + 1;

                        const ico::Vec3 hint_a = toVec3(mesh_vertices[i0].normal);
                        const ico::Vec3 hint_b = toVec3(mesh_vertices[i3].normal);
                        const ico::Vec3 hint = ico::vadd(hint_a, hint_b);

                        addOrientedTriangle(index_cursor, i0, i2, i1, hint);
                        addOrientedTriangle(index_cursor, i1, i2, i3, hint);
                }
        }

        mesh_ranges[geometry_sphere] = { first_index, index_cursor - first_index };
}

void generatePyramid(uint32_t& vertex_cursor, uint32_t& index_cursor) {
        const uint32_t first_index = index_cursor;

        const ico::Vec3 apex = { 0.0f, 0.5f, 0.0f };
        const ico::Vec3 corners[4] = {
                { -0.5f, -0.5f, -0.5f },
                { +0.5f, -0.5f, -0.5f },
                { +0.5f, -0.5f, +0.5f },
                { -0.5f, -0.5f, +0.5f },
        };
        const ico::Vec3 solid_center = { 0.0f, -0.1f, 0.0f };

        for (int side = 0; side < 4; side++) {
                const ico::Vec3 b0 = corners[side];
                const ico::Vec3 b1 = corners[(side + 1) % 4];

                ico::Vec3 normal = ico::vnormalize(ico::vcross(ico::vsub(b1, b0), ico::vsub(apex, b0)));
                const ico::Vec3 face_center = ico::vscale(ico::vadd(ico::vadd(b0, b1), apex), 1.0f / 3.0f);
                if (ico::vdot(normal, ico::vsub(face_center, solid_center)) < 0.0f) {
                        normal = ico::vscale(normal, -1.0f);
                }

                const uint32_t ia = addVertex(vertex_cursor, b0, normal, 0.0f, 0.0f);
                const uint32_t ib = addVertex(vertex_cursor, b1, normal, 1.0f, 0.0f);
                const uint32_t ic = addVertex(vertex_cursor, apex, normal, 0.5f, 1.0f);
                addOrientedTriangle(index_cursor, ia, ib, ic, normal);
        }

        const ico::Vec3 down = { 0.0f, -1.0f, 0.0f };
        const uint32_t base[4] = {
                addVertex(vertex_cursor, corners[0], down, 0.0f, 0.0f),
                addVertex(vertex_cursor, corners[1], down, 1.0f, 0.0f),
                addVertex(vertex_cursor, corners[2], down, 1.0f, 1.0f),
                addVertex(vertex_cursor, corners[3], down, 0.0f, 1.0f),
        };
        addOrientedTriangle(index_cursor, base[0], base[1], base[2], down);
        addOrientedTriangle(index_cursor, base[0], base[2], base[3], down);

        mesh_ranges[geometry_pyramid] = { first_index, index_cursor - first_index };
}

void generateMeshes() {
        uint32_t vertex_cursor = 0;
        uint32_t index_cursor = 0;

        for (uint32_t t = 0; t < index_count / 3; t++) {
                const ico::Vec3 a = toVec3(positions[face_indices[3 * t + 0]]);
                const ico::Vec3 b = toVec3(positions[face_indices[3 * t + 1]]);
                const ico::Vec3 c = toVec3(positions[face_indices[3 * t + 2]]);

                ico::Vec3 normal = ico::vnormalize(ico::vcross(ico::vsub(b, a), ico::vsub(c, a)));

                const ico::Vec3 center = ico::vscale(ico::vadd(ico::vadd(a, b), c), 1.0f / 3.0f);
                if (ico::vdot(normal, center) < 0.0f) {
                        normal = ico::vscale(normal, -1.0f);
                }

                for (uint32_t k = 0; k < 3; k++) {
                        const uint32_t i = 3 * t + k;
                        const float* p = positions[face_indices[i]];

                        const ico::Vec3 direction = ico::vnormalize(toVec3(p));
                        const float u = 0.5f + atan2f(direction.z, direction.x) / (2.0f * pi);
                        const float v = 0.5f - asinf(fmaxf(-1.0f, fminf(1.0f, direction.y))) / pi;

                        mesh_vertices[vertex_cursor + k] = {
                                .position = { p[0], p[1], p[2] },
                                .normal = { normal.x, normal.y, normal.z },
                                .uv = { u, v },
                        };
                        mesh_indices[index_cursor + k] = vertex_cursor + k;
                }

                vertex_cursor += 3;
                index_cursor += 3;
        }

        mesh_ranges[geometry_icosahedron].first_index = 0;
        mesh_ranges[geometry_icosahedron].index_count = index_cursor;

        const float floor_corners[4][3] = {
                { -1.0f, 0.0f, -1.0f },
                { +1.0f, 0.0f, -1.0f },
                { -1.0f, 0.0f, +1.0f },
                { +1.0f, 0.0f, +1.0f },
        };
        const float floor_normal[3] = { 0.0f, 1.0f, 0.0f };
        const float floor_uvs[4][2] = {
                { 0.0f, 0.0f },
                { floor_uv_repeat, 0.0f },
                { 0.0f, floor_uv_repeat },
                { floor_uv_repeat, floor_uv_repeat },
        };
        const uint32_t floor_triangles[] = { 0, 2, 1, 1, 2, 3 };

        const uint32_t floor_first_vertex = vertex_cursor;
        for (uint32_t k = 0; k < floor_vertex_count; k++) {
                mesh_vertices[vertex_cursor++] = {
                        .position = { floor_corners[k][0], floor_corners[k][1], floor_corners[k][2] },
                        .normal = { floor_normal[0], floor_normal[1], floor_normal[2] },
                        .uv = { floor_uvs[k][0], floor_uvs[k][1] },
                };
        }
        for (uint32_t k = 0; k < floor_index_count; k++) {
                mesh_indices[index_cursor++] = floor_first_vertex + floor_triangles[k];
        }

        mesh_ranges[geometry_floor].first_index = mesh_ranges[geometry_icosahedron].index_count;
        mesh_ranges[geometry_floor].index_count = floor_index_count;

        generateBox(vertex_cursor, index_cursor);
        generateSphere(vertex_cursor, index_cursor);
        generatePyramid(vertex_cursor, index_cursor);
}

ico::Vec3 markerColor(const float color[3]) {
        const float m = fmaxf(color[0], fmaxf(color[1], color[2]));
        if (m < 1e-4f) {
                return { 1.0f, 1.0f, 1.0f };
        }
        return { color[0] / m, color[1] / m, color[2] / m };
}

void pushCube(MarkerVertex*& out, ico::Vec3 center, ico::Vec3 color) {
        ico::Vec3 corners[8];
        for (int i = 0; i < 8; i++) {
                corners[i] = {
                        center.x + ((i & 1) ? marker_half_size : -marker_half_size),
                        center.y + ((i & 2) ? marker_half_size : -marker_half_size),
                        center.z + ((i & 4) ? marker_half_size : -marker_half_size),
                };
        }

        static const int triangles[12][3] = {
                { 0, 1, 3 }, { 0, 3, 2 },
                { 4, 6, 7 }, { 4, 7, 5 },
                { 0, 2, 6 }, { 0, 6, 4 },
                { 1, 5, 7 }, { 1, 7, 3 },
                { 0, 4, 5 }, { 0, 5, 1 },
                { 2, 3, 7 }, { 2, 7, 6 },
        };

        for (int t = 0; t < 12; t++) {
                for (int k = 0; k < 3; k++) {
                        const ico::Vec3 p = corners[triangles[t][k]];
                        *out++ = { { p.x, p.y, p.z }, { color.x, color.y, color.z } };
                }
        }
}

void pushLine(MarkerVertex*& out, ico::Vec3 a, ico::Vec3 b) {
        *out++ = { { a.x, a.y, a.z }, { 1.0f, 1.0f, 1.0f } };
        *out++ = { { b.x, b.y, b.z }, { 1.0f, 1.0f, 1.0f } };
}

void pushCone(MarkerVertex*& out, const SpotLightUi& light) {
        const ico::Vec3 apex = toVec3(light.position);
        const ico::Vec3 dir = directionOf(light.direction);

        const ico::Vec3 helper = fabsf(dir.y) < 0.99f ? ico::Vec3{ 0.0f, 1.0f, 0.0f }
                                                      : ico::Vec3{ 1.0f, 0.0f, 0.0f };
        const ico::Vec3 right = ico::vnormalize(ico::vcross(helper, dir));
        const ico::Vec3 up = ico::vcross(dir, right);

        const ico::Vec3 base_center = ico::vadd(apex, ico::vscale(dir, cone_length));
        const float radius = cone_length * tanf(light.outer_degrees * to_radians);

        pushLine(out, apex, base_center);

        ico::Vec3 previous = {};
        for (int k = 0; k <= cone_ring_segments; k++) {
                const float angle = 2.0f * pi * (float)k / (float)cone_ring_segments;
                const ico::Vec3 offset = ico::vadd(ico::vscale(right, cosf(angle) * radius),
                                                   ico::vscale(up, sinf(angle) * radius));
                const ico::Vec3 point = ico::vadd(base_center, offset);

                if (k > 0) {
                        pushLine(out, previous, point);
                        if ((k - 1) % cone_spoke_step == 0) {
                                pushLine(out, apex, previous);
                        }
                }
                previous = point;
        }
}

void pushSunVolume(MarkerVertex*& out) {
        const float half_size = sun_shadow_half_size;
        const float far_distance = 2.0f * sun_shadow_distance;

        ico::Vec3 corners[8];
        for (int i = 0; i < 8; i++) {
                const float sx = (i & 1) ? half_size : -half_size;
                const float sy = (i & 2) ? half_size : -half_size;
                const float depth = (i & 4) ? far_distance : 0.0f;

                ico::Vec3 p = sun_frame.eye;
                p = ico::vadd(p, ico::vscale(sun_frame.right, sx));
                p = ico::vadd(p, ico::vscale(sun_frame.up, sy));
                p = ico::vadd(p, ico::vscale(sun_frame.forward, depth));
                corners[i] = p;
        }

        for (int i = 0; i < 8; i++) {
                for (int bit = 1; bit <= 4; bit <<= 1) {
                        if ((i & bit) == 0) {
                                pushLine(out, corners[i], corners[i | bit]);
                        }
                }
        }
}

void buildMarkers() {
        marker_cube_vertices_used = 0;
        marker_line_vertices_used = 0;

        MarkerVertex* cubes = vk_marker_cube_buffer_memory;
        MarkerVertex* cubes_begin = cubes;
        MarkerVertex* lines = vk_marker_line_buffer_memory;
        MarkerVertex* lines_begin = lines;

        if (show_light_markers) {
                for (int i = 0; i < point_light_count; i++) {
                        pushCube(cubes, toVec3(point_lights[i].position), markerColor(point_lights[i].color));
                }
                for (int i = 0; i < spot_light_count; i++) {
                        pushCube(cubes, toVec3(spot_lights[i].position), markerColor(spot_lights[i].color));
                }

                for (int i = 0; i < spot_light_count; i++) {
                        pushCone(lines, spot_lights[i]);
                }
        }

        if (show_sun_volume && sun_shadow_enabled) {
                pushSunVolume(lines);
        }

        marker_cube_vertices_used = (uint32_t)(cubes - cubes_begin);
        marker_line_vertices_used = (uint32_t)(lines - lines_begin);

        vmaFlushAllocation(context.allocator, vk_marker_cube_buffer_allocation, 0, VK_WHOLE_SIZE);
        vmaFlushAllocation(context.allocator, vk_marker_line_buffer_allocation, 0, VK_WHOLE_SIZE);
}

void uploadScene() {
        const float aspect = context.swapchain_extent.height == 0
                ? 1.0f
                : (float)context.swapchain_extent.width / (float)context.swapchain_extent.height;

        const ico::Mat4 view = ico::mul(
                ico::rotate_x(-camera_pitch_degrees * to_radians),
                ico::mul(ico::rotate_y(-camera_yaw_degrees * to_radians),
                         ico::translate(-camera_position[0], -camera_position[1], -camera_position[2])));

        const ico::Mat4 projection = ico::perspective(fov_degrees * to_radians, aspect,
                                                      near_plane, far_plane);
        const ico::Mat4 view_projection = ico::mul(projection, view);

        SceneUniforms scene = {};
        std::memcpy(scene.view_projection, view_projection.m, sizeof(view_projection.m));

        std::memcpy(scene.camera_position, camera_position, sizeof(camera_position));

        const ico::Vec3 direction = directionOf(directional_direction);
        scene.directional_light_direction[0] = direction.x;
        scene.directional_light_direction[1] = direction.y;
        scene.directional_light_direction[2] = direction.z;

        for (int k = 0; k < 3; k++) {
                scene.directional_light_color[k] = directional_color[k] * directional_intensity;
                scene.ambient_light[k] = ambient_color[k];
        }

        scene.point_light_count = (uint32_t)point_light_count;
        scene.spot_light_count = (uint32_t)spot_light_count;

        std::memcpy(scene.sun_shadow_matrix, sun_shadow.matrix, sizeof(sun_shadow.matrix));
        std::memcpy(scene.spot_shadow_matrix, spot_shadow.matrix, sizeof(spot_shadow.matrix));
        scene.spot_shadow_index = activeSpotShadow();
        scene.shadow_flags = (sun_shadow_enabled ? shadow_flag_sun : 0u) |
                             (scene.spot_shadow_index >= 0 ? shadow_flag_spot : 0u) |
                             (shadow_pcf ? shadow_flag_pcf : 0u);

        std::memcpy(vk_scene_buffer_memory, &scene, sizeof(scene));
        vmaFlushAllocation(context.allocator, vk_scene_buffer_allocation, 0, VK_WHOLE_SIZE);
}

void uploadLights() {
        PointLightGpu gpu_points[max_point_lights] = {};
        for (int i = 0; i < point_light_count; i++) {
                for (int k = 0; k < 3; k++) {
                        gpu_points[i].position[k] = point_lights[i].position[k];
                        gpu_points[i].color[k] = point_lights[i].color[k] * point_lights[i].intensity;
                }
        }
        std::memcpy(vk_point_lights_buffer_memory, gpu_points, sizeof(gpu_points));
        vmaFlushAllocation(context.allocator, vk_point_lights_buffer_allocation, 0, VK_WHOLE_SIZE);

        SpotLightGpu gpu_spots[max_spot_lights] = {};
        for (int i = 0; i < spot_light_count; i++) {
                const ico::Vec3 direction = directionOf(spot_lights[i].direction);
                gpu_spots[i].direction[0] = direction.x;
                gpu_spots[i].direction[1] = direction.y;
                gpu_spots[i].direction[2] = direction.z;
                gpu_spots[i].cos_inner = cosf(spot_lights[i].inner_degrees * to_radians);
                gpu_spots[i].cos_outer = cosf(spot_lights[i].outer_degrees * to_radians);
                for (int k = 0; k < 3; k++) {
                        gpu_spots[i].position[k] = spot_lights[i].position[k];
                        gpu_spots[i].color[k] = spot_lights[i].color[k] * spot_lights[i].intensity;
                }
        }
        std::memcpy(vk_spot_lights_buffer_memory, gpu_spots, sizeof(gpu_spots));
        vmaFlushAllocation(context.allocator, vk_spot_lights_buffer_allocation, 0, VK_WHOLE_SIZE);
}

ico::Mat4 objectModelMatrix(const SceneObject& object) {
        const ico::Mat4 orientation = ico::mul(
                ico::rotate_z(object.rotation_degrees[2] * to_radians),
                ico::mul(ico::rotate_y(object.rotation_degrees[1] * to_radians),
                         ico::rotate_x(object.rotation_degrees[0] * to_radians)));

        float position[3] = { object.position[0], object.position[1], object.position[2] };
        if (object.grounded) {
                position[1] = objects[object_floor].position[1] + object.scale[1] * 0.5f;
        }

        if (object.geometry == geometry_icosahedron) {
                const float phase = animation_time;
                const float offset_x = orbit_radius * cosf(phase);
                const float offset_y = wave_amplitude * sinf((float)wave_count * phase);
                const float offset_z = orbit_radius * sinf(phase);

                const float spin_angle = phase * spin_speed;
                const ico::Mat4 spin = ico::mul(ico::rotate_y(spin_angle),
                                                ico::rotate_x(spin_angle * 0.5f));

                return ico::mul(
                        ico::translate(position[0] + offset_x,
                                       position[1] + offset_y,
                                       position[2] + offset_z),
                        ico::mul(orientation,
                                 ico::mul(spin,
                                          ico::scale(object.scale[0], object.scale[1], object.scale[2]))));
        }

        return ico::mul(
                ico::translate(position[0], position[1], position[2]),
                ico::mul(orientation,
                         ico::scale(object.scale[0], object.scale[1], object.scale[2])));
}

void uploadObjects() {
        for (int i = 0; i < object_count; i++) {
                const ico::Mat4 model = objectModelMatrix(objects[i]);

                ModelUniform uniform = {};
                std::memcpy(uniform.model, model.m, sizeof(model.m));
                std::memcpy(uniform.albedo, objects[i].albedo_tint, sizeof(objects[i].albedo_tint));
                std::memcpy(uniform.specular, objects[i].specular_tint, sizeof(objects[i].specular_tint));
                uniform.alpha = objects[i].shininess;
                uniform.emissive = objects[i].emissive_strength;
                uniform.uv_density = objects[i].uv_density;
                uniform.uv_mode = objects[i].uv_mode;

                uint8_t* destination = reinterpret_cast<uint8_t*>(vk_model_buffer_memory) +
                                       static_cast<size_t>(i) * model_uniform_stride;
                std::memcpy(destination, &uniform, sizeof(uniform));
        }

        vmaFlushAllocation(context.allocator, vk_model_buffer_allocation, 0, VK_WHOLE_SIZE);
}

bool beginOneTimeCommands(VkCommandBuffer& command_buffer) {
        const VkCommandBufferAllocateInfo allocate_info = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = vk_upload_command_pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
        };

        if (vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer) != VK_SUCCESS) {
                return false;
        }

        const VkCommandBufferBeginInfo begin_info = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
                vkFreeCommandBuffers(context.device, vk_upload_command_pool, 1, &command_buffer);
                return false;
        }

        return true;
}

bool endOneTimeCommands(VkCommandBuffer command_buffer) {
        if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
                vkFreeCommandBuffers(context.device, vk_upload_command_pool, 1, &command_buffer);
                return false;
        }

        const VkSubmitInfo submit_info = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &command_buffer,
        };

        vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
        vkQueueWaitIdle(context.graphics_queue);

        vkFreeCommandBuffers(context.device, vk_upload_command_pool, 1, &command_buffer);
        return true;
}

bool uploadBufferDeviceLocal(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                             VkPipelineStageFlags destination_stage,
                             VkAccessFlags destination_access,
                             VkBuffer& buffer, VmaAllocation& allocation) {
        const VkBufferCreateInfo buffer_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        const VmaAllocationCreateInfo allocation_info = {
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
                            &buffer, &allocation, nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create device local buffer\n";
                return false;
        }

        const VkBufferCreateInfo staging_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        const VmaAllocationCreateInfo staging_allocation_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VkBuffer staging_buffer;
        VmaAllocation staging_allocation;
        VmaAllocationInfo staging_result_info;
        if (vmaCreateBuffer(context.allocator, &staging_info, &staging_allocation_info,
                            &staging_buffer, &staging_allocation,
                            &staging_result_info) != VK_SUCCESS) {
                std::cerr << "Failed to create staging buffer\n";
                vmaDestroyBuffer(context.allocator, buffer, allocation);
                return false;
        }

        std::memcpy(staging_result_info.pMappedData, data, static_cast<size_t>(size));
        vmaFlushAllocation(context.allocator, staging_allocation, 0, VK_WHOLE_SIZE);

        VkCommandBuffer command_buffer;
        if (!beginOneTimeCommands(command_buffer)) {
                vmaDestroyBuffer(context.allocator, staging_buffer, staging_allocation);
                vmaDestroyBuffer(context.allocator, buffer, allocation);
                return false;
        }

        const VkBufferCopy copy_region = {
                .srcOffset = 0,
                .dstOffset = 0,
                .size = size,
        };
        vkCmdCopyBuffer(command_buffer, staging_buffer, buffer, 1, &copy_region);

        const VkBufferMemoryBarrier barrier = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = destination_access,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = buffer,
                .offset = 0,
                .size = size,
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, destination_stage,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);

        const bool submitted = endOneTimeCommands(command_buffer);

        vmaDestroyBuffer(context.allocator, staging_buffer, staging_allocation);

        if (!submitted) {
                vmaDestroyBuffer(context.allocator, buffer, allocation);
                return false;
        }

        return true;
}

bool createTextureImage(uint32_t width, uint32_t height, const void* pixels,
                        const char* name, Texture& texture) {
        texture.name = name;
        texture.width = width;
        texture.height = height;

        const VkImageCreateInfo image_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .extent = { width, height, 1 },
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };

        const VmaAllocationCreateInfo allocation_info = {
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
                           &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create texture image '" << name << "'\n";
                return false;
        }

        const VkDeviceSize image_size = static_cast<VkDeviceSize>(width) * height * 4;

        const VkBufferCreateInfo staging_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = image_size,
                .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        const VmaAllocationCreateInfo staging_allocation_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VkBuffer staging_buffer;
        VmaAllocation staging_allocation;
        VmaAllocationInfo staging_result_info;
        if (vmaCreateBuffer(context.allocator, &staging_info, &staging_allocation_info,
                            &staging_buffer, &staging_allocation,
                            &staging_result_info) != VK_SUCCESS) {
                std::cerr << "Failed to create staging buffer for texture '" << name << "'\n";
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
                return false;
        }

        std::memcpy(staging_result_info.pMappedData, pixels, static_cast<size_t>(image_size));
        vmaFlushAllocation(context.allocator, staging_allocation, 0, VK_WHOLE_SIZE);

        VkCommandBuffer command_buffer;
        if (!beginOneTimeCommands(command_buffer)) {
                vmaDestroyBuffer(context.allocator, staging_buffer, staging_allocation);
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
                return false;
        }

        const VkImageMemoryBarrier to_transfer = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = texture.image,
                .subresourceRange = {
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = 1,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                },
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &to_transfer);

        const VkBufferImageCopy copy_region = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                },
                .imageOffset = { 0, 0, 0 },
                .imageExtent = { width, height, 1 },
        };
        vkCmdCopyBufferToImage(command_buffer, staging_buffer, texture.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

        const VkImageMemoryBarrier to_shader_read = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = texture.image,
                .subresourceRange = {
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = 1,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                },
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &to_shader_read);

        const bool submitted = endOneTimeCommands(command_buffer);

        vmaDestroyBuffer(context.allocator, staging_buffer, staging_allocation);

        if (!submitted) {
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
                return false;
        }

        const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = texture.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .components = {
                        .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                        .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                        .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                        .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
                .subresourceRange = {
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = 1,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                },
        };

        if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
                std::cerr << "Failed to create image view for texture '" << name << "'\n";
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
                return false;
        }

        return true;
}

bool createBlackTexture() {
        const uint8_t black_pixel[4] = { 0, 0, 0, 255 };

        Texture texture;
        if (!createTextureImage(1, 1, black_pixel, "black (1x1)", texture)) {
                return false;
        }

        textures.push_back(std::move(texture));
        return true;
}

bool loadTextureFile(const char* path, const char* name, int& texture_index) {
        unsigned width = 0;
        unsigned height = 0;
        std::vector<unsigned char> pixels;

        const unsigned error = lodepng::decode(pixels, width, height, path,
                                               LCT_RGBA, 8);
        if (error != 0) {
                std::cerr << "Failed to load texture '" << path << "': "
                          << lodepng_error_text(error) << '\n';
                return false;
        }

        Texture texture;
        const bool result = createTextureImage(static_cast<uint32_t>(width),
                                               static_cast<uint32_t>(height),
                                               pixels.data(), name, texture);

        if (!result) {
                return false;
        }

        texture_index = static_cast<int>(textures.size());
        textures.push_back(std::move(texture));

        std::cout << "Loaded texture '" << path << "' (" << width << "x" << height << ")\n";
        return true;
}

VkFormat selectShadowFormat() {
        const VkFormat candidates[] = {
                VK_FORMAT_D32_SFLOAT,
                VK_FORMAT_D16_UNORM,
        };

        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

        for (const VkFormat format : candidates) {
                VkFormatProperties properties;
                vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
                if ((properties.optimalTilingFeatures & required) == required) {
                        return format;
                }
        }

        return VK_FORMAT_UNDEFINED;
}

bool createShadowMap(ShadowMap& map) {
        const VkImageCreateInfo image_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = shadow_format,
                .extent = { map.size, map.size, 1 },
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                // Картинка и рисуется (глубина), и читается в шейдере.
                .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };

        const VmaAllocationCreateInfo allocation_info = {
                .usage = VMA_MEMORY_USAGE_AUTO,
        };

        if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
                           &map.image, &map.allocation, nullptr) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow map image\n";
                return false;
        }

        const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = map.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = shadow_format,
                .subresourceRange = {
                        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                        .baseMipLevel = 0,
                        .levelCount = 1,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                },
        };

        if (vkCreateImageView(context.device, &view_info, nullptr, &map.view) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow map image view\n";
                return false;
        }

        if (!createBuffer((sizeof(map.matrix) + 0xf) & ~0xf, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          map.matrix_buffer, map.matrix_allocation, &map.matrix_memory)) {
                std::cerr << "Failed to create shadow matrix uniform buffer\n";
                return false;
        }

        const VkDescriptorSetAllocateInfo set_allocate = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = vk_descriptor_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &vk_shadow_set_layout,
        };

        if (vkAllocateDescriptorSets(context.device, &set_allocate, &map.pass_set) != VK_SUCCESS) {
                std::cerr << "Failed to allocate shadow pass descriptor set\n";
                return false;
        }

        const VkDescriptorBufferInfo matrix_descriptor = {
                .buffer = map.matrix_buffer,
                .offset = 0,
                .range = sizeof(map.matrix),
        };

        const VkWriteDescriptorSet write = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = map.pass_set,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo = &matrix_descriptor,
        };
        vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);

        return true;
}

void destroyShadowMap(ShadowMap& map) {
        vmaDestroyBuffer(context.allocator, map.matrix_buffer, map.matrix_allocation);
        vkDestroyImageView(context.device, map.view, nullptr);
        vmaDestroyImage(context.allocator, map.image, map.allocation);
}

const VertexInputLayout shadow_input_layout = { sizeof(Vertex), mesh_vertex_attributes, 1 };

bool createShadowPipeline(VkCullModeFlags cull_mode, VkPipeline& pipeline) {
        const VkPipelineShaderStageCreateInfo stage_infos[] = {
                {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .stage = VK_SHADER_STAGE_VERTEX_BIT,
                        .module = vk_shadow_vertex_shader,
                        .pName = "main",
                },
        };

        const VkVertexInputBindingDescription vertex_bindings[] = {
                {
                        .binding = 0,
                        .stride = shadow_input_layout.stride, // шаг прежний, читаем только позицию
                        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
                },
        };

        const VkPipelineVertexInputStateCreateInfo vertex_input_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = sizeof(vertex_bindings) / sizeof(vertex_bindings[0]),
                .pVertexBindingDescriptions = vertex_bindings,
                .vertexAttributeDescriptionCount = shadow_input_layout.attribute_count,
                .pVertexAttributeDescriptions = shadow_input_layout.attributes,
        };

        const VkPipelineInputAssemblyStateCreateInfo assembly_state_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };

        const VkPipelineViewportStateCreateInfo viewport_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                .viewportCount = 1,
                .scissorCount = 1,
        };

        const VkPipelineRasterizationStateCreateInfo raster_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = cull_mode,
                .frontFace = VK_FRONT_FACE_CLOCKWISE,
                .depthBiasEnable = VK_TRUE, // смещение глубины при записи (против полос)
                .lineWidth = 1.0f,
        };

        const VkPipelineMultisampleStateCreateInfo sample_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };

        const VkPipelineDepthStencilStateCreateInfo depth_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_TRUE,
                .depthCompareOp = VK_COMPARE_OP_LESS,
        };

        // Цвет не пишем: цветовых вложений нет.
        const VkPipelineColorBlendStateCreateInfo blend_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        };

        const VkDynamicState dynamic_states[] = {
                VK_DYNAMIC_STATE_VIEWPORT,
                VK_DYNAMIC_STATE_SCISSOR,
                VK_DYNAMIC_STATE_DEPTH_BIAS,
        };

        const VkPipelineDynamicStateCreateInfo dynamic_state = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                .dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
                .pDynamicStates = dynamic_states,
        };

        const VkPipelineRenderingCreateInfo rendering_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 0,
                .depthAttachmentFormat = shadow_format,
        };

        const VkGraphicsPipelineCreateInfo pipeline_info = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .pNext = &rendering_info,
                .stageCount = sizeof(stage_infos) / sizeof(stage_infos[0]),
                .pStages = stage_infos,
                .pVertexInputState = &vertex_input_state,
                .pInputAssemblyState = &assembly_state_info,
                .pViewportState = &viewport_info,
                .pRasterizationState = &raster_info,
                .pMultisampleState = &sample_info,
                .pDepthStencilState = &depth_info,
                .pColorBlendState = &blend_info,
                .pDynamicState = &dynamic_state,
                .layout = vk_shadow_pipeline_layout,
                .renderPass = VK_NULL_HANDLE,
        };

        return vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
                                         nullptr, &pipeline) == VK_SUCCESS;
}

void recordShadowPass(VkCommandBuffer command_buffer, const ShadowMap& map, bool draw,
                      float bias_constant, float bias_slope) {
        const VkImageSubresourceRange range = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
        };

        const VkImageMemoryBarrier to_attachment = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = map.image,
                .subresourceRange = range,
        };
        vkCmdPipelineBarrier(command_buffer,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_attachment);

        const VkRenderingAttachmentInfo depth_attachment = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = map.view,
                .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE, // потом читаем в основном проходе
                .clearValue = { .depthStencil = { 1.0f, 0 } },
        };

        const VkRenderingInfo rendering_info = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { .offset = { 0, 0 }, .extent = { map.size, map.size } },
                .layerCount = 1,
                .pDepthAttachment = &depth_attachment,
        };

        vkCmdBeginRendering(command_buffer, &rendering_info);

        if (draw) {
                const VkViewport viewport = {
                        .x = 0.0f,
                        .y = 0.0f,
                        .width = static_cast<float>(map.size),
                        .height = static_cast<float>(map.size),
                        .minDepth = 0.0f,
                        .maxDepth = 1.0f,
                };
                const VkRect2D scissor = { .offset = { 0, 0 }, .extent = { map.size, map.size } };

                vkCmdSetViewport(command_buffer, 0, 1, &viewport);
                vkCmdSetScissor(command_buffer, 0, 1, &scissor);
                vkCmdSetDepthBias(command_buffer, bias_constant, 0.0f, bias_slope);

                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  shadow_cull_front ? vk_shadow_pipeline_front_cull
                                                    : vk_shadow_pipeline_back_cull);

                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        vk_shadow_pipeline_layout, 0, 1, &map.pass_set, 0, nullptr);

                const VkDeviceSize vertex_buffer_offset = 0;
                vkCmdBindVertexBuffers(command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
                vkCmdBindIndexBuffer(command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

                for (int i = 0; i < object_count; i++) {
                        const MeshRange& mesh = mesh_ranges[objects[i].geometry];

                        const uint32_t dynamic_offset = static_cast<uint32_t>(i) * model_uniform_stride;
                        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                vk_shadow_pipeline_layout, 1, 1,
                                                &vk_material_sets[0], 1, &dynamic_offset);

                        vkCmdDrawIndexed(command_buffer, mesh.index_count, 1, mesh.first_index, 0, 0);
                }
        }

        vkCmdEndRendering(command_buffer);

        const VkImageMemoryBarrier to_shader_read = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = map.image,
                .subresourceRange = range,
        };
        vkCmdPipelineBarrier(command_buffer,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_shader_read);
}

}

static bool initializeInternal() {
        createDefaultScene();
        generateMeshes();

        vk_vertex_shader = loadShaderModule("./shaders/shader.vert.spv");
        vk_fragment_shader = loadShaderModule("./shaders/shader.frag.spv");
        vk_marker_vertex_shader = loadShaderModule("./shaders/marker.vert.spv");
        vk_marker_fragment_shader = loadShaderModule("./shaders/marker.frag.spv");
        vk_shadow_vertex_shader = loadShaderModule("./shaders/shadow.vert.spv");
        if (!vk_vertex_shader || !vk_fragment_shader ||
            !vk_marker_vertex_shader || !vk_marker_fragment_shader || !vk_shadow_vertex_shader) {
                std::cerr << "Failed to load shaders\n";
                return false;
        }

        const VkDescriptorSetLayoutBinding scene_bindings[] = {
                {
                        .binding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                {
                        .binding = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                {
                        .binding = 2,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                { 
                        .binding = 3,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                { 
                        .binding = 4,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
        };

        const VkDescriptorSetLayoutCreateInfo scene_set_layout = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = sizeof(scene_bindings) / sizeof(scene_bindings[0]),
                .pBindings = scene_bindings,
        };

        if (vkCreateDescriptorSetLayout(context.device, &scene_set_layout, nullptr,
                                        &vk_scene_set_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create scene descriptor set layout\n";
                return false;
        }

        const VkDescriptorSetLayoutBinding model_bindings[] = {
                {
                        .binding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                {
                        .binding = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                {
                        .binding = 2,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
                {
                        .binding = 3,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                },
        };

        const VkDescriptorSetLayoutCreateInfo model_set_layout = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = sizeof(model_bindings) / sizeof(model_bindings[0]),
                .pBindings = model_bindings,
        };

        if (vkCreateDescriptorSetLayout(context.device, &model_set_layout, nullptr,
                                        &vk_model_set_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create model descriptor set layout\n";
                return false;
        }

        const VkPushConstantRange push_constant_range = {
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .offset = 0,
                .size = sizeof(PushConstants),
        };

        const VkDescriptorSetLayout set_layouts[] = { vk_scene_set_layout, vk_model_set_layout };

        const VkPipelineLayoutCreateInfo pipeline_layout = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
                .pSetLayouts = set_layouts,
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &push_constant_range,
        };

        if (vkCreatePipelineLayout(context.device, &pipeline_layout, nullptr,
                                   &vk_pipeline_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create pipeline layout\n";
                return false;
        }

        // ЛР4: набор дескрипторов теневого прохода (слайд 7) - только матрица света.
        const VkDescriptorSetLayoutBinding shadow_bindings[] = {
                {
                        .binding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
                },
        };

        const VkDescriptorSetLayoutCreateInfo shadow_set_layout_info = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = sizeof(shadow_bindings) / sizeof(shadow_bindings[0]),
                .pBindings = shadow_bindings,
        };

        if (vkCreateDescriptorSetLayout(context.device, &shadow_set_layout_info, nullptr,
                                        &vk_shadow_set_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow descriptor set layout\n";
                return false;
        }

        const VkDescriptorSetLayout shadow_set_layouts[] = { vk_shadow_set_layout, vk_model_set_layout };

        const VkPipelineLayoutCreateInfo shadow_pipeline_layout_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = sizeof(shadow_set_layouts) / sizeof(shadow_set_layouts[0]),
                .pSetLayouts = shadow_set_layouts,
        };

        if (vkCreatePipelineLayout(context.device, &shadow_pipeline_layout_info, nullptr,
                                   &vk_shadow_pipeline_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow pipeline layout\n";
                return false;
        }

        shadow_format = selectShadowFormat();
        if (shadow_format == VK_FORMAT_UNDEFINED) {
                std::cerr << "No suitable depth format for shadow maps\n";
                return false;
        }

        if (!createPipeline(vk_vertex_shader, vk_fragment_shader,
                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_BACK_BIT,
                            mesh_input_layout, vk_pipeline) ||
            !createPipeline(vk_marker_vertex_shader, vk_marker_fragment_shader,
                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE,
                            marker_input_layout, vk_marker_triangle_pipeline) ||
            !createPipeline(vk_marker_vertex_shader, vk_marker_fragment_shader,
                            VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_CULL_MODE_NONE,
                            marker_input_layout, vk_marker_line_pipeline)) {
                std::cerr << "Failed to create graphics pipelines\n";
                return false;
        }

        if (!createShadowPipeline(VK_CULL_MODE_FRONT_BIT, vk_shadow_pipeline_front_cull) ||
            !createShadowPipeline(VK_CULL_MODE_BACK_BIT, vk_shadow_pipeline_back_cull)) {
                std::cerr << "Failed to create shadow pipelines\n";
                return false;
        }

        const VkSamplerCreateInfo shadow_sampler_info = {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = VK_FILTER_LINEAR,
                .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .mipLodBias = 0.0f,
                .anisotropyEnable = VK_FALSE,
                .maxAnisotropy = 1.0f,
                .compareEnable = VK_TRUE,
                .compareOp = VK_COMPARE_OP_LESS,
                .minLod = 0.0f,
                .maxLod = 0.0f,
                .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
                .unnormalizedCoordinates = VK_FALSE,
        };

        if (vkCreateSampler(context.device, &shadow_sampler_info, nullptr,
                            &vk_shadow_sampler) != VK_SUCCESS) {
                std::cerr << "Failed to create shadow sampler\n";
                return false;
        }

        const VkCommandPoolCreateInfo upload_pool_info = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                .queueFamilyIndex = context.graphics_queue_index,
        };

        if (vkCreateCommandPool(context.device, &upload_pool_info, nullptr,
                                &vk_upload_command_pool) != VK_SUCCESS) {
                std::cerr << "Failed to create upload command pool\n";
                return false;
        }

        if (!uploadBufferDeviceLocal(mesh_vertices, sizeof(mesh_vertices),
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                     VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                                     vk_vertex_buffer, vk_vertex_buffer_allocation)) {
                std::cerr << "Failed to upload vertex buffer to VRAM\n";
                return false;
        }

        if (!uploadBufferDeviceLocal(mesh_indices, sizeof(mesh_indices),
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                     VK_ACCESS_INDEX_READ_BIT,
                                     vk_index_buffer, vk_index_buffer_allocation)) {
                std::cerr << "Failed to upload index buffer to VRAM\n";
                return false;
        }

        const VkSamplerCreateInfo sampler_info = {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = VK_FILTER_LINEAR,
                .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                .mipLodBias = 0.0f,
                .anisotropyEnable = VK_FALSE,
                .maxAnisotropy = 1.0f,
                .compareEnable = VK_FALSE,
                .compareOp = VK_COMPARE_OP_NEVER,
                .minLod = 0.0f,
                .maxLod = 1.0f,
                .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                .unnormalizedCoordinates = VK_FALSE,
        };

        if (vkCreateSampler(context.device, &sampler_info, nullptr,
                            &vk_texture_sampler) != VK_SUCCESS) {
                std::cerr << "Failed to create texture sampler\n";
                return false;
        }

        if (!createBlackTexture()) {
                std::cerr << "Failed to create black fallback texture\n";
                return false;
        }

        if (!loadTextureFile("textures/checker.png", "Checkerboard",
                             texture_index_checker) ||
            !loadTextureFile("textures/stone.png", "Volcanic stone",
                             texture_index_stone) ||
            !loadTextureFile("textures/stone_specular.png", "Volcanic stone specular",
                             texture_index_stone_specular) ||
            !loadTextureFile("textures/stone_emissive.png", "Volcanic stone emissive",
                             texture_index_stone_emissive)) {
                std::cerr << "Failed to load textures from filesystem\n";
                return false;
        }

        materials.push_back({ "Checkerboard", texture_index_checker,
                              texture_black, texture_black });
        materials.push_back({ "Volcanic stone", texture_index_stone,
                              texture_index_stone_specular, texture_index_stone_emissive });
        materials.push_back({ "Volcanic stone (matte)", texture_index_stone,
                              texture_black, texture_black });

        material_names.reserve(materials.size());
        for (const Material& material : materials) {
                material_names.push_back(material.name);
        }

        void* mapped = nullptr;

        if (!createBuffer((sizeof(SceneUniforms) + 0xf) & ~0xf, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          vk_scene_buffer, vk_scene_buffer_allocation, &vk_scene_buffer_memory)) {
                std::cerr << "Failed to create scene uniform buffer\n";
                return false;
        }

        VkPhysicalDeviceProperties device_properties = {};
        vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);

        const VkDeviceSize alignment = static_cast<VkDeviceSize>(
                device_properties.limits.minUniformBufferOffsetAlignment);
        model_uniform_stride = static_cast<uint32_t>(
                (sizeof(ModelUniform) + alignment - 1) / alignment * alignment);

        if (!createBuffer(static_cast<VkDeviceSize>(model_uniform_stride) * max_models,
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          vk_model_buffer, vk_model_buffer_allocation, &vk_model_buffer_memory)) {
                std::cerr << "Failed to create dynamic model uniform buffer\n";
                return false;
        }

        if (!createBuffer(sizeof(PointLightGpu) * max_point_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          vk_point_lights_buffer, vk_point_lights_buffer_allocation,
                          &vk_point_lights_buffer_memory)) {
                std::cerr << "Failed to create point lights storage buffer\n";
                return false;
        }

        if (!createBuffer(sizeof(SpotLightGpu) * max_spot_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          vk_spot_lights_buffer, vk_spot_lights_buffer_allocation,
                          &vk_spot_lights_buffer_memory)) {
                std::cerr << "Failed to create spot lights storage buffer\n";
                return false;
        }

        if (!createBuffer(sizeof(MarkerVertex) * max_marker_cube_vertices,
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          vk_marker_cube_buffer, vk_marker_cube_buffer_allocation, &mapped)) {
                std::cerr << "Failed to create marker cube buffer\n";
                return false;
        }
        vk_marker_cube_buffer_memory = static_cast<MarkerVertex*>(mapped);

        if (!createBuffer(sizeof(MarkerVertex) * max_marker_line_vertices,
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          vk_marker_line_buffer, vk_marker_line_buffer_allocation, &mapped)) {
                std::cerr << "Failed to create marker line buffer\n";
                return false;
        }
        vk_marker_line_buffer_memory = static_cast<MarkerVertex*>(mapped);

        const VkDescriptorPoolSize descriptor_pool_sizes[] = {
                {
                        .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .descriptorCount = 1 + 2, // сцена + матрицы двух теневых проходов
                },
                {
                        .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                        .descriptorCount = max_materials,
                },
                {
                        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .descriptorCount = 2,
                },
                {
                        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = 3 * max_materials + 2, // + две карты теней в наборе сцены
                },
        };

        const VkDescriptorPoolCreateInfo descriptor_pool = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .maxSets = 1 + max_materials + 2,
                .poolSizeCount = sizeof(descriptor_pool_sizes) / sizeof(descriptor_pool_sizes[0]),
                .pPoolSizes = descriptor_pool_sizes,
        };

        if (vkCreateDescriptorPool(context.device, &descriptor_pool, nullptr,
                                   &vk_descriptor_pool) != VK_SUCCESS) {
                std::cerr << "Failed to create descriptor pool\n";
                return false;
        }

        const VkDescriptorSetAllocateInfo scene_set_allocate = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = vk_descriptor_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &vk_scene_set_layout,
        };

        if (vkAllocateDescriptorSets(context.device, &scene_set_allocate,
                                     &vk_scene_set) != VK_SUCCESS) {
                std::cerr << "Failed to allocate scene descriptor set\n";
                return false;
        }

        std::vector<VkDescriptorSetLayout> material_set_layouts(materials.size(),
                                                                vk_model_set_layout);
        vk_material_sets.resize(materials.size());

        const VkDescriptorSetAllocateInfo material_sets_allocate = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = vk_descriptor_pool,
                .descriptorSetCount = static_cast<uint32_t>(material_set_layouts.size()),
                .pSetLayouts = material_set_layouts.data(),
        };

        if (vkAllocateDescriptorSets(context.device, &material_sets_allocate,
                                     vk_material_sets.data()) != VK_SUCCESS) {
                std::cerr << "Failed to allocate material descriptor sets\n";
                return false;
        }

        if (!createShadowMap(sun_shadow) || !createShadowMap(spot_shadow)) {
                std::cerr << "Failed to create shadow maps\n";
                return false;
        }

        const VkDescriptorImageInfo sun_shadow_image_info = {
                .sampler = vk_shadow_sampler,
                .imageView = sun_shadow.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };

        const VkDescriptorImageInfo spot_shadow_image_info = {
                .sampler = vk_shadow_sampler,
                .imageView = spot_shadow.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };

        const VkDescriptorBufferInfo scene_buffer_descriptor = {
                .buffer = vk_scene_buffer,
                .offset = 0,
                .range = sizeof(SceneUniforms),
        };

        const VkDescriptorBufferInfo point_lights_descriptor = {
                .buffer = vk_point_lights_buffer,
                .offset = 0,
                .range = sizeof(PointLightGpu) * max_point_lights,
        };

        const VkDescriptorBufferInfo spot_lights_descriptor = {
                .buffer = vk_spot_lights_buffer,
                .offset = 0,
                .range = sizeof(SpotLightGpu) * max_spot_lights,
        };

        std::vector<VkDescriptorBufferInfo> model_buffer_infos(materials.size());
        std::vector<VkDescriptorImageInfo> image_infos;
        std::vector<VkWriteDescriptorSet> descriptor_writes;

        descriptor_writes.reserve(5 + materials.size() * 4);
        image_infos.reserve(materials.size() * 3);

        for (size_t m = 0; m < materials.size(); m++) {
                model_buffer_infos[m] = {
                        .buffer = vk_model_buffer,
                        .offset = 0,
                        .range = sizeof(ModelUniform),
                };

                descriptor_writes.push_back({
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_material_sets[m],
                        .dstBinding = 0,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                        .pBufferInfo = &model_buffer_infos[m],
                });

                const int texture_indices[3] = {
                        materials[m].albedo_texture,
                        materials[m].specular_texture,
                        materials[m].emissive_texture,
                };

                for (int k = 0; k < 3; k++) {
                        const int texture_index = texture_indices[k] < 0
                                ? texture_black
                                : texture_indices[k];

                        image_infos.push_back({
                                .sampler = vk_texture_sampler,
                                .imageView = textures[texture_index].view,
                                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        });

                        descriptor_writes.push_back({
                                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                .dstSet = vk_material_sets[m],
                                .dstBinding = static_cast<uint32_t>(1 + k),
                                .descriptorCount = 1,
                                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                .pImageInfo = &image_infos.back(),
                        });
                }
        }

        const VkWriteDescriptorSet scene_descriptor_writes[] = {
                {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_scene_set,
                        .dstBinding = 0,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .pBufferInfo = &scene_buffer_descriptor,
                },
                {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_scene_set,
                        .dstBinding = 1,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .pBufferInfo = &point_lights_descriptor,
                },
                {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_scene_set,
                        .dstBinding = 2,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .pBufferInfo = &spot_lights_descriptor,
                },
                {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_scene_set,
                        .dstBinding = 3,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = &sun_shadow_image_info,
                },
                {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = vk_scene_set,
                        .dstBinding = 4,
                        .descriptorCount = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = &spot_shadow_image_info,
                },
        };

        descriptor_writes.insert(descriptor_writes.end(), scene_descriptor_writes,
                                 scene_descriptor_writes + sizeof(scene_descriptor_writes) /
                                                           sizeof(scene_descriptor_writes[0]));

        vkUpdateDescriptorSets(context.device,
                               static_cast<uint32_t>(descriptor_writes.size()),
                               descriptor_writes.data(), 0, nullptr);

        return true;
}

bool initialize() {
        bool result = false;
        std::ostringstream error_log;

        std::streambuf* previous_buffer = std::cerr.rdbuf(error_log.rdbuf());

        try {
                result = initializeInternal();
        } catch (const std::exception& exception) {
                error_log << "Unhandled exception: " << exception.what() << '\n';
        }

        std::cerr.rdbuf(previous_buffer);

        if (!result) {
#ifdef _WIN32
                std::string message = error_log.str();
                if (message.empty()) {
                        message = "Unknown initialization error.";
                }
                message += "\n\nHint: if the message above mentions a file (shader or texture),\n"
                           "run the program from the project root folder, where the\n"
                           "shaders/ and textures/ directories are located.";
                showInitializationError(message.c_str());
#endif // _WIN32
        }

        return result;
}

void shutdown() {
        vkQueueWaitIdle(context.graphics_queue);

        vkDestroyPipeline(context.device, vk_shadow_pipeline_back_cull, nullptr);
        vkDestroyPipeline(context.device, vk_shadow_pipeline_front_cull, nullptr);
        vkDestroyPipelineLayout(context.device, vk_shadow_pipeline_layout, nullptr);
        destroyShadowMap(spot_shadow);
        destroyShadowMap(sun_shadow);
        vkDestroySampler(context.device, vk_shadow_sampler, nullptr);
        vkDestroyShaderModule(context.device, vk_shadow_vertex_shader, nullptr);

        vkDestroyPipeline(context.device, vk_marker_line_pipeline, nullptr);
        vkDestroyPipeline(context.device, vk_marker_triangle_pipeline, nullptr);
        vkDestroyPipeline(context.device, vk_pipeline, nullptr);
        vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);

        vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
        vkDestroyDescriptorSetLayout(context.device, vk_shadow_set_layout, nullptr);
        vkDestroyDescriptorSetLayout(context.device, vk_model_set_layout, nullptr);
        vkDestroyDescriptorSetLayout(context.device, vk_scene_set_layout, nullptr);

        vmaDestroyBuffer(context.allocator, vk_marker_line_buffer, vk_marker_line_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_marker_cube_buffer, vk_marker_cube_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_spot_lights_buffer, vk_spot_lights_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_point_lights_buffer, vk_point_lights_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_model_buffer, vk_model_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_scene_buffer, vk_scene_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_index_buffer, vk_index_buffer_allocation);
        vmaDestroyBuffer(context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);

        for (Texture& texture : textures) {
                vkDestroyImageView(context.device, texture.view, nullptr);
                vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        }
        textures.clear();

        vkDestroySampler(context.device, vk_texture_sampler, nullptr);
        vkDestroyCommandPool(context.device, vk_upload_command_pool, nullptr);

        vkDestroyShaderModule(context.device, vk_marker_fragment_shader, nullptr);
        vkDestroyShaderModule(context.device, vk_marker_vertex_shader, nullptr);
        vkDestroyShaderModule(context.device, vk_fragment_shader, nullptr);
        vkDestroyShaderModule(context.device, vk_vertex_shader, nullptr);
}

void update(double time) {
        float delta = (float)(time - previous_time);
        previous_time = time;
        if (delta > 0.1f) {
                delta = 0.1f;
        }

        if (animation_playing) {
                animation_time += delta * animation_speed;
        }

        if (!ImGui::GetIO().WantTextInput) {
                const float yaw = camera_yaw_degrees * to_radians;
                const float pitch = camera_pitch_degrees * to_radians;

                const ico::Vec3 forward = { sinf(yaw) * cosf(pitch), -sinf(pitch), cosf(yaw) * cosf(pitch) };
                const ico::Vec3 right = { cosf(yaw), 0.0f, -sinf(yaw) };

                ico::Vec3 move = { 0.0f, 0.0f, 0.0f };
                if (ImGui::IsKeyDown(ImGuiKey_W)) {
                        move = ico::vadd(move, forward);
                }
                if (ImGui::IsKeyDown(ImGuiKey_S)) {
                        move = ico::vsub(move, forward);
                }
                if (ImGui::IsKeyDown(ImGuiKey_D)) {
                        move = ico::vadd(move, right);
                }
                if (ImGui::IsKeyDown(ImGuiKey_A)) {
                        move = ico::vsub(move, right);
                }

                camera_position[0] += move.x * camera_speed * delta;
                camera_position[1] += move.y * camera_speed * delta;
                camera_position[2] += move.z * camera_speed * delta;
        }

        ImGui::Begin("Lighting");

        ImGui::SeparatorText("Camera (WASD to move)");
        ImGui::SliderFloat3("Camera position", camera_position, -10.0f, 10.0f);
        ImGui::SliderFloat("Yaw (deg)", &camera_yaw_degrees, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch (deg, + = down)", &camera_pitch_degrees, -89.0f, 89.0f);
        ImGui::SliderFloat("FOV (deg)", &fov_degrees, 20.0f, 120.0f);
        ImGui::SliderFloat("Camera speed", &camera_speed, 0.5f, 10.0f);

        ImGui::SeparatorText("Objects");
        if (ImGui::Button("Add pillar") && object_count < max_objects) {
                objects[object_count++] = makePillar(0.0f, 2.0f, 0.8f, 0.8f, 3.0f, 0.0f, 1.0f, 1.0f, 1.0f);
        }
        ImGui::SameLine();
        if (ImGui::Button("Add prop") && object_count < max_objects) {
                objects[object_count++] = makeProp(0, 2, 0.0f, -1.0f, 1.0f);
        }

        static const char* const prop_shape_names[] = { "Cube", "Sphere", "Pyramid" };

        int object_to_remove = -1;
        int pillar_number = 0;
        int prop_number = 0;

        for (int i = 0; i < object_count; i++) {
                SceneObject& object = objects[i];

                char title[48];
                if (object.kind == OBJECT_ICOSAHEDRON) {
                        std::snprintf(title, sizeof(title), "Icosahedron");
                } else if (object.kind == OBJECT_FLOOR) {
                        std::snprintf(title, sizeof(title), "Floor");
                } else if (object.kind == OBJECT_PILLAR) {
                        std::snprintf(title, sizeof(title), "Pillar %d", ++pillar_number);
                } else {
                        std::snprintf(title, sizeof(title), "Prop %d (%s)", ++prop_number,
                                      prop_shape_names[object.geometry - geometry_box]);
                }

                ImGui::PushID(i);
                if (ImGui::TreeNode(title)) {
                        ImGui::Combo("Material", &object.material,
                                     material_names.data(), (int)material_names.size());

                        ImGui::SeparatorText("Transform");

                        if (object.kind == OBJECT_PILLAR) {
                                ImGui::DragFloat("Position X", &object.position[0], 0.05f, -30.0f, 30.0f);
                                ImGui::DragFloat("Position Z", &object.position[2], 0.05f, -30.0f, 30.0f);
                                ImGui::SliderFloat("Width", &object.scale[0], 0.2f, 5.0f);
                                ImGui::SliderFloat("Depth", &object.scale[2], 0.2f, 5.0f);
                                ImGui::SliderFloat("Height", &object.scale[1], 0.3f, 15.0f);
                                ImGui::SliderFloat("Rotation Y (deg)", &object.rotation_degrees[1], -180.0f, 180.0f);
                        } else if (object.kind == OBJECT_PROP) {
                                int shape = object.geometry - geometry_box;
                                if (ImGui::Combo("Shape", &shape, prop_shape_names, 3)) {
                                        object.geometry = geometry_box + shape;
                                        object.uv_mode = shape == 0 ? uv_mode_box : uv_mode_scaled;
                                        object.uv_density = shape == 0 ? 1.0f : 2.0f;
                                }
                                ImGui::Checkbox("Stand on floor", &object.grounded);
                                if (object.grounded) {
                                        ImGui::DragFloat("Position X", &object.position[0], 0.05f, -30.0f, 30.0f);
                                        ImGui::DragFloat("Position Z", &object.position[2], 0.05f, -30.0f, 30.0f);
                                } else {
                                        ImGui::DragFloat3("Position", object.position, 0.05f, -30.0f, 30.0f);
                                }
                                ImGui::SliderFloat3("Rotation (deg)", object.rotation_degrees, -180.0f, 180.0f);
                                ImGui::DragFloat3("Size", object.scale, 0.02f, 0.1f, 10.0f);
                        } else {
                                ImGui::DragFloat3("Position", object.position, 0.05f, -15.0f, 15.0f);
                                ImGui::SliderFloat3("Rotation (deg)", object.rotation_degrees, -180.0f, 180.0f);
                                ImGui::DragFloat3("Scale", object.scale, 0.05f, 0.05f, 40.0f);
                        }

                        if (object.uv_mode != uv_mode_raw) {
                                ImGui::SliderFloat("Texture density", &object.uv_density, 0.1f, 4.0f);
                        }

                        ImGui::SeparatorText("Material tint");
                        ImGui::ColorEdit3("Albedo tint", object.albedo_tint);
                        ImGui::ColorEdit3("Specular tint", object.specular_tint);
                        ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 256.0f);
                        ImGui::SliderFloat("Emissive strength", &object.emissive_strength, 0.0f, 5.0f);

                        if (object.kind == OBJECT_ICOSAHEDRON) {
                                ImGui::SeparatorText("Non-trivial sampling (push constants)");
                                ImGui::Checkbox("Enable effect", &object.nontrivial_sampling);
                                ImGui::SliderFloat("Effect UV scale", &object.effect_scale, 0.5f, 8.0f);
                                ImGui::SliderFloat("Effect mix", &object.effect_mix, 0.0f, 1.0f);
                        }

                        if (object.kind == OBJECT_PILLAR || object.kind == OBJECT_PROP) {
                                if (ImGui::Button("Remove")) {
                                        object_to_remove = i;
                                }
                        }

                        ImGui::TreePop();
                }
                ImGui::PopID();
        }

        if (object_to_remove >= 0) {
                for (int i = object_to_remove; i + 1 < object_count; i++) {
                        objects[i] = objects[i + 1];
                }
                object_count--;
        }

        ImGui::SeparatorText("Animation");
        if (ImGui::Button(animation_playing ? "Pause" : "Play")) {
                animation_playing = !animation_playing;
        }
        ImGui::SameLine();
        if (ImGui::Button("Restart")) {
                animation_time = 0.0f;
        }
        ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 5.0f);
        ImGui::SliderFloat("Orbit radius", &orbit_radius, 0.0f, 2.0f);
        ImGui::SliderFloat("Wave amplitude", &wave_amplitude, 0.0f, 1.5f);
        ImGui::SliderInt("Waves per orbit", &wave_count, 1, 8);
        ImGui::SliderFloat("Spin speed", &spin_speed, 0.0f, 5.0f);

        ImGui::SeparatorText("Ambient light");
        ImGui::ColorEdit3("Ambient color", ambient_color);

        ImGui::SeparatorText("Directional light");
        ImGui::SliderFloat3("Direction", directional_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Dir. color", directional_color);
        ImGui::SliderFloat("Dir. intensity", &directional_intensity, 0.0f, 5.0f);

        ImGui::SeparatorText("Point lights");
        ImGui::PushID("point_lights");
        if (ImGui::Button("Add point light") && point_light_count < max_point_lights) {
                point_lights[point_light_count++] = new_point_light;
        }

        int point_to_remove = -1;
        for (int i = 0; i < point_light_count; i++) {
                char label[32];
                std::snprintf(label, sizeof(label), "Point light %d", i + 1);

                ImGui::PushID(i);
                if (ImGui::TreeNode(label)) {
                        ImGui::DragFloat3("Position", point_lights[i].position, 0.05f);
                        ImGui::ColorEdit3("Color", point_lights[i].color);
                        ImGui::DragFloat("Intensity", &point_lights[i].intensity, 0.1f, 0.0f, 1000.0f);
                        if (ImGui::Button("Remove")) {
                                point_to_remove = i;
                        }
                        ImGui::TreePop();
                }
                ImGui::PopID();
        }
        if (point_to_remove >= 0) {
                for (int i = point_to_remove; i + 1 < point_light_count; i++) {
                        point_lights[i] = point_lights[i + 1];
                }
                point_light_count--;
        }
        ImGui::PopID();

        ImGui::SeparatorText("Spot lights");
        ImGui::PushID("spot_lights");
        if (ImGui::Button("Add spot light") && spot_light_count < max_spot_lights) {
                spot_lights[spot_light_count++] = new_spot_light;
        }

        int spot_to_remove = -1;
        for (int i = 0; i < spot_light_count; i++) {
                char label[32];
                std::snprintf(label, sizeof(label), "Spot light %d", i + 1);

                SpotLightUi& light = spot_lights[i];

                ImGui::PushID(i);
                if (ImGui::TreeNode(label)) {
                        ImGui::DragFloat3("Position", light.position, 0.05f);
                        ImGui::DragFloat3("Direction", light.direction, 0.01f);
                        ImGui::ColorEdit3("Color", light.color);
                        ImGui::DragFloat("Intensity", &light.intensity, 0.1f, 0.0f, 1000.0f);
                        ImGui::SliderFloat("Inner angle (deg)", &light.inner_degrees, 0.0f, 85.0f);
                        ImGui::SliderFloat("Outer angle (deg)", &light.outer_degrees, 1.0f, 85.0f);
                        if (light.inner_degrees > light.outer_degrees) {
                                light.inner_degrees = light.outer_degrees;
                        }
                        if (ImGui::Button("Remove")) {
                                spot_to_remove = i;
                        }
                        ImGui::TreePop();
                }
                ImGui::PopID();
        }
        if (spot_to_remove >= 0) {
                for (int i = spot_to_remove; i + 1 < spot_light_count; i++) {
                        spot_lights[i] = spot_lights[i + 1];
                }
                spot_light_count--;
        }
        ImGui::PopID();

        ImGui::SeparatorText("Shadows");
        ImGui::Checkbox("Sun shadow", &sun_shadow_enabled);
        ImGui::SliderFloat("Sun shadow area (half-size)", &sun_shadow_half_size, 2.0f, 40.0f);
        ImGui::DragFloat3("Sun shadow center", sun_shadow_center, 0.05f);
        ImGui::SliderFloat("Sun distance", &sun_shadow_distance, 5.0f, 60.0f);
        ImGui::SliderFloat("Sun depth bias (constant)", &sun_bias_constant, 0.0f, 20.0f);
        ImGui::SliderFloat("Sun depth bias (slope)", &sun_bias_slope, 0.0f, 10.0f);
        ImGui::Checkbox("Show sun shadow volume", &show_sun_volume);

        {
                char preview[32];
                if (activeSpotShadow() < 0) {
                        std::snprintf(preview, sizeof(preview), "Off");
                } else {
                        std::snprintf(preview, sizeof(preview), "Spot light %d", spot_shadow_light + 1);
                }

                if (ImGui::BeginCombo("Spot shadow caster", preview)) {
                        if (ImGui::Selectable("Off", spot_shadow_light < 0)) {
                                spot_shadow_light = -1;
                        }
                        for (int i = 0; i < spot_light_count; i++) {
                                char label[32];
                                std::snprintf(label, sizeof(label), "Spot light %d", i + 1);
                                if (ImGui::Selectable(label, spot_shadow_light == i)) {
                                        spot_shadow_light = i;
                                }
                        }
                        ImGui::EndCombo();
                }
        }
        ImGui::SliderFloat("Spot depth bias (constant)", &spot_bias_constant, 0.0f, 20.0f);
        ImGui::SliderFloat("Spot depth bias (slope)", &spot_bias_slope, 0.0f, 10.0f);

        ImGui::Checkbox("Cull front faces in shadow pass", &shadow_cull_front);
        ImGui::Checkbox("Soft edges (PCF 3x3)", &shadow_pcf);

        ImGui::SeparatorText("Visualization");
        ImGui::Checkbox("Show light markers", &show_light_markers);

        ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
        if (fd.command_buffer == VK_NULL_HANDLE) {
                return;
        }

        updateShadowMatrices();
        uploadScene();
        uploadLights();
        uploadObjects();
        buildMarkers();

        vkResetCommandBuffer(fd.command_buffer, 0);

        const VkCommandBufferBeginInfo command_buffer_begin = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);


        recordShadowPass(fd.command_buffer, sun_shadow, sun_shadow_enabled,
                         sun_bias_constant, sun_bias_slope);
        recordShadowPass(fd.command_buffer, spot_shadow, activeSpotShadow() >= 0,
                         spot_bias_constant, spot_bias_slope);

        const VkClearValue clear_values[] = {
                { .color = { .float32 = { 0.1f, 0.1f, 0.1f, 1.0f } } },
                { .depthStencil = { 1.0f, 0 } },
        };

        const VkRenderPassBeginInfo render_pass_begin = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = context.render_pass,
                .framebuffer = fd.framebuffer,
                .renderArea = { .extent = context.swapchain_extent },
                .clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
                .pClearValues = clear_values,
        };

        vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

        const VkViewport viewport = {
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(context.swapchain_extent.width),
                .height = static_cast<float>(context.swapchain_extent.height),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
        };

        const VkRect2D scissor = { .extent = context.swapchain_extent };

        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                vk_pipeline_layout, 0, 1, &vk_scene_set, 0, nullptr);

        const VkDeviceSize vertex_buffer_offset = 0;
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
        vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

        for (int i = 0; i < object_count; i++) {
                const SceneObject& object = objects[i];
                const MeshRange& mesh = mesh_ranges[object.geometry];

                const uint32_t dynamic_offset = static_cast<uint32_t>(i) * model_uniform_stride;
                vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        vk_pipeline_layout, 1, 1,
                                        &vk_material_sets[object.material], 1, &dynamic_offset);

                PushConstants push = {};
                push.flags = object.nontrivial_sampling ? 1u : 0u;
                push.time = animation_time;
                push.effect_scale = object.effect_scale;
                push.effect_mix = object.effect_mix;
                vkCmdPushConstants(fd.command_buffer, vk_pipeline_layout,
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(PushConstants), &push);

                vkCmdDrawIndexed(fd.command_buffer, mesh.index_count, 1, mesh.first_index, 0, 0);
        }

        if (marker_cube_vertices_used > 0) {
                vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_marker_triangle_pipeline);
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_marker_cube_buffer,
                                       &vertex_buffer_offset);
                vkCmdDraw(fd.command_buffer, marker_cube_vertices_used, 1, 0, 0);
        }

        if (marker_line_vertices_used > 0) {
                vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_marker_line_pipeline);
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_marker_line_buffer,
                                       &vertex_buffer_offset);
                vkCmdDraw(fd.command_buffer, marker_line_vertices_used, 1, 0, 0);
        }

        vkCmdEndRenderPass(fd.command_buffer);

        vkEndCommandBuffer(fd.command_buffer);
}

}
