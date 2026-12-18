#include "llama-memory-placement.h"
#include "llama-arch.h"

#include <set>

void llama_memory_record_tensor_role(
        std::vector<llama_memory_tensor_role> & roles, const ggml_tensor * tensor,
        const LLM_TN_IMPL & name, bool duplicated, int32_t n_layer, int32_t n_layer_all,
        const llama_memory_tensor_assignment & assignment) {
    if (!tensor) {
        return;
    }
    auto tensor_kind = name.tensor;
    if (tensor_kind == LLM_TENSOR_TOKEN_EMBD && duplicated) {
        tensor_kind = LLM_TENSOR_OUTPUT;
    }
    const auto layer = llm_tensor_info_for(tensor_kind).layer;
    auto part = LLAMA_MEMORY_MODEL_PART_OTHER;
    int32_t index = -1;
    if (layer == LLM_TENSOR_LAYER_INPUT) {
        part = LLAMA_MEMORY_MODEL_PART_INPUT;
    } else if (layer == LLM_TENSOR_LAYER_OUTPUT) {
        part = LLAMA_MEMORY_MODEL_PART_OUTPUT;
    } else if (name.bid >= 0 && name.bid < n_layer_all) {
        part = name.bid < n_layer ? LLAMA_MEMORY_MODEL_PART_REPEATING : LLAMA_MEMORY_MODEL_PART_MTP;
        index = name.bid;
    }
    roles.push_back({tensor, part, index, assignment});
}

bool llama_memory_visit_tensor_roles(
        const std::vector<llama_memory_tensor_role> & roles,
        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors,
        int32_t n_layer, int32_t n_layer_all, bool trunk_optional, bool mtp_optional,
        const llama_memory_placement_visitor & visitor) {
    bool complete = true;
    std::set<const ggml_tensor *> classified;
    std::set<int32_t> layers;
    for (const auto & role : roles) {
        auto * buffer = llama_memory_tensor_buffer(role.tensor);
        auto assignment = role.assignment;
        if (!buffer) {
            assignment = {};
        } else if (assignment.buffer_type != ggml_backend_buffer_get_type(buffer)) {
            auto * actual = ggml_backend_memory_buffer_device(buffer);
            // Host allocators can fall back to CPU buffers; mmap can wrap CPU memory in a different type.
            const bool cpu_host = assignment.device && actual &&
                ggml_backend_dev_type(assignment.device) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                ggml_backend_dev_type(actual) == GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_buffer_is_host(buffer);
            if (!cpu_host) {
                assignment.device = nullptr;
            }
        }
        visitor({role.part, role.layer, buffer, buffer != nullptr, assignment, role.tensor});
        complete = buffer != nullptr && complete;
        classified.insert(role.tensor);
        if (role.layer >= 0) {
            layers.insert(role.layer);
        }
    }
    for (const auto & tensor : tensors) {
        if (classified.count(tensor.second) == 0) {
            visitor({LLAMA_MEMORY_MODEL_PART_OTHER, -1, llama_memory_tensor_buffer(tensor.second), false, {}, tensor.second});
            complete = false;
        }
    }
    // A standalone MTP head has no trunk roles. A trunk-only file has no MTP roles.
    // Once a group has any roles, keep reporting missing layers within that group.
    const auto mtp_begin = layers.lower_bound(n_layer);
    const int32_t first_layer = trunk_optional && mtp_begin == layers.begin() ? n_layer : 0;
    const int32_t end_layer = mtp_optional && mtp_begin == layers.end() ? n_layer : n_layer_all;
    for (int32_t layer = first_layer; layer < end_layer; ++layer) {
        if (layers.count(layer) == 0) {
            const auto part = layer < n_layer ? LLAMA_MEMORY_MODEL_PART_REPEATING : LLAMA_MEMORY_MODEL_PART_MTP;
            visitor({part, layer, nullptr, false});
            complete = false;
        }
    }
    return complete;
}
