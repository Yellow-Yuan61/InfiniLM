#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_ops.hpp"

#include "../../config/model_config.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../utils.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

/// HF `nn.LayerNorm(patch_dim)` / `nn.LayerNorm(mm_embed_dim)` without an explicit eps
/// use PyTorch's default `eps=1e-5` (`modeling_gemma4_unified.py:769-776`). This differs
/// from the RMSNorm eps (`vision_config.rms_norm_eps = 1e-6`), so keep them separate.
constexpr double kLayerNormEps = 1e-5;

constexpr size_t kMaxSize = std::numeric_limits<Size>::max();

/// Reads the floating model dtype from the shared ModelConfig without mutating it
/// (same precedence as the text/attention modules: top-level, then nested text_config).
DataType resolve_model_dtype(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    const auto find_dtype = [](const nlohmann::json &object) -> std::string {
        if (!object.is_object()) {
            return {};
        }
        for (const char *key : {"dtype", "torch_dtype"}) {
            const auto it = object.find(key);
            if (it != object.end() && it->is_string() && !it->get<std::string>().empty()) {
                return it->get<std::string>();
            }
        }
        return {};
    };
    std::string dtype_name = find_dtype(root);
    if (dtype_name.empty() && root.is_object()) {
        const auto text_it = root.find("text_config");
        if (text_it != root.end()) {
            dtype_name = find_dtype(*text_it);
        }
    }
    if (dtype_name.empty()) {
        throw std::runtime_error("gemma4_unified image projection: no dtype or torch_dtype found in config");
    }
    const DataType dtype = ::parse_dtype(dtype_name);
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified image projection requires a floating model dtype");
    }
    return dtype;
}

bool is_floating_model_dtype(DataType dtype) {
    return dtype == DataType::kFloat32 || dtype == DataType::kFloat16 || dtype == DataType::kBFloat16;
}

/// Uploads host bytes into an already-allocated device tensor. Used only for
/// construction-time constants (parameter-free RMSNorm ones weight, int64 index offset).
void upload_host_buffer(Runtime &runtime, const Tensor &destination, void *host_data) {
    if (!destination) {
        throw std::invalid_argument("gemma4_unified image projection upload requires an allocated destination");
    }
    if (destination->numel() == 0) {
        return;
    }
    const Device cpu_device(Device::Type::kCpu, 0);
    const Tensor host = Tensor::from_blob(host_data, destination->shape(), destination->dtype(), cpu_device);
    try {
        destination->copy_from(runtime, host);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        const auto failure = std::current_exception();
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        std::rethrow_exception(failure);
    }
}

/// Allocates a device tensor filled with a construction-time constant.
Tensor make_filled_tensor(Runtime &runtime, const Shape &shape, const DataType &dtype, float value) {
    size_t numel = 1;
    for (const Size dim : shape) {
        if (dim != 0 && numel > kMaxSize / dim) {
            throw std::length_error("gemma4_unified image projection constant tensor size overflows");
        }
        numel *= dim;
    }
    Tensor result = Tensor::empty(runtime, shape, dtype);
    if (numel == 0) {
        return result;
    }
    if (dtype == DataType::kFloat32) {
        std::vector<float> host(numel, value);
        upload_host_buffer(runtime, result, host.data());
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> host(numel, ::utils::cast<bf16_t, float>(value));
        upload_host_buffer(runtime, result, host.data());
    } else if (dtype == DataType::kFloat16) {
        std::vector<fp16_t> host(numel, ::utils::cast<fp16_t, float>(value));
        upload_host_buffer(runtime, result, host.data());
    } else {
        throw std::invalid_argument("gemma4_unified image projection constants require a floating dtype");
    }
    return result;
}

/// Device int64 constant `[1]` (same pattern as M3's `last_token_shift_`).
Tensor make_int64_constant(Runtime &runtime, int64_t value) {
    Tensor destination = Tensor::empty(runtime, {1}, DataType::kInt64);
    const Device host_device(Device::Type::kCpu, 0);
    const Tensor host = Tensor::from_blob(&value, {1}, DataType::kInt64, host_device);
    try {
        destination->copy_from(runtime, host);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        const auto failure = std::current_exception();
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        std::rethrow_exception(failure);
    }
    return destination;
}

} // namespace

// ---------------------------------------------------------------------------
// Gemma4UnifiedMultimodalEmbedder
// ---------------------------------------------------------------------------

Gemma4UnifiedMultimodalEmbedder::Gemma4UnifiedMultimodalEmbedder(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t multimodal_hidden_size,
    size_t text_hidden_size,
    double rms_norm_eps,
    infinilm::runtime::DataType dtype)
    : multimodal_hidden_size_(multimodal_hidden_size),
      text_hidden_size_(text_hidden_size),
      rms_norm_eps_(rms_norm_eps),
      dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified multimodal embedder construction requires eager Runtime");
    }
    if (!model_config) {
        throw std::invalid_argument("gemma4_unified multimodal embedder requires model_config");
    }
    if (multimodal_hidden_size_ == 0 || text_hidden_size_ == 0) {
        throw std::invalid_argument("gemma4_unified multimodal embedder dimensions must be positive");
    }
    if (!std::isfinite(rms_norm_eps_) || rms_norm_eps_ <= 0.0) {
        throw std::invalid_argument("gemma4_unified multimodal embedder rms_norm_eps must be finite and positive");
    }
    if (!is_floating_model_dtype(dtype_)) {
        throw std::invalid_argument("gemma4_unified multimodal embedder requires a floating dtype");
    }
    device_ = runtime.device();
    try {
        // HF `embedding_projection = nn.Linear(output_proj_dims, text_hidden_size, bias=False)`.
        embedding_projection_ = this->bind_child(
            "embedding_projection",
            std::make_shared<infinilm::nn::Linear>(
                runtime, multimodal_hidden_size_, text_hidden_size_, /*bias=*/false, dtype_));
        // HF `embedding_pre_projection_norm = Gemma4UnifiedRMSNorm(dim, eps, with_scale=False)`
        // has no parameter; a constant-ones weight keeps the existing RmsNorm op unchanged.
        pre_projection_norm_weight_ = make_filled_tensor(runtime, {multimodal_hidden_size_}, dtype_, 1.0f);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4UnifiedMultimodalEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds) const {
    runtime.assertOwnerThread();
    if (!inputs_embeds || inputs_embeds->device() != runtime.device()
        || runtime.device() != device_) {
        throw std::invalid_argument(
            "gemma4_unified multimodal embedder requires inputs_embeds on the runtime device");
    }
    if (inputs_embeds->ndim() == 0
        || inputs_embeds->size(inputs_embeds->ndim() - 1) != multimodal_hidden_size_) {
        throw std::invalid_argument("gemma4_unified multimodal embedder input last dimension mismatch");
    }
    if (inputs_embeds->dtype() != dtype_) {
        throw std::invalid_argument(
            "gemma4_unified multimodal embedder input dtype must match the projection weight dtype");
    }
    if (!embedding_projection_) {
        throw std::logic_error("gemma4_unified multimodal embedder is missing embedding_projection");
    }
    // HF: embs_normed = embedding_pre_projection_norm(inputs_embeds);
    //     return embedding_projection(embs_normed)
    // with the parameter-free RMSNorm evaluated in float32 internally.
    Tensor normed = Tensor::empty(runtime, inputs_embeds->shape(), inputs_embeds->dtype());
    execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        inputs_embeds, pre_projection_norm_weight_, static_cast<float>(rms_norm_eps_), normed);
    INFINILM_TRACE_OP(RMSNorm, normed);
    Tensor projection_input = normed;
    return embedding_projection_->forward(runtime, projection_input);
}

// ---------------------------------------------------------------------------
// Gemma4UnifiedImageProjection
// ---------------------------------------------------------------------------

Gemma4UnifiedImageProjection::Gemma4UnifiedImageProjection(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    const infinilm::engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified image projection construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Gemma4UnifiedImageProjection construction resources");
    }
    if (model_config->get_quant_scheme() != infinilm::quantization::QuantScheme::NONE) {
        throw std::runtime_error("gemma4_unified image projection supports dense (unquantized) weights only");
    }
    const size_t patch_size = config.vision.patch_size;
    const size_t pooling = config.vision.pooling_kernel_size;
    if (patch_size == 0 || pooling == 0 || patch_size > kMaxSize / pooling) {
        throw std::invalid_argument("gemma4_unified image projection requires positive patch/pooling sizes");
    }
    const size_t model_patch = patch_size * pooling; // 48 for the official config
    if (model_patch > kMaxSize / model_patch) {
        throw std::invalid_argument("gemma4_unified image projection model patch size overflows");
    }
    const size_t model_patch_pixels = model_patch * model_patch;
    if (model_patch_pixels > kMaxSize / 3) {
        throw std::invalid_argument("gemma4_unified image projection patch dimension overflows");
    }
    patch_dim_ = model_patch_pixels * 3; // 48*48*3 = 6912
    mm_embed_dim_ = config.vision.mm_embed_dim;
    mm_posemb_size_ = config.vision.mm_posemb_size;
    text_hidden_size_ = config.hidden_size;
    if (mm_embed_dim_ == 0 || mm_posemb_size_ == 0 || text_hidden_size_ == 0
        || config.vision.output_proj_dims == 0) {
        throw std::invalid_argument("gemma4_unified image projection requires positive config dimensions");
    }
    dtype_ = resolve_model_dtype(*model_config);
    device_ = runtime.device();
    construction_owner_ = &runtime;
    try {
        patch_ln1_ = this->bind_child(
            "patch_ln1",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, patch_dim_, kLayerNormEps, dtype_));
        patch_dense_ = this->bind_child(
            "patch_dense",
            std::make_shared<infinilm::nn::Linear>(
                runtime, patch_dim_, mm_embed_dim_, /*bias=*/true, dtype_));
        patch_ln2_ = this->bind_child(
            "patch_ln2",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, mm_embed_dim_, kLayerNormEps, dtype_));
        // HF `pos_embedding = nn.Parameter(torch.zeros(mm_posemb_size, 2, mm_embed_dim))`.
        pos_embedding_ = infinilm::weights::Weight(runtime, {mm_posemb_size_, 2, mm_embed_dim_}, dtype_);
        this->bind_weight("pos_embedding", pos_embedding_);
        pos_norm_ = this->bind_child(
            "pos_norm",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, mm_embed_dim_, kLayerNormEps, dtype_));
        // HF `multimodal_embedder = Gemma4UnifiedMultimodalEmbedder(vision_config, text_config)`.
        multimodal_embedder_ = this->bind_child(
            "multimodal_embedder",
            std::make_shared<Gemma4UnifiedMultimodalEmbedder>(
                runtime, model_config, config.vision.output_proj_dims, text_hidden_size_,
                config.vision.rms_norm_eps, dtype_));
        axis_one_ = make_int64_constant(runtime, 1);
        if (runtime.device().type() != Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4UnifiedImageProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &image_position_ids) const {
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified image projection Runtime differs from construction owner");
    }
    if (!pixel_values || !image_position_ids) {
        throw std::invalid_argument("gemma4_unified image projection requires pixel_values and image_position_ids");
    }
    if (runtime.device() != device_ || pixel_values->device() != runtime.device()
        || image_position_ids->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified image projection requires tensors on the runtime device");
    }
    if (pixel_values->ndim() != 2 || pixel_values->size(1) != patch_dim_) {
        throw std::invalid_argument(
            "gemma4_unified image projection expects pixel_values of shape [num_patches, patch_dim]");
    }
    const size_t num_patches = pixel_values->size(0);
    if (num_patches == 0) {
        throw std::invalid_argument("gemma4_unified image projection requires at least one patch");
    }
    if (pixel_values->dtype() != dtype_) {
        throw std::invalid_argument(
            "gemma4_unified image projection pixel_values dtype must match the model dtype");
    }
    if (image_position_ids->ndim() != 2 || image_position_ids->size(0) != num_patches
        || image_position_ids->size(1) != 2) {
        throw std::invalid_argument(
            "gemma4_unified image projection expects image_position_ids of shape [num_patches, 2]");
    }
    if (image_position_ids->dtype() != DataType::kInt64) {
        throw std::invalid_argument("gemma4_unified image projection image_position_ids must be int64");
    }
    if (!patch_ln1_ || !patch_dense_ || !patch_ln2_ || !pos_norm_ || !multimodal_embedder_ || !pos_embedding_) {
        throw std::logic_error("gemma4_unified image projection is not initialized");
    }

    // 1) Patch embedding: LN1 -> Dense -> LN2 (HF `Gemma4UnifiedVisionEmbedder.forward:793-798`).
    //    Pixel values are already cast to the dense weight dtype by the processor, matching
    //    HF `pixel_values.to(self.patch_dense.weight.dtype)`.
    Tensor hidden_states = patch_ln1_->forward(runtime, pixel_values);
    hidden_states = patch_dense_->forward(runtime, hidden_states);
    hidden_states = patch_ln2_->forward(runtime, hidden_states);

    // 2) Factorized 2D positional embedding (HF `:800-806`):
    //      clamped = image_position_ids.clamp(min=0)
    //      valid   = (image_position_ids != -1)          (per axis)
    //      pos_embs = (pos_embedding[clamped, axes] * valid).sum(axis=-2)
    //      hidden_states = hidden_states + pos_embs
    //    `pos_embedding` is [mm_posemb_size, 2, mm_embed_dim]; viewed as the contiguous
    //    table [2 * mm_posemb_size, mm_embed_dim] its row index is `pos * 2 + axis`, so
    //    axis 0 rows are `2 * x` and axis 1 rows are `2 * y + 1`.
    //    Only valid patches are passed here (no (-1, -1) padding rows), so `clamp`/`valid`
    //    become no-ops and the two axis lookups are summed directly. `2 * pos` uses an
    //    integer Add (x + x) instead of a scalar Mul, which is floating-only in InfiniOps.
    const Tensor pos_table = pos_embedding_.tensor()->view({2 * mm_posemb_size_, mm_embed_dim_});
    const Tensor positions = image_position_ids->contiguous(runtime);
    const Tensor x_column = positions->narrow({{1, 0, 1}});
    const Tensor y_column = positions->narrow({{1, 1, 1}});
    const auto device = runtime.device().type();

    Tensor x_twice = Tensor::empty(runtime, {num_patches, 1}, DataType::kInt64);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), x_column, x_column, x_twice);
    INFINILM_TRACE_OP(Add, x_twice);

    Tensor y_twice = Tensor::empty(runtime, {num_patches, 1}, DataType::kInt64);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), y_column, y_column, y_twice);
    INFINILM_TRACE_OP(Add, y_twice);

    Tensor y_index = Tensor::empty(runtime, {num_patches, 1}, DataType::kInt64);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), y_twice, axis_one_, y_index);
    INFINILM_TRACE_OP(Add, y_index);

    Tensor x_embedding = Tensor::empty(runtime, {num_patches, 1, mm_embed_dim_}, dtype_);
    execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(device), x_twice, pos_table, x_embedding);
    INFINILM_TRACE_OP(Embedding, x_embedding);

    Tensor y_embedding = Tensor::empty(runtime, {num_patches, 1, mm_embed_dim_}, dtype_);
    execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(device), y_index, pos_table, y_embedding);
    INFINILM_TRACE_OP(Embedding, y_embedding);

    Tensor position_embedding = Tensor::empty(runtime, {num_patches, 1, mm_embed_dim_}, dtype_);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device),
        x_embedding, y_embedding, position_embedding);
    INFINILM_TRACE_OP(Add, position_embedding);

    Tensor with_positions = Tensor::empty(runtime, {num_patches, mm_embed_dim_}, dtype_);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device),
        hidden_states, position_embedding->view({num_patches, mm_embed_dim_}), with_positions);
    INFINILM_TRACE_OP(Add, with_positions);

    // 3) Position LayerNorm -> shared multimodal embedder (RMSNorm -> Linear) (HF `:806-809`).
    Tensor normalized = pos_norm_->forward(runtime, with_positions);
    return multimodal_embedder_->forward(runtime, normalized);
}

// ---------------------------------------------------------------------------
// Sequence splice
// ---------------------------------------------------------------------------

void splice_image_embeddings(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const std::vector<infinilm::runtime::Tensor> &pixel_values,
    const std::vector<infinilm::runtime::Tensor> &image_position_ids,
    const std::vector<size_t> &visual_token_ranges,
    const Gemma4UnifiedImageProjection &projection,
    const std::optional<std::vector<size_t>> &image_req_ids) {
    runtime.assertOwnerThread();
    if (!inputs_embeds || inputs_embeds->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified image splice requires inputs_embeds on the runtime device");
    }
    if (inputs_embeds->ndim() != 3 || inputs_embeds->size(0) != 1) {
        throw std::invalid_argument(
            "gemma4_unified image splice expects inputs_embeds of shape [1, seq, hidden_size]");
    }
    if (inputs_embeds->size(2) != projection.text_hidden_size()) {
        throw std::invalid_argument("gemma4_unified image splice hidden dimension mismatch");
    }
    if (pixel_values.empty()) {
        throw std::invalid_argument("gemma4_unified image splice requires at least one image");
    }
    if (pixel_values.size() != image_position_ids.size()) {
        throw std::invalid_argument(
            "gemma4_unified image splice requires one image_position_ids entry per pixel_values entry");
    }
    if (image_req_ids.has_value() && image_req_ids->size() != pixel_values.size()) {
        throw std::invalid_argument("gemma4_unified image splice image_req_ids count must match pixel_values");
    }
    if (visual_token_ranges.size() != 2 * pixel_values.size()) {
        throw std::invalid_argument(
            "gemma4_unified image splice visual_token_ranges must hold [start, end) per image");
    }
    if (projection.text_hidden_size() == 0) {
        throw std::logic_error("gemma4_unified image splice requires an initialized image projection");
    }
    const size_t seq_len = inputs_embeds->size(1);
    for (size_t image_idx = 0; image_idx < pixel_values.size(); ++image_idx) {
        const size_t start = visual_token_ranges[2 * image_idx];
        const size_t end = visual_token_ranges[2 * image_idx + 1];
        if (start >= end || end > seq_len) {
            throw std::invalid_argument(
                "gemma4_unified image splice visual token range is invalid for the input sequence");
        }
        const size_t span = end - start;
        const Tensor &pixel = pixel_values[image_idx];
        const Tensor &positions = image_position_ids[image_idx];
        if (!pixel || !positions) {
            throw std::invalid_argument("gemma4_unified image splice received an empty image tensor");
        }
        if (pixel->ndim() != 2 || pixel->size(1) != projection.patch_dim()
            || pixel->size(0) < span) {
            throw std::invalid_argument(
                "gemma4_unified image splice pixel_values entry must be [>= span, patch_dim]");
        }
        if (positions->ndim() != 2 || positions->size(1) != 2 || positions->size(0) < span) {
            throw std::invalid_argument(
                "gemma4_unified image splice image_position_ids entry must be [>= span, 2]");
        }
        // HF strips the padding rows (`non_pad_mask`, `modeling_gemma4_unified.py:912-922`);
        // the processor pads at the tail, so the first `span` rows are the valid patches.
        const Tensor valid_pixels = span == pixel->size(0) ? pixel : pixel->narrow({{0, 0, span}});
        const Tensor valid_positions = span == positions->size(0)
                                         ? positions
                                         : positions->narrow({{0, 0, span}});
        Tensor features = projection.forward(runtime, valid_pixels, valid_positions);
        if (features->ndim() != 2 || features->size(0) != span
            || features->size(1) != projection.text_hidden_size()) {
            throw std::logic_error("gemma4_unified image splice produced unexpected feature shape");
        }
        // Write the [span, hidden] features into the [1, S, hidden] embedding sequence.
        copy_into(runtime, inputs_embeds, features->view({1, span, projection.text_hidden_size()}),
                  start, /*dim=*/1);
    }
}

} // namespace infinilm::models::gemma4_unified
