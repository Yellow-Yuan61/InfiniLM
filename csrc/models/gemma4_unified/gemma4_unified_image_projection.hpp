#pragma once

// Gemma 4 Unified encoder-free image projector (M5).
//
// Namespace: `infinilm::models::gemma4_unified`.
//
// Mirrors HuggingFace transformers 5.22.1 `Gemma4UnifiedVisionEmbedder` and
// `Gemma4UnifiedMultimodalEmbedder` (`models/gemma4_unified/modeling_gemma4_unified.py:752-847`).
// The unified model has NO vision tower and NO pooling/average op inside the
// network: the Python processor already resizes the image, splits it into
// 48x48 (= patch_size * pooling_kernel_size) blocks and flattens each block
// row-major into a 6912-wide vector, together with its (x, y) grid position.
// The device-side pipeline is exactly:
//
//   pixel_values [N, 6912]
//     -> patch_ln1   LayerNorm(6912, eps=1e-5)             (nn.LayerNorm default eps)
//     -> patch_dense Linear(6912 -> mm_embed_dim, bias)
//     -> patch_ln2   LayerNorm(mm_embed_dim, eps=1e-5)
//     -> + factorized 2D position embedding                 (x column table + y column table)
//     -> pos_norm    LayerNorm(mm_embed_dim, eps=1e-5)
//     -> multimodal_embedder:
//          embedding_pre_projection_norm  RMSNorm(mm_embed_dim, eps=vision.rms_norm_eps,
//                                                 with_scale=False -> parameter-free)
//          embedding_projection           Linear(output_proj_dims -> text hidden, bias=False)
//     -> [N, text_hidden_size]
//
// `Gemma4UnifiedImageProjection` accepts only the valid (non-padding) patches.
// HF pads to `max_soft_tokens` and strips the padding rows before scattering
// into the text sequence (`modeling_gemma4_unified.py:912-922`); the processor
// transmits the same rows and `splice_image_embeddings` trims by the host-side
// span length so device-side position lookups never see the (-1, -1) markers.
//
// ======================= Frozen weight naming contract (for M4 / M7) =======================
//
// Internal state_dict key (bound under top-level child `model.embed_vision`)
// == HF in-memory `state_dict()` spelling. The on-disk checkpoint produced by
// `save_pretrained` / referenced by `conversion_mapping.py:292-306` uses the
// `model.vision_embedder.*` / flattened projector spelling shown in the right
// column; the Python remapper and `gemma4_unified_checkpoint.cpp` accept both
// and load them into the single internal key (no duplicate weight).
//
// internal key (== HF in-memory)                                     on-disk HF alias
// --------------------------------------------------------------------------------------------------
// model.embed_vision.patch_ln1.weight                 [6912]         model.vision_embedder.patch_ln1.weight
// model.embed_vision.patch_ln1.bias                   [6912]         model.vision_embedder.patch_ln1.bias
// model.embed_vision.patch_dense.weight   [mm_embed_dim, 6912]       model.vision_embedder.patch_dense.weight
// model.embed_vision.patch_dense.bias     [mm_embed_dim]             model.vision_embedder.patch_dense.bias
// model.embed_vision.patch_ln2.weight     [mm_embed_dim]             model.vision_embedder.patch_ln2.weight
// model.embed_vision.patch_ln2.bias       [mm_embed_dim]             model.vision_embedder.patch_ln2.bias
// model.embed_vision.pos_embedding        [mm_posemb_size, 2, mm_embed_dim]
//                                                                     model.vision_embedder.pos_embedding
// model.embed_vision.pos_norm.weight      [mm_embed_dim]             model.vision_embedder.pos_norm.weight
// model.embed_vision.pos_norm.bias        [mm_embed_dim]             model.vision_embedder.pos_norm.bias
// model.embed_vision.multimodal_embedder.embedding_projection.weight
//                              [text_hidden_size, output_proj_dims]  model.embed_vision.embedding_projection.weight
// --------------------------------------------------------------------------------------------------
//
// * `multimodal_embedder.embedding_pre_projection_norm` has `with_scale=False` in HF and
//   therefore no checkpoint key; its constant-ones weight is a non-checkpoint buffer.
// * Parameter-free members (`axis_one_` int64 constant, ones buffers) are NOT in state_dict.
// * `model.embed_audio.embedding_projection.weight` is M6's key: bound by
//   `Gemma4UnifiedAudioProjection` (child `model.embed_audio`), which composes this
//   `Gemma4UnifiedMultimodalEmbedder` with the audio config; it is a real mapped weight.
// * Path constants: model_patch = patch_size * pooling_kernel_size = 48,
//   patch_dim = model_patch^2 * 3 = 6912 (vision_config.model_patch_size**2 * 3).
// ====================================================================================================

#include "../../config/model_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/dtype.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace infinilm::runtime {
class Runtime;
}

namespace infinilm::engine::distributed {
struct RankInfo;
}

namespace infinilm::nn {
class Linear;
}

namespace infinilm::layers {
class LayerNorm;
class RMSNorm;
} // namespace infinilm::layers

namespace infinilm::models::gemma4_unified {

/// HF `Gemma4UnifiedMultimodalEmbedder`: parameter-free RMSNorm (`with_scale=False`)
/// followed by a bias-free projection into the text hidden space.
///
/// Vision (M5) and audio (M6) both use this module. For vision:
///   multimodal_hidden_size = vision_config.output_proj_dims, eps = vision_config.rms_norm_eps.
/// For audio (M6): multimodal_hidden_size = audio_config.audio_embed_dim,
///   eps = audio_config.rms_norm_eps.
/// Only the projection weight is a checkpoint weight (`embedding_projection.weight`);
/// the RMSNorm ones buffer is a non-checkpoint construction-time constant.
class Gemma4UnifiedMultimodalEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedMultimodalEmbedder(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        size_t multimodal_hidden_size,
        size_t text_hidden_size,
        double rms_norm_eps,
        infinilm::runtime::DataType dtype);

    /// inputs_embeds: [*, multimodal_hidden_size] on the worker device in the model dtype.
    /// Returns RMSNorm(inputs_embeds) @ embedding_projection.weight^T, shape [*, text_hidden_size].
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs_embeds) const;

    size_t multimodal_hidden_size() const { return multimodal_hidden_size_; }
    size_t text_hidden_size() const { return text_hidden_size_; }

private:
    std::shared_ptr<infinilm::nn::Linear> embedding_projection_;
    /// Constant-ones RMSNorm weight (`with_scale=False` in HF has no parameter).
    infinilm::runtime::Tensor pre_projection_norm_weight_;
    size_t multimodal_hidden_size_{0};
    size_t text_hidden_size_{0};
    double rms_norm_eps_{1e-6};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    infinilm::runtime::Device device_;
};

/// Gemma 4 Unified image projection (HF `Gemma4UnifiedVisionEmbedder`).
///
/// Bound by the top-level model under child key `"model.embed_vision"`, so its
/// `state_dict()` keys match the frozen table in the file header.
class Gemma4UnifiedImageProjection : public infinilm::weights::ModelWeights {
public:
    /// Validates runtime/resources/config and creates every weight (all replicated on
    /// each TP rank; no tensor parallelism inside the image projector, matching HF).
    Gemma4UnifiedImageProjection(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const Gemma4UnifiedConfig &config,
        const infinilm::engine::distributed::RankInfo &rank_info);

    /// pixel_values:      [N, patch_dim] on the worker device, model dtype (processor already
    ///                    rescaled to [0, 1], resized, merged into 48x48 patches).
    /// image_position_ids: [N, 2] int64 on the worker device; column 0 = x (column index
    ///                    in the merged patch grid), column 1 = y (row index); every entry
    ///                    must be >= 0 (valid patches only, see `splice_image_embeddings`).
    /// Returns [N, text_hidden_size] in the model dtype, all computation on the device.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values,
        const infinilm::runtime::Tensor &image_position_ids) const;

    size_t patch_dim() const { return patch_dim_; }
    size_t mm_embed_dim() const { return mm_embed_dim_; }
    size_t mm_posemb_size() const { return mm_posemb_size_; }
    size_t text_hidden_size() const { return text_hidden_size_; }

private:
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::nn::Linear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    /// `model.embed_vision.pos_embedding`: [mm_posemb_size, 2, mm_embed_dim].
    infinilm::weights::Weight pos_embedding_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;
    std::shared_ptr<Gemma4UnifiedMultimodalEmbedder> multimodal_embedder_;
    /// Device int64 constant 1 (non-checkpoint) turning `2*y` into `2*y + 1`, the axis-1
    /// row offset in the flattened `[mm_posemb_size * 2, mm_embed_dim]` pos table.
    infinilm::runtime::Tensor axis_one_;
    size_t patch_dim_{0};
    size_t mm_embed_dim_{0};
    size_t mm_posemb_size_{0};
    size_t text_hidden_size_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    infinilm::runtime::Device device_;
    /// Non-owning worker-owned Runtime lifetime, checked on every forward.
    infinilm::runtime::Runtime *construction_owner_{nullptr};
};

/// Splices image features into the already-embedded (and embed-scaled) text sequence,
/// mirroring HF `Gemma4UnifiedModel.forward` `masked_scatter` (`modeling_gemma4_unified.py:1018-1039`).
///
/// * `inputs_embeds`: [1, S, text_hidden_size] on the worker device; modified in place by
///   writing each image's features into the contiguous `[start, end)` token span using
///   `copy_into` (no `Cat`).
/// * `pixel_values`: per-image patches [>= N_i, patch_dim] (HF-padded `[max_soft_tokens, 6912]`
///   or already trimmed); only the first `N_i` rows are used, where `N_i = end - start`.
/// * `image_position_ids`: per-image (x, y) positions [>= N_i, 2] int64; first `N_i` rows used.
/// * `visual_token_ranges`: host metadata, flat `[start_0, end_0, start_1, end_1, ...]` in the
///   packed compute sequence (from `InfinilmModel::Input::visual_token_ranges`).
/// * `image_req_ids`: optional host per-image request ids validated for count only.
void splice_image_embeddings(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const std::vector<infinilm::runtime::Tensor> &pixel_values,
    const std::vector<infinilm::runtime::Tensor> &image_position_ids,
    const std::vector<size_t> &visual_token_ranges,
    const Gemma4UnifiedImageProjection &projection,
    const std::optional<std::vector<size_t>> &image_req_ids);

} // namespace infinilm::models::gemma4_unified
