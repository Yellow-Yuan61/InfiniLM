#pragma once

// Gemma 4 Unified encoder-free audio projector (M6).
//
// Namespace: `infinilm::models::gemma4_unified`.
//
// Mirrors HuggingFace transformers 5.22.1 `Gemma4UnifiedMultimodalEmbedder`
// instantiated for the audio config (`models/gemma4_unified/modeling_gemma4_unified.py:817-847,
// 891-895, 1138-1162`). The unified model has NO audio tower and NO mel front-end:
// the Python processor decodes/resamples audio to 16 kHz, cuts it into fixed frames
// of `audio_samples_per_token` samples (tail zero-padded) and the device side runs
// exactly the shared multimodal embedder:
//
//   audio_frames [T, audio_embed_dim]   (each row = one 640-sample waveform frame)
//     -> embedding_pre_projection_norm  RMSNorm(audio_embed_dim, eps=audio.rms_norm_eps,
//                                               with_scale=False -> parameter-free)
//     -> embedding_projection           Linear(audio_embed_dim -> text hidden, bias=False)
//     -> [T, text_hidden_size]
//
// There is no extra norm/linear before the shared embedder in HF 5.22.1: the
// `Gemma4UnifiedMultimodalEmbedder.forward` above is the complete audio projection.
//
// ======================= Frozen weight naming contract (for M4 / M7) =======================
//
// Internal state_dict key (bound under top-level child `model.embed_audio`)
// == HF in-memory `state_dict()` spelling == on-disk HF checkpoint spelling (single spelling;
// no alias):
//
// internal / on-disk key                                  shape
// --------------------------------------------------------------------------------------------------
// model.embed_audio.embedding_projection.weight          [text_hidden_size, audio_embed_dim]
//                                                         (default [3840, 640])
// --------------------------------------------------------------------------------------------------
//
// * `embedding_pre_projection_norm` has `with_scale=False` in HF and therefore no checkpoint
//   key; its constant-ones weight is a non-checkpoint buffer owned by the shared embedder.
// * `audio_config.output_proj_dims == audio_config.hidden_size == audio_config.audio_embed_dim`
//   (640) in HF (`Gemma4UnifiedAudioConfig` aliases all three to `audio_embed_dim`), and
//   `audio_samples_per_token` is a Python-side property of the same value. The C++ projector
//   consumes already-framed rows and therefore keys only on `audio_embed_dim` (its last
//   dimension); the Python processor frames at `audio_samples_per_token` and rejects an
//   explicit config mismatch (`audio_samples_per_token != audio_embed_dim`).
// * Padding frames / batch padding are stripped by the Python processor (HF `input_features_mask`,
//   `modeling_gemma4_unified.py:1070-1073`); device code only receives valid frames.
// ====================================================================================================

#include "../../config/model_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "runtime/dtype.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::runtime {
class Runtime;
}

namespace infinilm::engine::distributed {
struct RankInfo;
}

namespace infinilm::models::gemma4_unified {

/// HF `Gemma4UnifiedMultimodalEmbedder(audio_config, text_config)`, bound by the
/// top-level model as child `"model.embed_audio"` (its sole weight key is
/// `model.embed_audio.embedding_projection.weight`).
///
/// Reuses the shared `Gemma4UnifiedMultimodalEmbedder` implementation (M5) by
/// inheritance so its `embedding_projection` child is rooted directly at this module
/// and the state_dict key matches HF without a second copy of the embedder logic.
class Gemma4UnifiedAudioProjection : public Gemma4UnifiedMultimodalEmbedder {
public:
    /// Validates runtime/resources/config and creates the projection weight (replicated on
    /// each TP rank; no tensor parallelism inside the audio projector, matching HF).
    Gemma4UnifiedAudioProjection(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const Gemma4UnifiedConfig &config,
        const infinilm::engine::distributed::RankInfo &rank_info);

    /// audio_frames: [T, audio_embed_dim] on the worker device in the model dtype;
    /// each row is one waveform frame of `audio_samples_per_token` samples (already
    /// decoded/resampled/framed/zero-padded by the Python processor).
    /// Returns [T, text_hidden_size] in the model dtype, all computation on the device.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &audio_frames) const;

    size_t audio_embed_dim() const { return multimodal_hidden_size(); }
};

/// Splices audio features into the already-embedded (and embed-scaled) text sequence,
/// mirroring HF `Gemma4UnifiedModel.forward` `masked_scatter` (`modeling_gemma4_unified.py:1064-1083`).
///
/// * `inputs_embeds`: [1, S, text_hidden_size] on the worker device; modified in place by
///   writing each audio segment's features into the contiguous `[start, end)` token span
///   using `copy_into` (no `Cat`).
/// * `audio_values`: per-audio waveform frames [>= T_i, audio_embed_dim]; only the first
///   `T_i` rows are used, where `T_i = end - start` (HF strips padded frames by mask).
/// * `audio_token_ranges`: host metadata, flat `[start_0, end_0, start_1, end_1, ...]` in the
///   packed compute sequence (the audio tail of `InfinilmModel::Input::visual_token_ranges`;
///   image spans come first, see `gemma4_unified_text.cpp`).
void splice_audio_embeddings(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const std::vector<infinilm::runtime::Tensor> &audio_values,
    const std::vector<size_t> &audio_token_ranges,
    const Gemma4UnifiedAudioProjection &projection);

} // namespace infinilm::models::gemma4_unified
