#pragma once

// Gemma 4 Unified text backbone, tied LM head and device-side logit softcapping (M3).
//
// Namespace: `infinilm::models::gemma4_unified`.
//
// ======================= Frozen parameter naming contract (for M4) =======================
//
// This mirrors HuggingFace transformers 5.22.1 `Gemma4UnifiedForConditionalGeneration`
// (`models/gemma4_unified/modeling_gemma4_unified.py`): the top-level weights are under
// `model.language_model.*`, and the tied LM head is `lm_head.weight`.
//
// Top-level `state_dict()` layout produced by `Gemma4UnifiedForConditionalGeneration`:
//   child "model.language_model" -> Gemma4UnifiedTextModel
//   child "lm_head"              -> Gemma4UnifiedTiedLmHead (derived alias, NOT a second
//                                   allocation: `weight` shares the same Tensor storage
//                                   as `model.language_model.embed_tokens.weight`)
//
// HF checkpoint key (Gemma4UnifiedForConditionalGeneration)              internal C++ key
// -------------------------------------------------------------------------------------------------
// model.language_model.embed_tokens.weight                               same (Embedding "weight")
// model.language_model.layers.{i}.layer_scalar                           same (decoder layer local
//                                                                         weight, shape [1],
//                                                                         model dtype; persistent
//                                                                         buffer in HF state_dict)
// model.language_model.layers.{i}.input_layernorm.weight                 same
// model.language_model.layers.{i}.post_attention_layernorm.weight        same
// model.language_model.layers.{i}.pre_feedforward_layernorm.weight       same
// model.language_model.layers.{i}.post_feedforward_layernorm.weight      same
// model.language_model.layers.{i}.self_attn.<M2 keys>                    same (see
//                                                                         gemma4_unified_attention.hpp:
//                                                                         q_norm.weight,
//                                                                         k_norm.weight,
//                                                                         o_proj.weight,
//                                                                         q_proj/k_proj/v_proj
//                                                                         .weight; .bias iff
//                                                                         attention_bias; no
//                                                                         v_proj.* on full layers)
// model.language_model.layers.{i}.mlp.gate_proj.weight                   same
// model.language_model.layers.{i}.mlp.up_proj.weight                     same
// model.language_model.layers.{i}.mlp.down_proj.weight                   same
// model.language_model.norm.weight                                       same
// lm_head.weight                                                         same (derived alias of
//                                                                         model.language_model.
//                                                                         embed_tokens.weight;
//                                                                         checkpoint_required=false,
//                                                                         load only the embedding once)
//
// Notes for M4:
//   * The official text checkpoint has no rotary_emb.* keys (`inv_freq` buffers are
//     persistent=False in HF) and no embedding-scale key (`embed_scale` buffer is
//     persistent=False; value = sqrt(hidden_size) applied on device in forward).
//   * `layer_scalar` and every projection/weight are `checkpoint_required=true`;
//     `lm_head.weight` alone is `checkpoint_required=false` (tied alias).
//   * `model.embed_vision.*` (M5) is bound by the image projector
//     (`gemma4_unified_image_projection.hpp`); `model.embed_audio.*` (M6) is bound by the
//     audio projector (`gemma4_unified_audio_projection.hpp`, child `model.embed_audio`);
//     its single weight `model.embed_audio.embedding_projection.weight` is a real mapped
//     weight since M6.
//   * `gemma4` family PLE/encoder keys are skipped by M4's whitelist (not part of this module).
// =======================================================================================

#include "../../cache/kv_cache.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/device.hpp"
#include "runtime/dtype.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::runtime {
class Runtime;
}

namespace infinilm::models::gemma4_unified {

/// M5 image projector (declared here only to keep the text forward signature readable).
class Gemma4UnifiedImageProjection;

/// M6 audio projector (declared here only to keep the text forward signature readable).
class Gemma4UnifiedAudioProjection;

/// GeGLU MLP of one decoder layer:
///   down_proj(gelu_pytorch_tanh(gate_proj(x)) * up_proj(x))
/// (HF `Gemma4UnifiedTextMLP.forward`; three separate projections, no fused gate-up split,
/// no biases). `geglu_into` implements `Gelu("tanh")` + `Mul` on the worker device.
class Gemma4UnifiedMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedMLP(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const Gemma4UnifiedConfig &config,
        const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

/// Tied language-model head: computes logits with a `Gemm` against the shared embedding
/// weight (`weight = embed_tokens.weight`, shape [vocab_size, hidden_size]) without
/// allocating a second weight tensor. Bound at the top level as child `"lm_head"`
/// (`lm_head.weight`, derived/non-required) so the key name matches HF.
class Gemma4UnifiedTiedLmHead : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTiedLmHead(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &tied_embedding_weight);

    /// `hidden_states`: [*, hidden_size] -> logits [*, vocab_size] in the same dtype.
    /// No softcap here; softcapping is applied by `Gemma4UnifiedTextModel::logits_from_hidden`.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

    const infinilm::runtime::Tensor &weight() const { return weight_; }

private:
    infinilm::runtime::Tensor weight_;
    infinilm::runtime::Device device_;
    size_t hidden_size_{0};
    size_t vocab_size_{0};
};

/// One Gemma 4 Unified text decoder layer in exact HF order:
///   residual = x
///   x = input_layernorm(x)
///   x = self_attn(x)                        (M2 Gemma4UnifiedAttention)
///   x = post_attention_layernorm(x)
///   x = residual + x
///   residual = x
///   x = pre_feedforward_layernorm(x)
///   x = mlp(x)                              (GeGLU)
///   x = post_feedforward_layernorm(x)
///   x = residual + x
///   x = x * layer_scalar                    ([1] buffer; all calculations on device)
class Gemma4UnifiedDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedDecoderLayer(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const Gemma4UnifiedConfig &config,
        size_t layer_idx,
        const engine::distributed::RankInfo &rank_info,
        ::infinilm::backends::AttentionBackend attention_backend,
        std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    size_t layer_idx() const { return layer_idx_; }

private:
    std::shared_ptr<Gemma4UnifiedAttention> self_attn_;
    std::shared_ptr<Gemma4UnifiedMLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    /// Non-parameter HF buffer `layer_scalar` (shape [1]); loaded from checkpoint.
    infinilm::weights::Weight layer_scalar_;
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    infinilm::runtime::Device device_;
    /// Non-owning worker-owned Runtime lifetime, checked on every forward.
    infinilm::runtime::Runtime *construction_owner_{nullptr};
};

/// Gemma 4 Unified text model: token embedding (scaled by sqrt(hidden_size)) ->
/// `num_hidden_layers` decoder layers -> final RMSNorm -> tied LM head -> logit softcap.
///
/// The top-level `Gemma4UnifiedForConditionalGeneration` owns this module under the child
/// name `"model.language_model"` (HF-compatible state_dict prefix) and also binds its
/// `lm_head()` as top-level child `"lm_head"` (HF `lm_head.weight`, tied alias).
///
/// Weight naming follows the frozen table in the file header.
///
/// `forward(input, forward_context)` reads `input.input_ids`, `input.position_ids` and
/// (for packed prefill last-token gathering) `input.input_offsets` from `InfinilmModel::Input`.
/// Past/total sequence lengths and cache metadata are consumed by the M2 attention layers
/// through `forward_context.attn_metadata` / `forward_context.kv_cache_vec`.
class Gemma4UnifiedTextModel : public infinilm::weights::ModelWeights {
public:
    /// `max_rope_positions` sizes the shared host-computed RoPE tables (bounded constant,
    /// never derived from `max_position_embeddings`). The default is 8192; static cache
    /// lengths larger than the table are rejected in `reset_cache` instead of reading OOB.
    Gemma4UnifiedTextModel(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const Gemma4UnifiedConfig &config,
        const engine::distributed::RankInfo &rank_info,
        ::infinilm::backends::AttentionBackend attention_backend,
        size_t max_rope_positions = kDefaultGemma4RopeTablePositions);

    /// Full text forward: returns logits [B, S, vocab_size] (or [1, num_requests,
    /// vocab_size] when packed-prefill last-token gathering applies), after lm_head and
    /// device-side softcap. `InfinilmModel::Output.hidden_states` is left null by the
    /// caller (HF returns hidden_states only on request; default is None).
    ///
    /// M5/M6 multimodal extension: when `input.pixel_values` and/or `input.image_grid_thw`
    /// (audio frames, see below) is present and non-empty, the projectors owned by the
    /// top-level model project the valid patches/frames on the worker device and the splice
    /// helpers overwrite the `[start, end)` token spans listed in `input.visual_token_ranges`
    /// before the decoder layers run (HF `Gemma4UnifiedModel.forward` masked scatter).
    /// Shared-field convention for `input.visual_token_ranges`: image spans first
    /// (`2 * pixel_values->size()` entries), then audio spans (`2 * image_grid_thw->size()`
    /// entries); the total length must equal `2 * (num_images + num_audios)`. With no
    /// images/audio the call is identical to the M3 text-only path and both projectors may
    /// be null.
    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context,
        const Gemma4UnifiedImageProjection *image_projection = nullptr,
        const Gemma4UnifiedAudioProjection *audio_projection = nullptr) const;

    /// Embedding lookup scaled by sqrt(hidden_size) on device (HF
    /// `Gemma4UnifiedTextScaledWordEmbedding`). Shape [*, hidden_size]; used by `forward`
    /// and available to later multimodal modules that splice placeholder embeddings.
    infinilm::runtime::Tensor embed_input_ids(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids) const;

    /// Runs the decoder layers and the final RMSNorm on already-scaled embeddings
    /// `[B, S, hidden_size]`; returns the normalized hidden states. No lm_head/softcap.
    infinilm::runtime::Tensor forward_hidden(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    /// Tied LM head + device-side softcap. `hidden_states` is [*, hidden_size].
    infinilm::runtime::Tensor logits_from_hidden(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

    /// M2 heterogeneous KV allocation for all 48 layers:
    ///   * STATIC_ATTN: all layers get one uniform static `cache_len` (explicit
    ///     `StaticKVCacheConfig::max_cache_len`, else 8192) so the worker's cross-layer
    ///     static cache layout checks pass (c1); window semantics remain in each sliding
    ///     layer's `AttentionLayer(window_size={sliding_window - 1, 0})`. Implemented by
    ///     passing a uniform-length config view to M2's `allocate_kv_cache_tensors`.
    ///   * PAGED_ATTN / FLASH_ATTN: forwarded to M2's `allocate_kv_cache_tensors`.
    /// M2's per-layer layouts (`{2, ...}` K/V slots, per-layer head_dim 256/512) are unchanged.
    void reset_cache(
        const cache::CacheConfig *cache_config,
        infinilm::global_state::ForwardContext &forward_context,
        ::infinilm::backends::AttentionBackend attention_backend,
        const engine::distributed::RankInfo &rank_info);

    /// Tied LM head module (bound by the top-level model as child `"lm_head"`).
    std::shared_ptr<Gemma4UnifiedTiedLmHead> lm_head() const { return lm_head_; }
    size_t num_hidden_layers() const { return num_hidden_layers_; }
    size_t hidden_size() const { return hidden_size_; }
    const std::shared_ptr<const Gemma4UnifiedRopeCache> &rope_cache() const { return rope_cache_; }

private:
    /// Model-owned copy of the flattened config (read-only after construction).
    Gemma4UnifiedConfig config_;
    /// Shared model configuration (read-only; used for dtype/KV allocation).
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4UnifiedDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    /// Shared tied head (bound at the top level as `lm_head`, not duplicated in storage).
    std::shared_ptr<Gemma4UnifiedTiedLmHead> lm_head_;
    std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache_;
    /// Construct-time constant int32 {-1} used by packed-prefill last-token gathering.
    /// Non-checkpoint member (not in state_dict).
    infinilm::runtime::Tensor last_token_shift_;
    infinilm::runtime::Device device_;
    /// Non-owning worker-owned Runtime lifetime, checked on every forward.
    infinilm::runtime::Runtime *construction_owner_{nullptr};
    size_t hidden_size_{0};
    size_t num_hidden_layers_{0};
    double rms_norm_eps_{1e-6};
    double embed_scale_{1.0};
    double final_logit_softcapping_{30.0};
};

} // namespace infinilm::models::gemma4_unified
