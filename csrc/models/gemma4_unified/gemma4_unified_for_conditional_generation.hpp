#pragma once

// Gemma 4 12B Unified (`model_type = "gemma4_unified"`): encoder-free
// multimodal conditional generation model.
//
// M1: configuration parsing and registration skeleton.
// M2: attention layer and heterogeneous KV allocation (`gemma4_unified_attention.*`).
// M3 (this module): text backbone wiring.
// M4: checkpoint whitelist contract and post-load validation
//     (`gemma4_unified_checkpoint.cpp`; M5 turned the 10 vision keys into real weights and
//     M6 turns the audio key into a real weight, so the skip table is now empty).
// M5 (this module): encoder-free image projector (`Gemma4UnifiedImageProjection`, bound as
//     child `model.embed_vision`) and image splice into the text embedding sequence
//     (`pixel_values` + `tgt_sizes` image position ids + `visual_token_ranges`).
// M6 (this module): encoder-free audio projector (`Gemma4UnifiedAudioProjection`, bound as
//     child `model.embed_audio`, reusing the shared `Gemma4UnifiedMultimodalEmbedder`)
//     and audio splice (`image_grid_thw` = per-audio waveform frames, `visual_token_ranges`
//     = image spans followed by audio spans).
//  * The single complete constructor builds the 48-layer text model
//    (`Gemma4UnifiedTextModel`) and binds it under the HF-compatible child key
//    `model.language_model`; the tied LM head (sharing `embed_tokens.weight`
//    storage) is bound at top level as `lm_head` so state_dict keys match
//    `Gemma4UnifiedForConditionalGeneration` in transformers 5.22.1.
//  * `forward` delegates to the text model (embedding -> 48 layers -> final
//    RMSNorm -> tied lm_head -> device-side softcap(30)) and returns
//    `Output{logits, hidden_states}` with `hidden_states` left empty (HF returns
//    hidden states only on request; default is None).
//  * `reset_cache` stores the cache config and forwards to the text model's
//    per-layer KV allocation (`forward_context.kv_cache_vec`).
//  * `supports_kv_only_prepare()` returns true: all request state touched by
//    prepare lives in the ordinary ForwardContext KV caches (needed for static
//    finite-window prefill metadata).
//
// Registration uses the standard `INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL`
// macro in the .cpp file; no shared factory or registry file is modified.

#include "../../layers/moe/ep/ep_config.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_text.hpp"

#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedForConditionalGeneration : public infinilm::InfinilmModel {
public:
    /// Sole complete constructor; matches the `CausalLmRegistrar`
    /// `std::is_constructible_v` static assertion in models_registry.hpp.
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    /// Allocates the 48-layer heterogeneous KV cache through the text model
    /// (M2 `allocate_kv_cache_tensors`; STATIC uses a uniform cache length).
    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) override;

    /// All request state lives in ForwardContext KV caches; required for static
    /// finite-window prefill metadata (`static_prefill_host`).
    bool supports_kv_only_prepare() const override { return true; }

    /// M4 post-load checkpoint contract check (see `gemma4_unified_checkpoint.cpp`).
    /// Runs the existing child post-load hooks through `InfinilmModel`, then asserts
    /// that the bound weight keys equal the whitelist contract for this config
    /// (required keys bound, no key outside the whitelist, tied `lm_head.weight`
    /// remains the only non-required derived key). Reached from
    /// `load_model_state_dict_by_file` -> `InferEngine::process_weights_after_loading()`.
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime,
                                       bool pre_transpose) override;

    /// Parsed, validated configuration; read-only for consumers (M2/M3/M5/M6).
    const Gemma4UnifiedConfig &config() const {
        return config_;
    }

    /// Text backbone (embedding + 48 decoder layers + final norm + tied head).
    const std::shared_ptr<Gemma4UnifiedTextModel> &language_model() const {
        return language_model_;
    }

    /// Image projector (M5), bound as child `model.embed_vision` (HF `Gemma4UnifiedVisionEmbedder`).
    const std::shared_ptr<Gemma4UnifiedImageProjection> &embed_vision() const {
        return embed_vision_;
    }

    /// Audio projector (M6), bound as child `model.embed_audio` (HF
    /// `Gemma4UnifiedMultimodalEmbedder(audio_config, text_config)`).
    const std::shared_ptr<Gemma4UnifiedAudioProjection> &embed_audio() const {
        return embed_audio_;
    }

private:
    Gemma4UnifiedConfig config_;
    std::shared_ptr<Gemma4UnifiedTextModel> language_model_;
    /// HF `model.embed_vision`: encoder-free image projector (M5). Replicated on every rank.
    std::shared_ptr<Gemma4UnifiedImageProjection> embed_vision_;
    /// HF `model.embed_audio`: encoder-free audio projector (M6). Replicated on every rank.
    std::shared_ptr<Gemma4UnifiedAudioProjection> embed_audio_;
    /// Tied LM head; bound as top-level child `lm_head` (same module as
    /// `language_model_->lm_head()`, no duplicate weight allocation).
    std::shared_ptr<Gemma4UnifiedTiedLmHead> lm_head_;
};

/// Validates a key list against the gemma4_unified checkpoint whitelist contract
/// (`gemma4_unified_checkpoint.cpp`). `checkpoint_keys` are raw HF checkpoint names or
/// internal state_dict names. The 10 image-projector keys accept both the internal
/// (HF in-memory) `model.embed_vision.*` spelling and the on-disk `model.vision_embedder.*`
/// / flattened-projector spellings (two spellings of the same weight in one key list are
/// rejected as duplicates). The audio-projector key
/// `model.embed_audio.embedding_projection.weight` (M6) is a required real mapped weight
/// with a single spelling. The skip table is empty since M6, so `require_skipped_keys` is
/// retained only for signature compatibility and has no effect. Throws on duplicate,
/// missing required, or unexpected keys.
void validate_checkpoint_keys(const std::vector<std::string> &checkpoint_keys,
                              const Gemma4UnifiedConfig &config,
                              bool attention_bias,
                              bool require_skipped_keys);

/// Validates `model_type` and the flattened configuration, then returns the
/// shared ModelConfig unchanged.
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
