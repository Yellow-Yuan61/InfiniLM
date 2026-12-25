#pragma once

// Configuration for `model_type = "gemma4_unified"` (Gemma 4 12B Unified,
// encoder-free multimodal variant).
//
// The HuggingFace `config.json` nests three independent sections under
// `text_config`, `vision_config` and `audio_config`. `Gemma4UnifiedConfig`
// flattens them into model-owned C++ structs so downstream modules (attention,
// text backbone, image/audio projections) only read typed fields.
//
// Two constraints are deliberately encoded here:
//  * The shared `infinilm::config::ModelConfig` is never mutated or extended.
//    Both RoPE parameter sets stay in separate members (`sliding_rope` and
//    `full_rope`) and must never be collapsed into one theta/partial factor.
//  * `max_position_embeddings = 262144` is parsed and stored as metadata only.
//    Nothing in this module or its consumers may derive KV cache, workspace or
//    table sizes from it (KV sizing belongs to the attention/KV module).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::config {
class ModelConfig;
}

namespace infinilm::models::gemma4_unified {

/// Per-layer attention kind selected by `text_config.layer_types`.
enum class Gemma4LayerType : uint8_t {
    /// "sliding_attention": head_dim=256, num_key_value_heads=8, window=1024.
    kSlidingAttention = 0,
    /// "full_attention": global_head_dim=512, num_global_key_value_heads=1, K==V.
    kFullAttention = 1,
};

/// `rope_type` of one entry under `text_config.rope_parameters`.
enum class Gemma4RopeType : uint8_t {
    /// "default": full-dimension rotation with the given theta base.
    kDefault = 0,
    /// "proportional": partial rotation sized by `partial_rotary_factor`.
    kProportional = 1,
};

/// One independent RoPE parameter set (one per attention layer kind).
struct Gemma4RopeParameters {
    Gemma4RopeType rope_type = Gemma4RopeType::kDefault;
    double rope_theta = 10000.0;
    double partial_rotary_factor = 1.0;
};

/// Flattened `vision_config` (encoder-free image front-end).
struct Gemma4UnifiedVisionConfig {
    size_t patch_size = 16;
    size_t pooling_kernel_size = 3;
    /// Optional in `vision_config` (HF `to_dict()` omits it); defaults to 280.
    size_t num_soft_tokens = 280;
    size_t mm_embed_dim = 3840;
    size_t output_proj_dims = 3840;
    size_t mm_posemb_size = 1120;
    double rms_norm_eps = 1e-6;
};

/// Flattened `audio_config` (encoder-free audio front-end).
struct Gemma4UnifiedAudioConfig {
    size_t audio_samples_per_token = 640;
    size_t audio_embed_dim = 640;
    double rms_norm_eps = 1e-6;
};

/// Everything the gemma4_unified model reads from `config.json`, flattened.
struct Gemma4UnifiedConfig {
    // ---- identity (top-level) ----
    std::string model_type = "gemma4_unified";

    // ---- text_config ----
    size_t num_hidden_layers = 48;
    size_t hidden_size = 3840;
    size_t num_attention_heads = 16;
    /// KV heads of sliding_attention layers.
    size_t num_key_value_heads = 8;
    /// Q/K/V head width of sliding_attention layers.
    size_t head_dim = 256;
    /// Q/K/V head width of full_attention layers. Sourced from
    /// `text_config.per_layer_config` when present (HF native serialization,
    /// authoritative), otherwise from the legacy top-level `global_head_dim`
    /// key; when both exist they must agree.
    size_t global_head_dim = 512;
    /// KV heads of full_attention layers (K and V share one tensor when
    /// `attention_k_eq_v` is true). Same sourcing rules as `global_head_dim`.
    size_t num_global_key_value_heads = 1;
    bool attention_k_eq_v = true;
    size_t intermediate_size = 15360;
    std::string hidden_activation = "gelu_pytorch_tanh";
    size_t sliding_window = 1024;
    double final_logit_softcapping = 30.0;
    /// Metadata only: never used to size any buffer or cache.
    size_t max_position_embeddings = 262144;
    size_t vocab_size = 262144;
    bool tie_word_embeddings = true;
    double rms_norm_eps = 1e-6;
    /// Kept for later bidirectional-vision work; unused by the causal path.
    std::string use_bidirectional_attention = "vision";

    /// Sliding layers: default RoPE, theta=1e4, full-dimension rotation
    /// (rotary width = head_dim = 256).
    Gemma4RopeParameters sliding_rope{Gemma4RopeType::kDefault, 10000.0, 1.0};
    /// Full layers: proportional RoPE, theta=1e6, partial_rotary_factor=0.25
    /// (rotary width = 0.25 * global_head_dim = 128 of 512).
    Gemma4RopeParameters full_rope{Gemma4RopeType::kProportional, 1000000.0, 0.25};

    /// Exactly `num_hidden_layers` entries.
    std::vector<Gemma4LayerType> layer_types;

    // ---- vision_config ----
    Gemma4UnifiedVisionConfig vision;

    // ---- audio_config ----
    Gemma4UnifiedAudioConfig audio;

    // ---- top-level multimodal special tokens ----
    int64_t image_token_id = 258880;
    int64_t audio_token_id = 258881;
    int64_t eoi_token_id = 258882;
    int64_t eoa_token_index = 258883;
    int64_t boi_token_id = 255999;
    int64_t boa_token_id = 256000;
    int64_t video_token_id = 258884;

    /// Parses and validates a flat config from a shared `ModelConfig`.
    /// Throws `std::invalid_argument` for missing/invalid fields and
    /// `std::runtime_error` when `model_type` is not `gemma4_unified`.
    static Gemma4UnifiedConfig from_model_config(const infinilm::config::ModelConfig &model_config);

    /// Re-checks every invariant; throws `std::invalid_argument` on violation.
    void validate() const;

    /// Returns the attention kind of `layer_idx`; throws `std::out_of_range`
    /// when the index is outside `layer_types`.
    Gemma4LayerType layer_type(size_t layer_idx) const;

    /// Rotary width applied to sliding layers (derived from `head_dim`).
    size_t sliding_rotary_dim() const;

    /// Rotary width applied to full layers (derived from `global_head_dim`).
    size_t full_rotary_dim() const;
};

/// Validates `model_type` and the flattened configuration without mutating the
/// shared `ModelConfig`, then returns it unchanged for registration.
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
