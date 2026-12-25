#include "gemma4_unified_config.hpp"

#include "../../config/model_config.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

const nlohmann::json &require_object(const nlohmann::json &parent, const char *key, const std::string &context) {
    if (!parent.is_object()) {
        throw std::invalid_argument(context + " must be a JSON object");
    }
    const auto it = parent.find(key);
    if (it == parent.end() || it->is_null()) {
        throw std::invalid_argument(context + " is missing required object '" + key + "'");
    }
    if (!it->is_object()) {
        throw std::invalid_argument(context + " key '" + key + "' must be a JSON object");
    }
    return *it;
}

const nlohmann::json &require_field(const nlohmann::json &object, const char *key, const std::string &context) {
    if (!object.is_object()) {
        throw std::invalid_argument(context + " must be a JSON object");
    }
    const auto it = object.find(key);
    if (it == object.end() || it->is_null()) {
        throw std::invalid_argument(context + " is missing required key '" + key + "'");
    }
    return *it;
}

bool read_bool(const nlohmann::json &object, const char *key, const std::string &context) {
    const auto &value = require_field(object, key, context);
    if (!value.is_boolean()) {
        throw std::invalid_argument(context + " key '" + key + "' must be a boolean");
    }
    return value.get<bool>();
}

int64_t read_int64(const nlohmann::json &object, const char *key, const std::string &context) {
    const auto &value = require_field(object, key, context);
    if (!value.is_number_integer()) {
        throw std::invalid_argument(context + " key '" + key + "' must be an integer");
    }
    try {
        return value.get<int64_t>();
    } catch (const nlohmann::json::exception &) {
        throw std::invalid_argument(context + " key '" + key + "' must fit a signed 64-bit integer");
    }
}

int64_t read_optional_int64(const nlohmann::json &object, const char *key, int64_t default_value, const std::string &context) {
    if (!object.contains(key) || object.at(key).is_null()) {
        return default_value;
    }
    return read_int64(object, key, context);
}

size_t read_positive_size(const nlohmann::json &object, const char *key, const std::string &context) {
    const int64_t value = read_int64(object, key, context);
    if (value <= 0) {
        throw std::invalid_argument(context + " key '" + key + "' must be positive");
    }
    return static_cast<size_t>(value);
}

size_t read_optional_positive_size(const nlohmann::json &object, const char *key, size_t default_value, const std::string &context) {
    if (!object.contains(key) || object.at(key).is_null()) {
        return default_value;
    }
    return read_positive_size(object, key, context);
}

double read_double(const nlohmann::json &object, const char *key, const std::string &context) {
    const auto &value = require_field(object, key, context);
    if (!value.is_number()) {
        throw std::invalid_argument(context + " key '" + key + "' must be a number");
    }
    const double result = value.get<double>();
    if (!std::isfinite(result)) {
        throw std::invalid_argument(context + " key '" + key + "' must be finite");
    }
    return result;
}

double read_optional_double(const nlohmann::json &object, const char *key, double default_value, const std::string &context) {
    if (!object.contains(key) || object.at(key).is_null()) {
        return default_value;
    }
    return read_double(object, key, context);
}

std::string read_string(const nlohmann::json &object, const char *key, const std::string &context) {
    const auto &value = require_field(object, key, context);
    if (!value.is_string()) {
        throw std::invalid_argument(context + " key '" + key + "' must be a string");
    }
    return value.get<std::string>();
}

Gemma4LayerType parse_layer_type(const std::string &value, const std::string &context) {
    if (value == "sliding_attention") {
        return Gemma4LayerType::kSlidingAttention;
    }
    if (value == "full_attention") {
        return Gemma4LayerType::kFullAttention;
    }
    throw std::invalid_argument(context + " has unsupported layer_type '" + value + "'");
}

/// Parses a `per_layer_config` key (decimal layer index, leading zeros allowed
/// as produced by HF, e.g. "05") into a layer index in `[0, num_layers)`.
size_t parse_layer_index(const std::string &key, size_t num_layers, const std::string &context) {
    if (key.empty()) {
        throw std::invalid_argument(context + " layer index key must not be empty");
    }
    size_t value = 0;
    for (const char c : key) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument(context + " key '" + key + "' is not a decimal layer index");
        }
        const size_t digit = static_cast<size_t>(c - '0');
        if (value > (std::numeric_limits<size_t>::max() - digit) / 10) {
            throw std::invalid_argument(context + " key '" + key + "' is out of range");
        }
        value = value * 10 + digit;
    }
    if (value >= num_layers) {
        throw std::invalid_argument(context + " key '" + key + "' is outside [0, " + std::to_string(num_layers) + ")");
    }
    return value;
}

/// Uniform full_attention geometry resolved from one `per_layer_config`.
struct FullLayerGeometry {
    bool resolved = false;
    size_t global_head_dim = 0;
    size_t num_global_key_value_heads = 0;
};

/// Resolves the full_attention geometry from `text_config.per_layer_config`.
///
/// HF serializes `global_head_dim` / `num_global_key_value_heads` into
/// `per_layer_config` overrides on every full_attention layer (decimal keys,
/// zero-padded, e.g. "05"). Every key must address a full_attention layer,
/// every full_attention layer must be covered, and all entries must agree on
/// `head_dim` and `num_key_value_heads` because the flattened model config
/// exposes one uniform `global_head_dim` / `num_global_key_value_heads` pair.
FullLayerGeometry read_per_layer_full_geometry(const nlohmann::json &per_layer_config,
                                               const Gemma4UnifiedConfig &config,
                                               const std::string &context) {
    if (!per_layer_config.is_object()) {
        throw std::invalid_argument(context + " must be a JSON object");
    }
    std::vector<bool> covered(config.num_hidden_layers, false);
    FullLayerGeometry geometry;
    for (auto it = per_layer_config.begin(); it != per_layer_config.end(); ++it) {
        const size_t layer_idx = parse_layer_index(it.key(), config.num_hidden_layers, context);
        if (config.layer_types[layer_idx] != Gemma4LayerType::kFullAttention) {
            throw std::invalid_argument(context + " key '" + it.key()
                                        + "' points to a sliding_attention layer; only full_attention layers may be overridden");
        }
        if (covered[layer_idx]) {
            throw std::invalid_argument(context + " contains duplicate entries for layer " + std::to_string(layer_idx));
        }
        covered[layer_idx] = true;
        const nlohmann::json &entry = it.value();
        const std::string entry_context = context + "['" + it.key() + "']";
        if (!entry.is_object()) {
            throw std::invalid_argument(entry_context + " must be a JSON object");
        }
        const size_t layer_head_dim = read_positive_size(entry, "head_dim", entry_context);
        if (layer_head_dim % 2 != 0) {
            throw std::invalid_argument(entry_context + " head_dim must be a positive even number");
        }
        size_t layer_kv_heads = 0;
        if (entry.contains("num_key_value_heads") && !entry.at("num_key_value_heads").is_null()) {
            layer_kv_heads = read_positive_size(entry, "num_key_value_heads", entry_context);
        } else if (config.attention_k_eq_v) {
            // Full layers have no v_proj when attention_k_eq_v is true, so the
            // KV head count must be explicit and never fall back to a default.
            throw std::invalid_argument(entry_context + " must define num_key_value_heads when attention_k_eq_v is true");
        } else {
            layer_kv_heads = config.num_key_value_heads;
        }
        if (config.num_attention_heads % layer_kv_heads != 0) {
            throw std::invalid_argument(entry_context + " num_key_value_heads must divide num_attention_heads");
        }
        if (!geometry.resolved) {
            geometry.resolved = true;
            geometry.global_head_dim = layer_head_dim;
            geometry.num_global_key_value_heads = layer_kv_heads;
        } else if (geometry.global_head_dim != layer_head_dim
                   || geometry.num_global_key_value_heads != layer_kv_heads) {
            throw std::invalid_argument(context + " full_attention layers must agree on head_dim and num_key_value_heads");
        }
    }
    for (size_t layer_idx = 0; layer_idx < config.layer_types.size(); ++layer_idx) {
        if (config.layer_types[layer_idx] == Gemma4LayerType::kFullAttention && !covered[layer_idx]) {
            throw std::invalid_argument(context + " is missing an entry for full_attention layer "
                                        + std::to_string(layer_idx)
                                        + "; every full_attention layer must define head_dim and num_key_value_heads");
        }
    }
    return geometry;
}

Gemma4RopeParameters read_rope_parameters(const nlohmann::json &rope_parameters, const char *scope, const std::string &context) {
    const auto &entry = require_object(rope_parameters, scope, context);
    const std::string scope_context = context + "." + scope;
    Gemma4RopeParameters result;
    const std::string rope_type = read_string(entry, "rope_type", scope_context);
    if (rope_type == "default") {
        result.rope_type = Gemma4RopeType::kDefault;
    } else if (rope_type == "proportional") {
        result.rope_type = Gemma4RopeType::kProportional;
    } else {
        throw std::invalid_argument(scope_context + " has unsupported rope_type '" + rope_type + "'");
    }
    result.rope_theta = read_double(entry, "rope_theta", scope_context);
    if (result.rope_theta <= 0.0) {
        throw std::invalid_argument(scope_context + " rope_theta must be positive");
    }
    if (entry.contains("partial_rotary_factor") && !entry.at("partial_rotary_factor").is_null()) {
        result.partial_rotary_factor = read_double(entry, "partial_rotary_factor", scope_context);
    } else if (result.rope_type == Gemma4RopeType::kProportional) {
        throw std::invalid_argument(scope_context + " proportional RoPE requires partial_rotary_factor");
    } else {
        result.partial_rotary_factor = 1.0;
    }
    if (!std::isfinite(result.partial_rotary_factor)
        || result.partial_rotary_factor <= 0.0
        || result.partial_rotary_factor > 1.0) {
        throw std::invalid_argument(scope_context + " partial_rotary_factor must be in (0, 1]");
    }
    return result;
}

/// Validates a RoPE parameter set and returns its rotation width.
size_t resolve_rotary_dim(size_t head_dim, const Gemma4RopeParameters &rope, const std::string &context) {
    if (!std::isfinite(rope.rope_theta) || rope.rope_theta <= 0.0) {
        throw std::invalid_argument(context + " rope_theta must be finite and positive");
    }
    if (!std::isfinite(rope.partial_rotary_factor)
        || rope.partial_rotary_factor <= 0.0
        || rope.partial_rotary_factor > 1.0) {
        throw std::invalid_argument(context + " partial_rotary_factor must be in (0, 1]");
    }
    if (rope.rope_type == Gemma4RopeType::kDefault) {
        if (rope.partial_rotary_factor != 1.0) {
            throw std::invalid_argument(context + " default RoPE must rotate the full head dimension");
        }
        return head_dim;
    }
    const double scaled = static_cast<double>(head_dim) * rope.partial_rotary_factor;
    if (!std::isfinite(scaled) || scaled < 2.0 || scaled > static_cast<double>(head_dim)) {
        throw std::invalid_argument(context + " rotary dimension is out of range");
    }
    const size_t rounded = static_cast<size_t>(std::llround(scaled));
    if (rounded < 2 || rounded > head_dim || rounded % 2 != 0) {
        throw std::invalid_argument(context + " rotary dimension must be a positive even number not exceeding the head dimension");
    }
    return rounded;
}

} // namespace

Gemma4UnifiedConfig Gemma4UnifiedConfig::from_model_config(const infinilm::config::ModelConfig &model_config) {
    const std::string root_context = "gemma4_unified config";
    const nlohmann::json &root = model_config.get_config_json();
    if (!root.is_object()) {
        throw std::invalid_argument(root_context + " must be a JSON object");
    }

    Gemma4UnifiedConfig config;
    const std::string model_type = read_string(root, "model_type", root_context);
    if (model_type != "gemma4_unified") {
        throw std::runtime_error("infinilm::models::gemma4_unified: model_type is not gemma4_unified");
    }
    config.model_type = model_type;

    // ---- text_config ----
    const std::string text_context = "gemma4_unified text_config";
    const nlohmann::json &text = require_object(root, "text_config", root_context);
    config.num_hidden_layers = read_positive_size(text, "num_hidden_layers", text_context);
    config.hidden_size = read_positive_size(text, "hidden_size", text_context);
    config.num_attention_heads = read_positive_size(text, "num_attention_heads", text_context);
    config.num_key_value_heads = read_positive_size(text, "num_key_value_heads", text_context);
    config.head_dim = read_positive_size(text, "head_dim", text_context);
    config.attention_k_eq_v = read_bool(text, "attention_k_eq_v", text_context);
    config.intermediate_size = read_positive_size(text, "intermediate_size", text_context);
    config.hidden_activation = read_string(text, "hidden_activation", text_context);
    config.sliding_window = read_positive_size(text, "sliding_window", text_context);
    config.final_logit_softcapping = read_double(text, "final_logit_softcapping", text_context);
    // Parsed and retained as metadata only: no buffer, cache or table size is
    // ever derived from max_position_embeddings.
    config.max_position_embeddings = read_positive_size(text, "max_position_embeddings", text_context);
    config.vocab_size = read_positive_size(text, "vocab_size", text_context);
    config.rms_norm_eps = read_double(text, "rms_norm_eps", text_context);
    if (text.contains("use_bidirectional_attention") && !text.at("use_bidirectional_attention").is_null()) {
        config.use_bidirectional_attention = read_string(text, "use_bidirectional_attention", text_context);
    }
    if (text.contains("tie_word_embeddings") && !text.at("tie_word_embeddings").is_null()) {
        config.tie_word_embeddings = read_bool(text, "tie_word_embeddings", text_context);
    } else if (root.contains("tie_word_embeddings") && !root.at("tie_word_embeddings").is_null()) {
        config.tie_word_embeddings = read_bool(root, "tie_word_embeddings", root_context);
    } else {
        throw std::invalid_argument(text_context + " is missing required key 'tie_word_embeddings'");
    }

    const nlohmann::json &layer_types = require_field(text, "layer_types", text_context);
    if (!layer_types.is_array()) {
        throw std::invalid_argument(text_context + " key 'layer_types' must be an array");
    }
    config.layer_types.reserve(layer_types.size());
    for (size_t layer_idx = 0; layer_idx < layer_types.size(); ++layer_idx) {
        const auto &entry = layer_types.at(layer_idx);
        if (!entry.is_string()) {
            throw std::invalid_argument(text_context + " layer_types entries must be strings");
        }
        config.layer_types.push_back(parse_layer_type(
            entry.get<std::string>(),
            text_context + " layer_types[" + std::to_string(layer_idx) + "]"));
    }
    if (config.layer_types.size() != config.num_hidden_layers) {
        throw std::invalid_argument(text_context + " layer_types size must equal num_hidden_layers");
    }

    // ---- full_attention geometry: per_layer_config (authoritative) or legacy top-level keys ----
    // HF `Gemma4UnifiedTextConfig.__post_init__` consumes the `global_head_dim` /
    // `num_global_key_value_heads` constructor kwargs and serializes them as
    // `per_layer_config` overrides on every full_attention layer (zero-padded
    // decimal layer keys such as "05"); its `to_dict()` therefore emits
    // `per_layer_config` and omits both top-level keys. Three input shapes hold:
    //  * per_layer_config present: authoritative for global_head_dim /
    //    num_global_key_value_heads.
    //  * per_layer_config absent/null: legacy Appendix C form, both top-level
    //    keys are required.
    //  * both present: per_layer_config wins (matching HF, which ignores the
    //    top-level kwargs once per_layer_config is supplied); the top-level
    //    values are cross-checked and any mismatch throws instead of silently
    //    overriding the authoritative source.
    const bool has_per_layer_config = text.contains("per_layer_config") && !text.at("per_layer_config").is_null();
    const bool has_global_head_dim = text.contains("global_head_dim") && !text.at("global_head_dim").is_null();
    const bool has_num_global_key_value_heads = text.contains("num_global_key_value_heads")
                                             && !text.at("num_global_key_value_heads").is_null();
    if (has_per_layer_config) {
        const std::string per_layer_context = text_context + ".per_layer_config";
        const FullLayerGeometry geometry = read_per_layer_full_geometry(
            text.at("per_layer_config"), config, per_layer_context);
        if (geometry.resolved) {
            config.global_head_dim = geometry.global_head_dim;
            config.num_global_key_value_heads = geometry.num_global_key_value_heads;
        } else {
            if (!has_global_head_dim || !has_num_global_key_value_heads) {
                throw std::invalid_argument(
                    text_context
                    + " layer_types must contain a full_attention layer when per_layer_config defines no full_attention geometry");
            }
            config.global_head_dim = read_positive_size(text, "global_head_dim", text_context);
            config.num_global_key_value_heads = read_positive_size(text, "num_global_key_value_heads", text_context);
        }
        if (has_global_head_dim) {
            const size_t legacy_global_head_dim = read_positive_size(text, "global_head_dim", text_context);
            if (legacy_global_head_dim != config.global_head_dim) {
                throw std::invalid_argument(text_context + " global_head_dim (" + std::to_string(legacy_global_head_dim)
                                            + ") conflicts with per_layer_config full_attention head_dim ("
                                            + std::to_string(config.global_head_dim) + ")");
            }
        }
        if (has_num_global_key_value_heads) {
            const size_t legacy_num_global_key_value_heads = read_positive_size(
                text, "num_global_key_value_heads", text_context);
            if (legacy_num_global_key_value_heads != config.num_global_key_value_heads) {
                throw std::invalid_argument(text_context + " num_global_key_value_heads ("
                                            + std::to_string(legacy_num_global_key_value_heads)
                                            + ") conflicts with per_layer_config full_attention num_key_value_heads ("
                                            + std::to_string(config.num_global_key_value_heads) + ")");
            }
        }
    } else {
        config.global_head_dim = read_positive_size(text, "global_head_dim", text_context);
        config.num_global_key_value_heads = read_positive_size(text, "num_global_key_value_heads", text_context);
    }

    // Two independent RoPE parameter sets stay in two members: sliding layers
    // ("sliding_attention": default, theta=1e4, full 256-dim) and full layers
    // ("full_attention": proportional, theta=1e6, partial 0.25 of 512-dim).
    const std::string rope_context = text_context + ".rope_parameters";
    const nlohmann::json &rope_parameters = require_object(text, "rope_parameters", text_context);
    config.sliding_rope = read_rope_parameters(rope_parameters, "sliding_attention", rope_context);
    config.full_rope = read_rope_parameters(rope_parameters, "full_attention", rope_context);

    // ---- vision_config ----
    const std::string vision_context = "gemma4_unified vision_config";
    const nlohmann::json &vision = require_object(root, "vision_config", root_context);
    config.vision.patch_size = read_positive_size(vision, "patch_size", vision_context);
    config.vision.pooling_kernel_size = read_positive_size(vision, "pooling_kernel_size", vision_context);
    // HF `Gemma4UnifiedVisionConfig.to_dict()` omits num_soft_tokens (not a
    // declared field); 280 is the architecture default and Appendix C value.
    // An explicit value must still be a positive integer.
    config.vision.num_soft_tokens = read_optional_positive_size(vision, "num_soft_tokens", 280, vision_context);
    config.vision.mm_embed_dim = read_optional_positive_size(vision, "mm_embed_dim", config.hidden_size, vision_context);
    config.vision.output_proj_dims = read_optional_positive_size(vision, "output_proj_dims", config.vision.mm_embed_dim, vision_context);
    config.vision.mm_posemb_size = read_optional_positive_size(vision, "mm_posemb_size", 1120, vision_context);
    config.vision.rms_norm_eps = read_optional_double(vision, "rms_norm_eps", 1e-6, vision_context);

    // ---- audio_config ----
    const std::string audio_context = "gemma4_unified audio_config";
    const nlohmann::json &audio = require_object(root, "audio_config", root_context);
    config.audio.audio_embed_dim = read_positive_size(audio, "audio_embed_dim", audio_context);
    // Released config.json files omit audio_samples_per_token; 640 samples
    // (40 ms at 16 kHz) is the architecture default. Honor an explicit override.
    config.audio.audio_samples_per_token = read_optional_positive_size(audio, "audio_samples_per_token", 640, audio_context);
    config.audio.rms_norm_eps = read_optional_double(audio, "rms_norm_eps", 1e-6, audio_context);

    // ---- top-level multimodal special tokens ----
    config.image_token_id = read_int64(root, "image_token_id", root_context);
    config.audio_token_id = read_int64(root, "audio_token_id", root_context);
    config.eoi_token_id = read_int64(root, "eoi_token_id", root_context);
    config.eoa_token_index = read_int64(root, "eoa_token_index", root_context);
    config.boi_token_id = read_optional_int64(root, "boi_token_id", 255999, root_context);
    config.boa_token_id = read_optional_int64(root, "boa_token_id", 256000, root_context);
    config.video_token_id = read_optional_int64(root, "video_token_id", 258884, root_context);

    config.validate();
    return config;
}

void Gemma4UnifiedConfig::validate() const {
    const std::string context = "gemma4_unified config";
    if (model_type != "gemma4_unified") {
        throw std::invalid_argument(context + " model_type must be 'gemma4_unified'");
    }
    if (num_hidden_layers == 0 || hidden_size == 0 || num_attention_heads == 0
        || num_key_value_heads == 0 || intermediate_size == 0 || vocab_size == 0
        || sliding_window == 0) {
        throw std::invalid_argument(context + " dimensions must be positive");
    }
    if (head_dim < 2 || head_dim % 2 != 0) {
        throw std::invalid_argument(context + " head_dim must be a positive even number");
    }
    if (global_head_dim < 2 || global_head_dim % 2 != 0) {
        throw std::invalid_argument(context + " global_head_dim must be a positive even number");
    }
    if (num_global_key_value_heads == 0) {
        throw std::invalid_argument(context + " num_global_key_value_heads must be positive");
    }
    if (num_attention_heads % num_key_value_heads != 0) {
        throw std::invalid_argument(context + " num_attention_heads must be divisible by num_key_value_heads");
    }
    if (num_attention_heads % num_global_key_value_heads != 0) {
        throw std::invalid_argument(context + " num_attention_heads must be divisible by num_global_key_value_heads");
    }
    // `num_attention_heads * head_dim == hidden_size` is intentionally NOT
    // required: in Gemma 4 12B Unified, Q projects 3840 -> 16 * 256 = 4096 on
    // sliding layers and 3840 -> 16 * 512 = 8192 on full layers, while
    // hidden_size stays 3840. Projection shapes come from
    // num_attention_heads * head_dim (or global_head_dim), never from hidden_size.
    if (hidden_activation != "gelu_pytorch_tanh") {
        throw std::invalid_argument(context + " hidden_activation must be 'gelu_pytorch_tanh'");
    }
    if (!attention_k_eq_v) {
        throw std::invalid_argument(context + " requires attention_k_eq_v=true");
    }
    if (!tie_word_embeddings) {
        throw std::invalid_argument(context + " requires tie_word_embeddings=true");
    }
    if (!std::isfinite(final_logit_softcapping) || final_logit_softcapping <= 0.0) {
        throw std::invalid_argument(context + " final_logit_softcapping must be finite and positive");
    }
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0) {
        throw std::invalid_argument(context + " rms_norm_eps must be finite and positive");
    }
    // max_position_embeddings is metadata only and must never drive allocation.
    if (max_position_embeddings == 0) {
        throw std::invalid_argument(context + " max_position_embeddings must be positive metadata");
    }
    if (layer_types.size() != num_hidden_layers) {
        throw std::invalid_argument(context + " layer_types size must equal num_hidden_layers");
    }
    if (sliding_rope.rope_type != Gemma4RopeType::kDefault || sliding_rope.partial_rotary_factor != 1.0) {
        throw std::invalid_argument(context + " sliding_rope must use default full-dimension rotation");
    }
    if (full_rope.rope_type != Gemma4RopeType::kProportional) {
        throw std::invalid_argument(context + " full_rope must use proportional rotation");
    }
    // Validate both rotation widths independently (sliding from head_dim,
    // full from global_head_dim with partial_rotary_factor).
    (void)sliding_rotary_dim();
    (void)full_rotary_dim();

    if (vision.patch_size == 0 || vision.pooling_kernel_size == 0 || vision.num_soft_tokens == 0
        || vision.mm_embed_dim == 0 || vision.output_proj_dims == 0 || vision.mm_posemb_size == 0) {
        throw std::invalid_argument(context + " vision_config dimensions must be positive");
    }
    if (!std::isfinite(vision.rms_norm_eps) || vision.rms_norm_eps <= 0.0) {
        throw std::invalid_argument(context + " vision_config rms_norm_eps must be finite and positive");
    }
    if (audio.audio_samples_per_token == 0 || audio.audio_embed_dim == 0) {
        throw std::invalid_argument(context + " audio_config dimensions must be positive");
    }
    if (!std::isfinite(audio.rms_norm_eps) || audio.rms_norm_eps <= 0.0) {
        throw std::invalid_argument(context + " audio_config rms_norm_eps must be finite and positive");
    }

    const auto check_token = [&context, this](int64_t token_id, const char *name) {
        if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size) {
            throw std::invalid_argument(context + " " + name + " is outside [0, vocab_size)");
        }
    };
    check_token(image_token_id, "image_token_id");
    check_token(audio_token_id, "audio_token_id");
    check_token(eoi_token_id, "eoi_token_id");
    check_token(eoa_token_index, "eoa_token_index");
    check_token(boi_token_id, "boi_token_id");
    check_token(boa_token_id, "boa_token_id");
    check_token(video_token_id, "video_token_id");
}

Gemma4LayerType Gemma4UnifiedConfig::layer_type(size_t layer_idx) const {
    if (layer_idx >= layer_types.size()) {
        throw std::out_of_range("gemma4_unified layer index exceeds layer_types size");
    }
    return layer_types[layer_idx];
}

size_t Gemma4UnifiedConfig::sliding_rotary_dim() const {
    return resolve_rotary_dim(head_dim, sliding_rope, "gemma4_unified sliding_rope");
}

size_t Gemma4UnifiedConfig::full_rotary_dim() const {
    return resolve_rotary_dim(global_head_dim, full_rope, "gemma4_unified full_rope");
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument(
            "infinilm::models::gemma4_unified::create_gemma4_unified_model_config: model_config is null");
    }
    const nlohmann::json &config_json = model_config->get_config_json();
    if (!config_json.is_object() || !config_json.contains("model_type") || !config_json.at("model_type").is_string()) {
        throw std::invalid_argument("gemma4_unified config requires a string model_type");
    }
    if (config_json.at("model_type").get<std::string>() != "gemma4_unified") {
        throw std::runtime_error(
            "infinilm::models::gemma4_unified::create_gemma4_unified_model_config: model_type is not gemma4_unified");
    }
    // Validate the flattened configuration early. Nothing is written back into
    // the shared ModelConfig: validation never mutates the global config.
    const Gemma4UnifiedConfig validated_config = Gemma4UnifiedConfig::from_model_config(*model_config);
    (void)validated_config;
    return model_config;
}

} // namespace infinilm::models::gemma4_unified
