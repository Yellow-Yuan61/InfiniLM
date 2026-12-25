// Gemma 4 12B Unified (`model_type = "gemma4_unified"`) checkpoint key contract (M4).
//
// Namespace: `infinilm::models::gemma4_unified`.
//
// ======================= FROZEN CHECKPOINT CONTRACT (M4, transformers 5.22.1) =======================
//
// Authoritative whitelist for `Gemma4UnifiedForConditionalGeneration` checkpoints
// (`transformers/models/gemma4_unified/modeling_gemma4_unified.py`). The Python hook
// `python/infinilm/modeling_utils.py::_remap_gemma4_unified` mirrors this table before
// tensors reach the C++ loader; this file validates the bound weight tree after loading
// through `Gemma4UnifiedForConditionalGeneration::process_weights_after_loading`.
//
// Key groups (HF key == internal state_dict key, per the M3 frozen naming table):
//   * top level:
//       model.language_model.embed_tokens.weight     required embedding
//       model.language_model.norm.weight             required final RMSNorm
//       lm_head.weight                               derived alias, checkpoint_required=false;
//                                                    shares the embedding tensor storage, so the tied
//                                                    embedding is loaded exactly once through
//                                                    `embed_tokens.weight` (a duplicate
//                                                    `lm_head.weight` in the checkpoint is dropped by
//                                                    the Python remapper).
//   * per decoder layer `i` (`model.language_model.layers.{i}.*`):
//       every layer: layer_scalar, input_layernorm.weight, post_attention_layernorm.weight,
//                    pre_feedforward_layernorm.weight, post_feedforward_layernorm.weight,
//                    self_attn.q_norm.weight, self_attn.k_norm.weight,
//                    self_attn.q_proj.weight, self_attn.k_proj.weight, self_attn.o_proj.weight,
//                    mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight;
//       sliding_attention layer (`layer_types[i] == kSlidingAttention`):
//                    self_attn.v_proj.weight (head_dim=256, 8 KV heads);
//       full_attention layer: NO self_attn.v_proj.* because `attention_k_eq_v=true`
//                    (enforced by M1) reuses the k_proj output as V, matching HF
//                    `Gemma4UnifiedTextAttention.v_proj is None`; q_proj/k_proj use
//                    global_head_dim=512 and num_global_key_value_heads=1;
//       iff `attention_bias=true` (read from `text_config.attention_bias`, falling back
//                    to the top-level key): self_attn.q_proj.bias, self_attn.k_proj.bias,
//                    self_attn.o_proj.bias on every layer and self_attn.v_proj.bias on
//                    sliding layers only.
//   * image projector keys (M5, 10 keys): bound under top-level child `model.embed_vision`
//     (`Gemma4UnifiedImageProjection`, HF `Gemma4UnifiedVisionEmbedder`). Internal keys use
//     the HF in-memory spelling `model.embed_vision.*`; the on-disk checkpoint spells nine
//     of them `model.vision_embedder.*` and flattens the projector to
//     `model.embed_vision.embedding_projection.weight`. Both spellings are accepted and map
//     to the same internal key (a checkpoint carrying both is rejected as a duplicate):
//       model.embed_vision.patch_ln1.{weight,bias}
//       model.embed_vision.patch_dense.{weight,bias}
//       model.embed_vision.patch_ln2.{weight,bias}
//       model.embed_vision.pos_embedding
//       model.embed_vision.pos_norm.{weight,bias}
//       model.embed_vision.multimodal_embedder.embedding_projection.weight
//   * audio projector key (M6, 1 key): bound under top-level child `model.embed_audio`
//     (`Gemma4UnifiedAudioProjection`, HF `Gemma4UnifiedMultimodalEmbedder(audio_config,
//     text_config)`). HF in-memory and on-disk spelling are identical (single spelling):
//       model.embed_audio.embedding_projection.weight  [hidden_size, audio_embed_dim]
//   * The M4/M5 skip-with-assert table is EMPTY since M6: all 11 multimodal keys
//     (10 vision + 1 audio) are real mapped weights in the bound tree.
//   * `gemma4` family PLE/encoder keys are not part of this whitelist and are rejected
//     as unexpected; they are never routed through the `gemma4` model path.
//
// ====================================================================================================

#include "gemma4_unified_for_conditional_generation.hpp"

#include "../../config/model_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

constexpr const char *kLayerKeyPrefix = "model.language_model.layers.";
constexpr const char *kEmbedKey = "model.language_model.embed_tokens.weight";
constexpr const char *kFinalNormKey = "model.language_model.norm.weight";
constexpr const char *kLmHeadKey = "lm_head.weight";

/// Bit mask of decoder layer kinds a key rule applies to.
enum LayerMask : unsigned char {
    kSlidingOnly = 1u,
    kFullOnly = 2u,
    kBothLayers = 3u,
};

/// One per-layer whitelist row. `hf_suffix` is appended to
/// `model.language_model.layers.{i}.`; `internal_suffix` is the C++ state_dict suffix
/// bound by M2/M3. Names coincide today (frozen M3 naming table); keeping both columns
/// explicit makes the HF to internal direction auditable and renames table-only.
struct LayerKeyRule {
    const char *hf_suffix;
    const char *internal_suffix;
    LayerMask layers;
    bool requires_attention_bias;
};

constexpr LayerKeyRule kLayerKeyRules[] = {
    {"layer_scalar", "layer_scalar", kBothLayers, false},
    {"input_layernorm.weight", "input_layernorm.weight", kBothLayers, false},
    {"post_attention_layernorm.weight", "post_attention_layernorm.weight", kBothLayers, false},
    {"pre_feedforward_layernorm.weight", "pre_feedforward_layernorm.weight", kBothLayers, false},
    {"post_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", kBothLayers, false},
    {"self_attn.q_norm.weight", "self_attn.q_norm.weight", kBothLayers, false},
    {"self_attn.k_norm.weight", "self_attn.k_norm.weight", kBothLayers, false},
    {"self_attn.q_proj.weight", "self_attn.q_proj.weight", kBothLayers, false},
    {"self_attn.k_proj.weight", "self_attn.k_proj.weight", kBothLayers, false},
    // Sliding layers own a separate V projection (256-dim, 8 KV heads). Full layers use
    // `attention_k_eq_v`: HF leaves `v_proj = None` and reuses the k_proj output as V.
    {"self_attn.v_proj.weight", "self_attn.v_proj.weight", kSlidingOnly, false},
    {"self_attn.o_proj.weight", "self_attn.o_proj.weight", kBothLayers, false},
    {"mlp.gate_proj.weight", "mlp.gate_proj.weight", kBothLayers, false},
    {"mlp.up_proj.weight", "mlp.up_proj.weight", kBothLayers, false},
    {"mlp.down_proj.weight", "mlp.down_proj.weight", kBothLayers, false},
    // Present only when `text_config.attention_bias` is true.
    {"self_attn.q_proj.bias", "self_attn.q_proj.bias", kBothLayers, true},
    {"self_attn.k_proj.bias", "self_attn.k_proj.bias", kBothLayers, true},
    {"self_attn.v_proj.bias", "self_attn.v_proj.bias", kSlidingOnly, true},
    {"self_attn.o_proj.bias", "self_attn.o_proj.bias", kBothLayers, true},
};

/// Top-level whitelist row (HF key -> internal key). `required == false` marks the
/// derived tied alias that shares another weight's tensor storage.
struct TopLevelKeyRule {
    const char *hf_key;
    const char *internal_key;
    bool required;
    bool derived;
};

constexpr TopLevelKeyRule kTopLevelKeyRules[] = {
    {kEmbedKey, kEmbedKey, true, false},
    {kFinalNormKey, kFinalNormKey, true, false},
    {kLmHeadKey, kLmHeadKey, false, true},
};

/// One M5 image-projector key row: internal (HF in-memory) spelling vs the on-disk
/// checkpoint spelling (`model.vision_embedder.*` / flattened projector). Both are
/// accepted raw checkpoint names and map to `internal_key`.
struct VisionKeyRule {
    const char *internal_key;
    const char *disk_key;
};

constexpr const char *kAudioProjectionKey = "model.embed_audio.embedding_projection.weight";

constexpr VisionKeyRule kVisionKeyRules[] = {
    {"model.embed_vision.patch_ln1.weight", "model.vision_embedder.patch_ln1.weight"},
    {"model.embed_vision.patch_ln1.bias", "model.vision_embedder.patch_ln1.bias"},
    {"model.embed_vision.patch_dense.weight", "model.vision_embedder.patch_dense.weight"},
    {"model.embed_vision.patch_dense.bias", "model.vision_embedder.patch_dense.bias"},
    {"model.embed_vision.patch_ln2.weight", "model.vision_embedder.patch_ln2.weight"},
    {"model.embed_vision.patch_ln2.bias", "model.vision_embedder.patch_ln2.bias"},
    {"model.embed_vision.pos_embedding", "model.vision_embedder.pos_embedding"},
    {"model.embed_vision.pos_norm.weight", "model.vision_embedder.pos_norm.weight"},
    {"model.embed_vision.pos_norm.bias", "model.vision_embedder.pos_norm.bias"},
    {"model.embed_vision.multimodal_embedder.embedding_projection.weight",
     "model.embed_vision.embedding_projection.weight"},
};

struct KeyMapping {
    std::string hf_key;
    std::string internal_key;
    std::string module;
    bool required{true};
    bool derived{false};
    bool attention_bias{false};
    bool full_layer{false};
};

struct CheckpointContract {
    std::vector<KeyMapping> mappings;
    std::vector<std::string> required_keys;
    std::vector<std::string> derived_keys;
    /// Every accepted raw checkpoint key -> internal state_dict key. Regular keys map to
    /// themselves; image-projector keys accept both the internal (HF in-memory) spelling
    /// and the on-disk alias.
    std::unordered_map<std::string, std::string> hf_to_internal;
    std::unordered_set<std::string> internal_required;
    std::unordered_set<std::string> internal_all;
};

/// Mirrors M2's `read_attention_bias`: `text_config.attention_bias` wins over the
/// top-level key; absent means false (HF default).
bool read_attention_bias(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    if (!root.is_object()) {
        throw std::invalid_argument("gemma4_unified checkpoint contract requires an object config");
    }
    bool value = false;
    const auto read_from = [](const nlohmann::json &object, bool &out) -> bool {
        if (!object.is_object()) {
            return false;
        }
        const auto it = object.find("attention_bias");
        if (it == object.end() || it->is_null()) {
            return false;
        }
        if (!it->is_boolean()) {
            throw std::invalid_argument("gemma4_unified config attention_bias must be a boolean");
        }
        out = it->get<bool>();
        return true;
    };
    const auto text_it = root.find("text_config");
    if (text_it != root.end() && read_from(*text_it, value)) {
        return value;
    }
    if (read_from(root, value)) {
        return value;
    }
    return false;
}

std::string owning_module(const std::string &key) {
    const auto dot = key.rfind('.');
    return dot == std::string::npos ? key : key.substr(0, dot);
}

std::string join_keys(const std::vector<std::string> &keys) {
    std::string result;
    for (const auto &key : keys) {
        if (!result.empty()) {
            result += ", ";
        }
        result += key;
    }
    return result;
}

CheckpointContract build_checkpoint_contract(const Gemma4UnifiedConfig &config, bool attention_bias) {
    CheckpointContract contract;

    for (const auto &rule : kTopLevelKeyRules) {
        KeyMapping mapping;
        mapping.hf_key = rule.hf_key;
        mapping.internal_key = rule.internal_key;
        mapping.module = owning_module(rule.internal_key);
        mapping.required = rule.required;
        mapping.derived = rule.derived;
        if (!contract.hf_to_internal.emplace(mapping.hf_key, mapping.internal_key).second
            || !contract.internal_all.insert(mapping.internal_key).second) {
            throw std::logic_error("gemma4_unified checkpoint contract: duplicate top-level rule " + mapping.hf_key);
        }
        contract.mappings.push_back(mapping);
        if (mapping.required) {
            contract.required_keys.push_back(mapping.internal_key);
            contract.internal_required.insert(mapping.internal_key);
        } else {
            contract.derived_keys.push_back(mapping.internal_key);
        }
    }

    if (config.layer_types.size() != config.num_hidden_layers) {
        throw std::invalid_argument(
            "gemma4_unified checkpoint contract: layer_types size must equal num_hidden_layers");
    }
    for (size_t layer_idx = 0; layer_idx < config.layer_types.size(); ++layer_idx) {
        const Gemma4LayerType layer_type = config.layer_types[layer_idx];
        if (layer_type != Gemma4LayerType::kSlidingAttention && layer_type != Gemma4LayerType::kFullAttention) {
            throw std::invalid_argument(
                "gemma4_unified checkpoint contract: unsupported layer_types[" + std::to_string(layer_idx) + "]");
        }
        const bool sliding = layer_type == Gemma4LayerType::kSlidingAttention;
        const std::string prefix = std::string(kLayerKeyPrefix) + std::to_string(layer_idx) + ".";
        for (const auto &rule : kLayerKeyRules) {
            if (rule.requires_attention_bias && !attention_bias) {
                continue;
            }
            const bool applies = rule.layers == kBothLayers
                              || (sliding && rule.layers == kSlidingOnly)
                              || (!sliding && rule.layers == kFullOnly);
            if (!applies) {
                continue;
            }
            KeyMapping mapping;
            mapping.hf_key = prefix + rule.hf_suffix;
            mapping.internal_key = prefix + rule.internal_suffix;
            mapping.module = owning_module(mapping.internal_key);
            mapping.required = true;
            mapping.derived = false;
            mapping.attention_bias = rule.requires_attention_bias;
            mapping.full_layer = !sliding;
            if (!contract.hf_to_internal.emplace(mapping.hf_key, mapping.internal_key).second
                || !contract.internal_all.insert(mapping.internal_key).second) {
                throw std::logic_error("gemma4_unified checkpoint contract: duplicate layer rule " + mapping.hf_key);
            }
            contract.mappings.push_back(mapping);
            contract.required_keys.push_back(mapping.internal_key);
            contract.internal_required.insert(mapping.internal_key);
        }
    }

    // M5 image projector: both the internal (HF in-memory) spelling and the on-disk
    // checkpoint spelling are accepted raw names and load the same internal weight.
    for (const auto &rule : kVisionKeyRules) {
        KeyMapping mapping;
        mapping.hf_key = rule.disk_key;
        mapping.internal_key = rule.internal_key;
        mapping.module = owning_module(mapping.internal_key);
        mapping.required = true;
        mapping.derived = false;
        if (!contract.internal_all.insert(mapping.internal_key).second
            || !contract.hf_to_internal.emplace(mapping.internal_key, mapping.internal_key).second
            || !contract.hf_to_internal.emplace(rule.disk_key, mapping.internal_key).second) {
            throw std::logic_error(
                std::string("gemma4_unified checkpoint contract: duplicate vision rule ") + rule.internal_key);
        }
        contract.mappings.push_back(mapping);
        contract.required_keys.push_back(mapping.internal_key);
        contract.internal_required.insert(mapping.internal_key);
    }

    // M6 audio projector: a single spelling (== HF in-memory and on-disk key), bound under
    // top-level child `model.embed_audio`; it is a required real weight like the text keys.
    {
        KeyMapping mapping;
        mapping.hf_key = kAudioProjectionKey;
        mapping.internal_key = kAudioProjectionKey;
        mapping.module = owning_module(mapping.internal_key);
        mapping.required = true;
        mapping.derived = false;
        if (!contract.internal_all.insert(mapping.internal_key).second
            || !contract.hf_to_internal.emplace(mapping.internal_key, mapping.internal_key).second) {
            throw std::logic_error(
                std::string("gemma4_unified checkpoint contract: duplicate audio rule ") + kAudioProjectionKey);
        }
        contract.mappings.push_back(mapping);
        contract.required_keys.push_back(mapping.internal_key);
        contract.internal_required.insert(mapping.internal_key);
    }
    return contract;
}

void validate_keys_against_contract(const std::vector<std::string> &keys,
                                    const CheckpointContract &contract) {
    std::unordered_set<std::string> seen;
    std::unordered_set<std::string> mapped_internal;
    std::vector<std::string> unexpected;
    for (const auto &key : keys) {
        if (!seen.insert(key).second) {
            throw std::invalid_argument("gemma4_unified checkpoint contract: duplicate key '" + key + "'");
        }
        const auto mapping = contract.hf_to_internal.find(key);
        if (mapping == contract.hf_to_internal.end()) {
            unexpected.push_back(key);
            continue;
        }
        // Two accepted raw spellings (e.g. `model.vision_embedder.*` and
        // `model.embed_vision.*`) must not both load the same internal weight.
        if (!mapped_internal.insert(mapping->second).second) {
            throw std::invalid_argument(
                "gemma4_unified checkpoint contract: duplicate weight for internal key '"
                + mapping->second + "' via '" + key + "'");
        }
    }
    if (!unexpected.empty()) {
        std::sort(unexpected.begin(), unexpected.end());
        throw std::runtime_error(
            "gemma4_unified checkpoint contract: unexpected key(s) outside the whitelist: " + join_keys(unexpected));
    }

    std::vector<std::string> missing;
    for (const auto &key : contract.required_keys) {
        if (mapped_internal.count(key) == 0) {
            missing.push_back(key);
        }
    }
    if (!missing.empty()) {
        throw std::runtime_error(
            "gemma4_unified checkpoint contract: missing required key(s): " + join_keys(missing));
    }
}

void validate_bound_required_flags(const std::vector<std::string> &bound_required,
                                   const CheckpointContract &contract) {
    const std::unordered_set<std::string> required_set(bound_required.begin(), bound_required.end());
    if (required_set.size() != bound_required.size() || required_set != contract.internal_required) {
        std::vector<std::string> not_required;
        std::vector<std::string> extra_required;
        for (const auto &key : contract.required_keys) {
            if (required_set.count(key) == 0) {
                not_required.push_back(key);
            }
        }
        for (const auto &key : bound_required) {
            if (contract.internal_required.count(key) == 0) {
                extra_required.push_back(key);
            }
        }
        std::sort(not_required.begin(), not_required.end());
        std::sort(extra_required.begin(), extra_required.end());
        throw std::runtime_error(
            "gemma4_unified checkpoint contract: bound checkpoint_required flags differ from the whitelist; "
            "expected required but not required: "
            + join_keys(not_required)
            + "; required but expected derived/optional: " + join_keys(extra_required));
    }
}

} // namespace

void validate_checkpoint_keys(const std::vector<std::string> &checkpoint_keys,
                              const Gemma4UnifiedConfig &config,
                              bool attention_bias,
                              bool require_skipped_keys) {
    // The skip table is empty since M6 (the audio key is a real mapped weight); the
    // argument is retained for signature compatibility with M4/M5 callers.
    (void)require_skipped_keys;
    const CheckpointContract contract = build_checkpoint_contract(config, attention_bias);
    validate_keys_against_contract(checkpoint_keys, contract);
}

void Gemma4UnifiedForConditionalGeneration::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    runtime.assertOwnerThread();
    // Preserve every existing child post-load hook (dense pre-transpose, quantization).
    InfinilmModel::process_weights_after_loading(runtime, pre_transpose);
    if (!model_config_) {
        throw std::logic_error("gemma4_unified post-load validation requires model_config");
    }
    const bool attention_bias = read_attention_bias(*model_config_);
    const CheckpointContract contract = build_checkpoint_contract(config_, attention_bias);

    // Assert the bound weight tree equals the authoritative whitelist contract:
    // every required key is bound with device storage, the tied lm_head alias is bound
    // and stays derived, and no key outside the whitelist exists in the module tree.
    const auto bound_weights = this->state_dict();
    std::vector<std::string> bound_keys;
    bound_keys.reserve(bound_weights.size());
    for (const auto &[name, weight] : bound_weights) {
        if (weight.empty()) {
            throw std::runtime_error(
                "gemma4_unified post-load validation: weight '" + name + "' is not bound to device storage");
        }
        bound_keys.push_back(name);
    }
    validate_keys_against_contract(bound_keys, contract);
    for (const auto &derived_key : contract.derived_keys) {
        if (bound_weights.count(derived_key) == 0) {
            throw std::runtime_error(
                "gemma4_unified post-load validation: missing derived tied alias '" + derived_key + "'");
        }
    }
    validate_bound_required_flags(this->state_required_keys(), contract);

    // Raw checkpoint keys are not visible to this worker-side hook: since M6 all 11
    // multimodal keys (10 vision + 1 audio) are real mapped weights validated in the bound
    // tree above, and the Python remapper's skip table is empty
    // (`_gemma4_unified_checkpoint_finish` only checks that every bound key except the
    // tied `lm_head.weight` alias was actually loaded).
}

} // namespace infinilm::models::gemma4_unified
