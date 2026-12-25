#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_ops.hpp"

#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

/// Reads the floating model dtype from the shared ModelConfig without mutating it
/// (same precedence as the image projection: top-level, then nested text_config).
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
        throw std::runtime_error("gemma4_unified audio projection: no dtype or torch_dtype found in config");
    }
    const DataType dtype = ::parse_dtype(dtype_name);
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified audio projection requires a floating model dtype");
    }
    return dtype;
}

/// Runs every construction-time validation and resolves the model dtype before the
/// shared embedder base constructor binds its weight.
DataType resolve_audio_projection_dtype(
    Runtime &runtime,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    const Gemma4UnifiedConfig &config,
    const infinilm::engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified audio projection construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Gemma4UnifiedAudioProjection construction resources");
    }
    if (model_config->get_quant_scheme() != infinilm::quantization::QuantScheme::NONE) {
        throw std::runtime_error("gemma4_unified audio projection supports dense (unquantized) weights only");
    }
    if (config.audio.audio_embed_dim == 0 || config.hidden_size == 0) {
        throw std::invalid_argument("gemma4_unified audio projection requires positive config dimensions");
    }
    if (!std::isfinite(config.audio.rms_norm_eps) || config.audio.rms_norm_eps <= 0.0) {
        throw std::invalid_argument("gemma4_unified audio projection rms_norm_eps must be finite and positive");
    }
    return resolve_model_dtype(*model_config);
}

} // namespace

Gemma4UnifiedAudioProjection::Gemma4UnifiedAudioProjection(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    const infinilm::engine::distributed::RankInfo &rank_info)
    : Gemma4UnifiedMultimodalEmbedder(
          runtime,
          model_config,
          config.audio.audio_embed_dim,
          config.hidden_size,
          config.audio.rms_norm_eps,
          resolve_audio_projection_dtype(runtime, model_config, config, rank_info)) {
    // HF `embed_audio = Gemma4UnifiedMultimodalEmbedder(config.audio_config, config.text_config)`:
    // the base constructor binds the only weight `embedding_projection.weight` and the
    // parameter-free RMSNorm ones buffer. No additional layers exist in HF 5.22.1.
}

Tensor Gemma4UnifiedAudioProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &audio_frames) const {
    runtime.assertOwnerThread();
    if (!audio_frames) {
        throw std::invalid_argument("gemma4_unified audio projection requires audio_frames");
    }
    if (audio_frames->ndim() != 2 || audio_frames->size(1) != audio_embed_dim()) {
        throw std::invalid_argument(
            "gemma4_unified audio projection expects audio_frames of shape [num_frames, audio_embed_dim]");
    }
    if (audio_frames->size(0) == 0) {
        throw std::invalid_argument("gemma4_unified audio projection requires at least one audio frame");
    }
    // Shared embedder: parameter-free RMSNorm(audio_embed_dim, eps) -> bias-free Linear
    // (HF `Gemma4UnifiedMultimodalEmbedder.forward`, `modeling_gemma4_unified.py:836-847`).
    return Gemma4UnifiedMultimodalEmbedder::forward(runtime, audio_frames);
}

// ---------------------------------------------------------------------------
// Sequence splice
// ---------------------------------------------------------------------------

void splice_audio_embeddings(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const std::vector<infinilm::runtime::Tensor> &audio_values,
    const std::vector<size_t> &audio_token_ranges,
    const Gemma4UnifiedAudioProjection &projection) {
    runtime.assertOwnerThread();
    if (!inputs_embeds || inputs_embeds->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified audio splice requires inputs_embeds on the runtime device");
    }
    if (inputs_embeds->ndim() != 3 || inputs_embeds->size(0) != 1) {
        throw std::invalid_argument(
            "gemma4_unified audio splice expects inputs_embeds of shape [1, seq, hidden_size]");
    }
    if (inputs_embeds->size(2) != projection.text_hidden_size()) {
        throw std::invalid_argument("gemma4_unified audio splice hidden dimension mismatch");
    }
    if (audio_values.empty()) {
        throw std::invalid_argument("gemma4_unified audio splice requires at least one audio segment");
    }
    if (audio_token_ranges.size() != 2 * audio_values.size()) {
        throw std::invalid_argument(
            "gemma4_unified audio splice audio_token_ranges must hold [start, end) per audio segment");
    }
    if (projection.text_hidden_size() == 0 || projection.audio_embed_dim() == 0) {
        throw std::logic_error("gemma4_unified audio splice requires an initialized audio projection");
    }
    const size_t seq_len = inputs_embeds->size(1);
    for (size_t audio_idx = 0; audio_idx < audio_values.size(); ++audio_idx) {
        const size_t start = audio_token_ranges[2 * audio_idx];
        const size_t end = audio_token_ranges[2 * audio_idx + 1];
        if (start >= end || end > seq_len) {
            throw std::invalid_argument(
                "gemma4_unified audio splice audio token range is invalid for the input sequence");
        }
        const size_t span = end - start;
        const Tensor &frames = audio_values[audio_idx];
        if (!frames) {
            throw std::invalid_argument("gemma4_unified audio splice received an empty audio tensor");
        }
        if (frames->ndim() != 2 || frames->size(1) != projection.audio_embed_dim()
            || frames->size(0) < span) {
            throw std::invalid_argument(
                "gemma4_unified audio splice audio_values entry must be [>= span, audio_embed_dim]");
        }
        // HF strips padded audio frames with `input_features_mask`
        // (`modeling_gemma4_unified.py:1070-1073`); the processor pads at the tail, so the
        // first `span` rows are the valid frames.
        const Tensor valid_frames = span == frames->size(0) ? frames : frames->narrow({{0, 0, span}});
        Tensor features = projection.forward(runtime, valid_frames);
        if (features->ndim() != 2 || features->size(0) != span
            || features->size(1) != projection.text_hidden_size()) {
            throw std::logic_error("gemma4_unified audio splice produced unexpected feature shape");
        }
        // Write the [span, hidden] features into the [1, S, hidden] embedding sequence.
        copy_into(runtime, inputs_embeds, features->view({1, span, projection.text_hidden_size()}),
                  start, /*dim=*/1);
    }
}

} // namespace infinilm::models::gemma4_unified
