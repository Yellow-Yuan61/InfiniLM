#include "gemma4_unified_text.hpp"
#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_ops.hpp"

#include "../../config/model_config.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

/// Reads the floating model dtype from the shared ModelConfig without mutating it
/// (same precedence as the M2 attention module: top-level dtype/torch_dtype, then
/// nested text_config for checkpoints that only annotate the text section).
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
        throw std::runtime_error("gemma4_unified text model: no dtype or torch_dtype found in config");
    }
    const DataType dtype = ::parse_dtype(dtype_name);
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified text model requires a floating model dtype");
    }
    return dtype;
}

/// Reads an optional boolean switch from `text_config` (then top-level) without mutating
/// the shared ModelConfig. Missing/null values return `default_value`.
bool read_optional_bool(const infinilm::config::ModelConfig &model_config, const char *key, bool default_value) {
    const nlohmann::json &root = model_config.get_config_json();
    const auto read_from = [&](const nlohmann::json &object, bool &value) -> bool {
        if (!object.is_object()) {
            return false;
        }
        const auto it = object.find(key);
        if (it == object.end() || it->is_null()) {
            return false;
        }
        if (!it->is_boolean()) {
            throw std::invalid_argument(std::string("gemma4_unified config key '") + key + "' must be a boolean");
        }
        value = it->get<bool>();
        return true;
    };
    bool value = default_value;
    if (root.is_object() && root.contains("text_config") && read_from(root.at("text_config"), value)) {
        return value;
    }
    if (read_from(root, value)) {
        return value;
    }
    return default_value;
}

/// Reads an optional nonnegative integer switch from `text_config` (then top-level).
int64_t read_optional_nonnegative_int(const infinilm::config::ModelConfig &model_config,
                                      const char *key,
                                      int64_t default_value) {
    const nlohmann::json &root = model_config.get_config_json();
    const auto read_from = [&](const nlohmann::json &object, int64_t &value) -> bool {
        if (!object.is_object()) {
            return false;
        }
        const auto it = object.find(key);
        if (it == object.end() || it->is_null()) {
            return false;
        }
        if (!it->is_number_integer()) {
            throw std::invalid_argument(std::string("gemma4_unified config key '") + key + "' must be an integer");
        }
        value = it->get<int64_t>();
        if (value < 0) {
            throw std::invalid_argument(std::string("gemma4_unified config key '") + key + "' must be nonnegative");
        }
        return true;
    };
    int64_t value = default_value;
    if (root.is_object() && root.contains("text_config") && read_from(root.at("text_config"), value)) {
        return value;
    }
    if (read_from(root, value)) {
        return value;
    }
    return default_value;
}

/// HF `Gemma4UnifiedTextConfig` has three switches beyond the flattened M1 fields.
/// `attention_bias` is honored by M2 attention; `use_double_wide_mlp` and
/// `num_kv_shared_layers` change the layer weight geometry and are rejected explicitly
/// instead of being silently ignored (defaults are false / 0 in HF).
void reject_unsupported_text_switches(const infinilm::config::ModelConfig &model_config) {
    if (read_optional_bool(model_config, "use_double_wide_mlp", false)) {
        throw std::invalid_argument("gemma4_unified does not implement use_double_wide_mlp=true");
    }
    if (read_optional_nonnegative_int(model_config, "num_kv_shared_layers", 0) != 0) {
        throw std::invalid_argument("gemma4_unified does not implement num_kv_shared_layers>0");
    }
}

/// Uploads a single int32 constant to the worker device at construction time.
/// This mirrors the existing TextCausalLM `last_token_shift` constant and is not a
/// per-forward host transfer.
Tensor make_device_int32_constant(Runtime &runtime, int32_t value) {
    Tensor destination = Tensor::empty(runtime, {1}, DataType::kInt32);
    const Device host_device(Device::Type::kCpu, 0);
    const Tensor host = Tensor::from_blob(&value, {1}, DataType::kInt32, host_device);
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

/// Device-side logit softcapping matching HF `Gemma4UnifiedForConditionalGeneration.forward`
/// (`modeling_gemma4_unified.py:1360-1363`):
///   logits = logits / final_logit_softcapping
///   logits = torch.tanh(logits)
///   logits = logits * final_logit_softcapping
///
/// C550 has no hyperbolic-tangent op, so evaluate `c * tanh(x / c)` with the identity
///   c * tanh(x / c) = 2c * sigmoid(2x / c) - c
/// using only Mul (scalar), Sigmoid, Fill and Add on the worker device.
Tensor apply_logit_softcap(Runtime &runtime, const Tensor &logits, double softcap) {
    if (!logits) {
        throw std::invalid_argument("gemma4_unified logit softcap requires logits");
    }
    const auto device = runtime.device().type();
    const auto shape = logits->shape();
    const auto dtype = logits->dtype();
    Tensor scaled = Tensor::empty(runtime, shape, dtype);
    execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(device), logits, 2.0 / softcap, scaled);
    INFINILM_TRACE_OP(Mul, scaled);

    Tensor sigmoid = Tensor::empty(runtime, shape, dtype);
    execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(device), scaled, sigmoid);
    INFINILM_TRACE_OP(Sigmoid, sigmoid);

    Tensor scaled_back = Tensor::empty(runtime, shape, dtype);
    execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(device), sigmoid, 2.0 * softcap, scaled_back);
    INFINILM_TRACE_OP(Mul, scaled_back);

    Tensor offset = Tensor::empty(runtime, shape, dtype);
    execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(device), scaled_back, -softcap, offset);

    Tensor capped = Tensor::empty(runtime, shape, dtype);
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), scaled_back, offset, capped);
    INFINILM_TRACE_OP(Add, capped);
    return capped;
}

} // namespace

// ---------------------------------------------------------------------------
// Gemma4UnifiedMLP
// ---------------------------------------------------------------------------

Gemma4UnifiedMLP::Gemma4UnifiedMLP(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    const engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified MLP construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Gemma4UnifiedMLP construction resources");
    }
    if (model_config->get_quant_scheme() != infinilm::quantization::QuantScheme::NONE) {
        throw std::runtime_error("gemma4_unified MLP supports dense (unquantized) weights only");
    }
    if (config.hidden_size == 0 || config.intermediate_size == 0) {
        throw std::invalid_argument("gemma4_unified MLP requires positive hidden/intermediate sizes");
    }
    const DataType dtype = resolve_model_dtype(*model_config);
    const auto quantization_method = model_config->get_quantization_method();
    const Size tp_rank = static_cast<Size>(rank_info.tp_rank);
    const Size tp_size = static_cast<Size>(rank_info.tp_size);
    try {
        gate_proj_ = this->bind_child(
            "gate_proj",
            std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                runtime, config.hidden_size, config.intermediate_size, false, dtype, tp_rank, tp_size));
        up_proj_ = this->bind_child(
            "up_proj",
            std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                runtime, config.hidden_size, config.intermediate_size, false, dtype, tp_rank, tp_size));
        down_proj_ = this->bind_child(
            "down_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, config.intermediate_size, config.hidden_size, quantization_method, false,
                dtype, tp_rank, tp_size, rank_info.comm));
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4UnifiedMLP::forward(infinilm::runtime::Runtime &runtime,
                                 const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    if (!hidden_states || hidden_states->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified MLP requires input on the runtime device");
    }
    if (hidden_states->ndim() == 0
        || hidden_states->size(hidden_states->ndim() - 1) != gate_proj_->in_features()) {
        throw std::invalid_argument("gemma4_unified MLP input last dimension mismatch");
    }
    Tensor input = hidden_states;
    Tensor gate = gate_proj_->forward(runtime, input);
    Tensor up = up_proj_->forward(runtime, input);
    Tensor activated_and_up = Tensor::empty(runtime, gate->shape(), gate->dtype());
    geglu_into(runtime, activated_and_up, gate, up, /*tanh_approximation=*/true);
    Tensor down_input = activated_and_up;
    return down_proj_->forward(runtime, down_input);
}

// ---------------------------------------------------------------------------
// Gemma4UnifiedTiedLmHead
// ---------------------------------------------------------------------------

Gemma4UnifiedTiedLmHead::Gemma4UnifiedTiedLmHead(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &tied_embedding_weight) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified tied lm_head construction requires eager Runtime");
    }
    if (!tied_embedding_weight || tied_embedding_weight->device() != runtime.device()
        || tied_embedding_weight->ndim() != 2) {
        throw std::invalid_argument("gemma4_unified tied lm_head requires a 2-D embedding weight on the runtime device");
    }
    const DataType dtype = tied_embedding_weight->dtype();
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified tied lm_head weight must be floating");
    }
    vocab_size_ = tied_embedding_weight->size(0);
    hidden_size_ = tied_embedding_weight->size(1);
    if (vocab_size_ == 0 || hidden_size_ == 0) {
        throw std::invalid_argument("gemma4_unified tied lm_head weight dimensions must be positive");
    }
    device_ = runtime.device();
    weight_ = tied_embedding_weight;
    // Derived alias: shares the embedding tensor storage and is not required from the
    // checkpoint (tied embedding is loaded once through embed_tokens.weight).
    (void)this->bind_derived_weight("weight", infinilm::weights::Weight(weight_));
}

Tensor Gemma4UnifiedTiedLmHead::forward(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    if (runtime.device() != device_) {
        throw std::invalid_argument("gemma4_unified tied lm_head Runtime device differs from construction owner");
    }
    if (!hidden_states || hidden_states->device() != runtime.device() || hidden_states->ndim() == 0
        || hidden_states->size(hidden_states->ndim() - 1) != hidden_size_) {
        throw std::invalid_argument("gemma4_unified tied lm_head input shape or device mismatch");
    }
    if (!weight_) {
        throw std::logic_error("gemma4_unified tied lm_head has no embedding weight");
    }
    return infinilm::layers::linear::dense_projection(
        runtime, hidden_states, weight_, std::nullopt);
}

// ---------------------------------------------------------------------------
// Gemma4UnifiedDecoderLayer
// ---------------------------------------------------------------------------

Gemma4UnifiedDecoderLayer::Gemma4UnifiedDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache)
    : layer_idx_(layer_idx), hidden_size_(config.hidden_size) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified decoder layer construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Gemma4UnifiedDecoderLayer construction resources");
    }
    if (!rope_cache) {
        throw std::invalid_argument("gemma4_unified decoder layer requires the shared RoPE cache");
    }
    try {
        const DataType dtype = resolve_model_dtype(*model_config);
        device_ = runtime.device();
        construction_owner_ = &runtime;

        self_attn_ = this->bind_child(
            "self_attn",
            std::make_shared<Gemma4UnifiedAttention>(
                runtime, model_config, config, layer_idx, rank_info, attention_backend,
                std::move(rope_cache)));
        mlp_ = this->bind_child(
            "mlp",
            std::make_shared<Gemma4UnifiedMLP>(runtime, model_config, config, rank_info));

        input_layernorm_ = this->bind_child(
            "input_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, config.rms_norm_eps, dtype));
        post_attention_layernorm_ = this->bind_child(
            "post_attention_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, config.rms_norm_eps, dtype));
        pre_feedforward_layernorm_ = this->bind_child(
            "pre_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, config.rms_norm_eps, dtype));
        post_feedforward_layernorm_ = this->bind_child(
            "post_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, config.rms_norm_eps, dtype));

        // HF `Gemma4UnifiedTextDecoderLayer.layer_scalar`: persistent [1] buffer applied
        // after the MLP residual add (`hidden_states *= self.layer_scalar`).
        layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
        this->bind_weight("layer_scalar", layer_scalar_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4UnifiedDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified decoder layer forward Runtime differs from construction owner");
    }
    if (!positions || !hidden_states) {
        throw std::invalid_argument("gemma4_unified decoder layer requires positions and hidden_states");
    }
    if (runtime.device() != device_ || positions->device() != runtime.device()
        || hidden_states->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified decoder layer Runtime/input/positions devices differ");
    }
    if (hidden_states->ndim() != 3 || hidden_states->size(2) != hidden_size_) {
        throw std::invalid_argument("gemma4_unified decoder layer expects [batch, sequence, hidden_size]");
    }
    if (positions->dtype() != DataType::kInt64) {
        throw std::invalid_argument("gemma4_unified decoder layer requires int64 positions");
    }

    const auto device = runtime.device().type();
    // 1) pre-attention RMSNorm -> self_attn -> post-attention RMSNorm -> residual add.
    Tensor residual = hidden_states;
    Tensor x = input_layernorm_->forward(runtime, hidden_states);
    x = self_attn_->forward(positions, x, forward_context);
    x = post_attention_layernorm_->forward(runtime, x);
    Tensor after_attention = Tensor::empty(runtime, x->shape(), x->dtype());
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), x, residual, after_attention);
    INFINILM_TRACE_OP(Add, after_attention);

    // 2) pre-feedforward RMSNorm -> GeGLU MLP -> post-feedforward RMSNorm -> residual add.
    residual = after_attention;
    x = pre_feedforward_layernorm_->forward(runtime, after_attention);
    x = mlp_->forward(runtime, x);
    x = post_feedforward_layernorm_->forward(runtime, x);
    Tensor after_mlp = Tensor::empty(runtime, x->shape(), x->dtype());
    execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device), x, residual, after_mlp);
    INFINILM_TRACE_OP(Add, after_mlp);

    // 3) per-layer scalar (HF `hidden_states *= layer_scalar`), on device.
    Tensor scaled = Tensor::empty(runtime, after_mlp->shape(), after_mlp->dtype());
    execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(device), after_mlp, layer_scalar_.tensor(), scaled);
    INFINILM_TRACE_OP(Mul, scaled);
    return scaled;
}

// ---------------------------------------------------------------------------
// Gemma4UnifiedTextModel
// ---------------------------------------------------------------------------

Gemma4UnifiedTextModel::Gemma4UnifiedTextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    size_t max_rope_positions) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        if (rank_info.pp_size != 1) {
            throw std::invalid_argument("gemma4_unified text model requires pipeline parallelism size 1");
        }
        if (model_config->get_quant_scheme() != infinilm::quantization::QuantScheme::NONE) {
            throw std::runtime_error("gemma4_unified text model supports dense (unquantized) weights only");
        }
        reject_unsupported_text_switches(*model_config);
        config.validate();

        const DataType dtype = resolve_model_dtype(*model_config);
        model_config_ = std::move(model_config);
        device_ = runtime.device();
        construction_owner_ = &runtime;
        config_ = config;
        hidden_size_ = config.hidden_size;
        num_hidden_layers_ = config.num_hidden_layers;
        rms_norm_eps_ = config.rms_norm_eps;
        final_logit_softcapping_ = config.final_logit_softcapping;
        // HF `Gemma4UnifiedTextScaledWordEmbedding`: embed_scale = hidden_size**0.5.
        embed_scale_ = std::sqrt(static_cast<double>(config.hidden_size));
        if (max_rope_positions == 0) {
            throw std::invalid_argument("gemma4_unified text model requires positive RoPE table positions");
        }
        // Shared by all 48 layers; host-computed constants uploaded once.
        rope_cache_ = build_gemma4_unified_rope_cache(runtime, config, dtype, max_rope_positions);

        embed_tokens_ = this->bind_child(
            "embed_tokens",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, config.vocab_size, hidden_size_, std::nullopt, dtype));

        layers_.reserve(num_hidden_layers_);
        for (size_t layer_idx = 0; layer_idx < num_hidden_layers_; ++layer_idx) {
            auto layer = std::make_shared<Gemma4UnifiedDecoderLayer>(
                runtime, model_config_, config, layer_idx, rank_info, attention_backend, rope_cache_);
            layers_.push_back(this->bind_child("layers." + std::to_string(layer_idx), layer));
        }

        norm_ = this->bind_child(
            "norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, rms_norm_eps_, dtype));

        // Tied head shares the embedding tensor storage; the top-level model binds it as
        // child "lm_head" so its state_dict key matches HF `lm_head.weight`.
        lm_head_ = std::make_shared<Gemma4UnifiedTiedLmHead>(runtime, embed_tokens_->weight());
        last_token_shift_ = make_device_int32_constant(runtime, -1);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor Gemma4UnifiedTextModel::embed_input_ids(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified text model Runtime differs from construction owner");
    }
    if (!input_ids || input_ids->device() != runtime.device() || runtime.device() != device_) {
        throw std::invalid_argument("gemma4_unified text model embedding requires input_ids on the runtime device");
    }
    if (input_ids->dtype() != DataType::kInt32 && input_ids->dtype() != DataType::kInt64) {
        throw std::invalid_argument("gemma4_unified text model input_ids must be int32 or int64");
    }
    Tensor raw = embed_tokens_->forward(runtime, input_ids);
    // HF Gemma4UnifiedTextScaledWordEmbedding multiplies embeddings by sqrt(hidden_size)
    // (embed_scale, a persistent=False buffer rounded to the model dtype).
    Tensor scaled = Tensor::empty(runtime, raw->shape(), raw->dtype());
    execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), raw, embed_scale_, scaled);
    INFINILM_TRACE_OP(Mul, scaled);
    return scaled;
}

Tensor Gemma4UnifiedTextModel::forward_hidden(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified text model forward Runtime differs from construction owner");
    }
    if (!positions || !hidden_states) {
        throw std::invalid_argument("gemma4_unified text model requires positions and hidden_states");
    }
    if (runtime.device() != device_ || positions->device() != runtime.device()
        || hidden_states->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified text model Runtime/input/positions devices differ");
    }
    if (hidden_states->ndim() != 3 || hidden_states->size(2) != hidden_size_) {
        throw std::invalid_argument("gemma4_unified text model expects [batch, sequence, hidden_size] hidden states");
    }
    if (positions->dtype() != DataType::kInt64) {
        throw std::invalid_argument("gemma4_unified text model requires int64 positions");
    }
    Tensor hidden = hidden_states;
    for (const auto &layer : layers_) {
        hidden = layer->forward(positions, hidden, forward_context);
    }
    return norm_->forward(runtime, hidden);
}

Tensor Gemma4UnifiedTextModel::logits_from_hidden(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified text model Runtime differs from construction owner");
    }
    if (runtime.device() != device_ || !hidden_states || hidden_states->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified text model logits require hidden states on the runtime device");
    }
    if (hidden_states->ndim() == 0 || hidden_states->size(hidden_states->ndim() - 1) != hidden_size_) {
        throw std::invalid_argument("gemma4_unified text model logits hidden dimension mismatch");
    }
    if (!lm_head_) {
        throw std::logic_error("gemma4_unified text model is missing its tied lm_head");
    }
    Tensor logits = lm_head_->forward(runtime, hidden_states);
    if (final_logit_softcapping_ > 0.0) {
        return apply_logit_softcap(runtime, logits, final_logit_softcapping_);
    }
    return logits;
}

Tensor Gemma4UnifiedTextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    const Gemma4UnifiedImageProjection *image_projection,
    const Gemma4UnifiedAudioProjection *audio_projection) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified text model forward Runtime differs from construction owner");
    }
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("gemma4_unified text model requires input_ids and position_ids");
    }
    const Tensor &input_ids = input.input_ids.value();
    const Tensor &positions = input.position_ids.value();
    if (!input_ids || !positions) {
        throw std::invalid_argument("gemma4_unified text model received empty input_ids or position_ids");
    }
    Tensor hidden_states = embed_input_ids(runtime, input_ids);
    // M5/M6: placeholder positions carry the projected image/audio features instead of
    // their text-token embedding (HF `Gemma4UnifiedModel.forward` masked scatter; the
    // features are written after the text embedding scale and are not multiplied by
    // embed_scale). `visual_token_ranges` is the single shared host range vector:
    // image spans first, then audio spans. Audio frames reuse `input.image_grid_thw`
    // (unused by the gemma4_unified image path) because the engine only forwards the
    // existing Input fields.
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audio = input.image_grid_thw.has_value() && !input.image_grid_thw->empty();
    if (has_images || has_audio) {
        if (!input.visual_token_ranges.has_value()) {
            throw std::invalid_argument(
                "gemma4_unified text model requires visual_token_ranges with multimodal inputs");
        }
        const size_t image_count = has_images ? input.pixel_values->size() : 0;
        const size_t audio_count = has_audio ? input.image_grid_thw->size() : 0;
        const std::vector<size_t> &all_ranges = input.visual_token_ranges.value();
        if (all_ranges.size() != 2 * (image_count + audio_count)) {
            throw std::invalid_argument(
                "gemma4_unified text model visual_token_ranges must hold [start, end) for every "
                "image followed by every audio segment");
        }
        if (has_images) {
            if (image_projection == nullptr) {
                throw std::invalid_argument(
                    "gemma4_unified text model requires the image projection for pixel_values input");
            }
            if (!input.tgt_sizes.has_value()) {
                throw std::invalid_argument(
                    "gemma4_unified text model requires tgt_sizes (image position ids) with pixel_values");
            }
            const std::vector<size_t> image_ranges(
                all_ranges.begin(), all_ranges.begin() + static_cast<std::ptrdiff_t>(2 * image_count));
            splice_image_embeddings(
                runtime, hidden_states, input.pixel_values.value(), input.tgt_sizes.value(),
                image_ranges, *image_projection, input.image_req_ids);
        }
        if (has_audio) {
            if (audio_projection == nullptr) {
                throw std::invalid_argument(
                    "gemma4_unified text model requires the audio projection for audio input");
            }
            const std::vector<size_t> audio_ranges(
                all_ranges.begin() + static_cast<std::ptrdiff_t>(2 * image_count), all_ranges.end());
            splice_audio_embeddings(
                runtime, hidden_states, input.image_grid_thw.value(), audio_ranges, *audio_projection);
        }
    }
    hidden_states = forward_hidden(positions, hidden_states, forward_context);

    // Same packed-prefill last-token gathering convention as TextCausalLM: when
    // `input_offsets` is present (it is not part of ForwardContext metadata), only the
    // last hidden position of each request is passed to lm_head/softcap. This keeps the
    // [num_requests, vocab_size] logits buffer bounded for long prompts.
    Tensor lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const Tensor &offsets = input.input_offsets.value();
        if (!offsets || offsets->device() != runtime.device() || offsets->ndim() != 1
            || offsets->dtype() != DataType::kInt32) {
            throw std::invalid_argument("gemma4_unified text model requires 1-D int32 input_offsets on the runtime device");
        }
        if (offsets->numel() == 0) {
            throw std::invalid_argument("gemma4_unified text model input_offsets must be nonempty");
        }
        const size_t num_requests = offsets->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            if (num_requests == 0) {
                throw std::invalid_argument("gemma4_unified text model packed prefill requires at least one request");
            }
            const auto device = runtime.device().type();
            Tensor end_offsets = offsets->narrow({{0, 1, num_requests}});
            Tensor last_token_positions = Tensor::empty(runtime, end_offsets->shape(), end_offsets->dtype());
            execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(device), end_offsets, last_token_shift_, last_token_positions);
            INFINILM_TRACE_OP(Add, last_token_positions);

            const auto hidden_shape = hidden_states->shape();
            Tensor packed_hidden = hidden_states->view({hidden_shape[1], hidden_shape[2]});
            Tensor gathered = Tensor::empty(
                runtime, {num_requests, hidden_shape[2]}, packed_hidden->dtype());
            execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(device),
                last_token_positions, packed_hidden, gathered);
            INFINILM_TRACE_OP(Embedding, gathered);
            lm_head_input = gathered->view({1, num_requests, hidden_shape[2]});
        }
    }
    return logits_from_hidden(runtime, lm_head_input);
}

void Gemma4UnifiedTextModel::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    ::infinilm::backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    if (cache_config == nullptr) {
        forward_context.kv_cache_vec.clear();
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_backend_cache_config(cache_config, attention_backend);
    cache::validate_cache_runtime(runtime, rank_info);
    forward_context.kv_cache_vec.clear();
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        forward_context.kv_cache_vec = allocate_kv_cache_tensors(
            runtime, rank_info, cache_config, config_, model_config_, attention_backend);
        return;
    }

    // STATIC_ATTN: use one uniform cache_len across every layer so the worker's
    // cross-layer static cache layout check (same size(1)/size(3)) passes (c1 in M2
    // report), while the sliding-window semantics stay in each AttentionLayer's
    // window_size={sliding_window - 1, 0}. M2's allocator receives a uniform-length
    // config view; its per-layer shape/dtype/TP layout is unchanged.
    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    if (static_config == nullptr) {
        throw std::runtime_error(
            "infinilm::models::gemma4_unified::Gemma4UnifiedTextModel::reset_cache: "
            "invalid static kv cache config type");
    }
    const size_t configured_len = static_config->max_cache_len();
    const bool explicit_len = configured_len != 0
                           && configured_len != std::numeric_limits<Size>::max();
    const size_t unified_cache_len = explicit_len ? configured_len : kDefaultGemma4KvCacheLength;
    if (unified_cache_len == 0) {
        throw std::invalid_argument(
            "infinilm::models::gemma4_unified::Gemma4UnifiedTextModel::reset_cache: "
            "cache length must be positive");
    }
    if (rope_cache_ && unified_cache_len > rope_cache_->max_positions) {
        throw std::invalid_argument(
            "infinilm::models::gemma4_unified::Gemma4UnifiedTextModel::reset_cache: "
            "static cache length "
            + std::to_string(unified_cache_len)
            + " exceeds the RoPE table length " + std::to_string(rope_cache_->max_positions));
    }
    Gemma4UnifiedConfig uniform_config = config_;
    uniform_config.sliding_window = unified_cache_len;
    const cache::StaticKVCacheConfig uniform_cache_config(
        static_config->max_batch_size(), unified_cache_len);
    forward_context.kv_cache_vec = allocate_kv_cache_tensors(
        runtime, rank_info, &uniform_cache_config, uniform_config, model_config_, attention_backend);
}

} // namespace infinilm::models::gemma4_unified
