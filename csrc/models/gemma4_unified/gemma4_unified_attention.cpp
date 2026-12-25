#include "gemma4_unified_attention.hpp"

#include "../../config/model_config.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../parallel/topology.hpp"
#include "../../utils.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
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

constexpr size_t kRopeNoLimit = std::numeric_limits<Size>::max();

size_t checked_table_numel(size_t rows, size_t row_width) {
    if (rows == 0 || row_width == 0) {
        throw std::invalid_argument("gemma4_unified RoPE table dimensions must be positive");
    }
    if (rows > kRopeNoLimit / row_width) {
        throw std::length_error("gemma4_unified RoPE table size overflows");
    }
    return rows * row_width;
}

/// Reads the floating model dtype from the shared ModelConfig without mutating it.
/// Official configs carry a top-level `torch_dtype`/`dtype`; nested `text_config`
/// is accepted as a fallback for checkpoints that only annotate the text section.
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
    if (dtype_name.empty()) {
        const auto text_it = root.is_object() ? root.find("text_config") : root.end();
        if (text_it != root.end()) {
            dtype_name = find_dtype(*text_it);
        }
    }
    if (dtype_name.empty()) {
        throw std::runtime_error("gemma4_unified attention: no dtype or torch_dtype found in config");
    }
    return ::parse_dtype(dtype_name);
}

/// HF `Gemma4UnifiedTextConfig.attention_bias` defaults to false; honor an explicit
/// boolean in `text_config` (or top level) without modifying the shared ModelConfig.
bool read_attention_bias(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    const auto read_from = [](const nlohmann::json &object, bool &value) -> bool {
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
        value = it->get<bool>();
        return true;
    };
    bool value = false;
    if (root.is_object() && root.contains("text_config") && read_from(root.at("text_config"), value)) {
        return value;
    }
    if (read_from(root, value)) {
        return value;
    }
    return false;
}

/// Uploads host bytes into an already-allocated device tensor. Used only for
/// construction-time constants (RoPE tables, v_norm ones). The host source remains
/// alive until the copy is complete or the owner drain fails closed.
void upload_host_buffer(Runtime &runtime, const Tensor &destination, void *host_data) {
    if (!destination) {
        throw std::invalid_argument("gemma4_unified upload requires an allocated destination");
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

template <typename T>
void fill_constant(std::vector<T> &host, float value) {
    const T converted = ::utils::cast<T, float>(value);
    std::fill(host.begin(), host.end(), converted);
}

Tensor make_constant_tensor(Runtime &runtime, const Shape &shape, const DataType &dtype, float value) {
    size_t numel = 1;
    for (const Size dim : shape) {
        if (dim != 0 && numel > kRopeNoLimit / dim) {
            throw std::length_error("gemma4_unified constant tensor size overflows");
        }
        numel *= dim;
    }
    Tensor result = Tensor::empty(runtime, shape, dtype);
    if (numel == 0) {
        return result;
    }
    if (dtype == DataType::kFloat32) {
        std::vector<float> host(numel);
        fill_constant(host, value);
        upload_host_buffer(runtime, result, host.data());
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> host(numel);
        fill_constant(host, value);
        upload_host_buffer(runtime, result, host.data());
    } else if (dtype == DataType::kFloat16) {
        std::vector<fp16_t> host(numel);
        fill_constant(host, value);
        upload_host_buffer(runtime, result, host.data());
    } else {
        throw std::invalid_argument("gemma4_unified constant tensor dtype must be float32, float16 or bfloat16");
    }
    return result;
}

/// Fills `rows` RoPE table rows in the InfiniOps packed [cos | sin] layout.
///
/// For each position and each pair index j in [0, head_dim/2):
///   cos_j = cos(pos * inv_freq[j]), sin_j = sin(pos * inv_freq[j])
/// stored as row[j] = cos_j and row[head_dim/2 + j] = sin_j.
/// Pairs at or beyond `active_pairs` are fixed to cos = 1, sin = 0 (identity), which
/// is exactly HF's zero-padded proportional inv_freq behaviour.
template <typename T>
void fill_rope_rows(T *host, size_t max_positions, size_t head_dim, size_t active_pairs, const std::vector<float> &inv_freq) {
    const size_t half = head_dim / 2;
    for (size_t pos = 0; pos < max_positions; ++pos) {
        T *row = host + pos * head_dim;
        for (size_t j = 0; j < half; ++j) {
            if (j < active_pairs) {
                const float angle = static_cast<float>(pos) * inv_freq[j];
                row[j] = ::utils::cast<T, float>(std::cos(angle));
                row[half + j] = ::utils::cast<T, float>(std::sin(angle));
            } else {
                row[j] = ::utils::cast<T, float>(1.0f);
                row[half + j] = ::utils::cast<T, float>(0.0f);
            }
        }
    }
}

/// Builds one [max_positions, head_dim] table (row = [cos(D/2) | sin(D/2)]) in the
/// model dtype, following HF's frequency formula:
///   inv_freq[j] = 1 / theta^(2*j / head_dim)   for j < rotary_dim / 2,
///   inv_freq[j] = 0                            otherwise.
///
/// Both Gemma 4 rope sets use this form:
///  * sliding: default theta=1e4, rotary_dim = head_dim = 256 -> 128 active pairs.
///  * full: proportional theta=1e6, rotary_dim = 0.25 * 512 = 128 -> 64 active
///    pairs computed with the FULL head_dim=512 exponent denominator, then zero
///    padded. HF's `_compute_proportional_rope_parameters` builds a length-256
///    inv_freq with 64 non-zero entries and the attention path applies
///    `rotate_half` across the full 512 head dim (pairs (j, j + 256)); the table
///    must therefore be 512 wide. A 128-wide table would make the InfiniOps neox
///    kernel pair (j, j + 64), which does not match HF `rotate_half`.
Tensor build_rope_table(Runtime &runtime,
                        size_t max_positions,
                        size_t head_dim,
                        size_t rotary_dim,
                        double theta,
                        const DataType &dtype) {
    if (head_dim < 2 || head_dim % 2 != 0) {
        throw std::invalid_argument("gemma4_unified RoPE head_dim must be a positive even number");
    }
    if (rotary_dim < 2 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
        throw std::invalid_argument("gemma4_unified RoPE rotary_dim must be an even number in [2, head_dim]");
    }
    if (!std::isfinite(theta) || theta <= 0.0) {
        throw std::invalid_argument("gemma4_unified RoPE theta must be finite and positive");
    }
    const size_t numel = checked_table_numel(max_positions, head_dim);
    const size_t half = head_dim / 2;
    const size_t active_pairs = rotary_dim / 2;
    std::vector<float> inv_freq(half, 0.0f);
    for (size_t j = 0; j < active_pairs; ++j) {
        const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        inv_freq[j] = 1.0f / std::pow(static_cast<float>(theta), exponent);
    }

    Tensor table = Tensor::empty(runtime, {max_positions, head_dim}, dtype);
    if (dtype == DataType::kFloat32) {
        std::vector<float> host(numel);
        fill_rope_rows<float>(host.data(), max_positions, head_dim, active_pairs, inv_freq);
        upload_host_buffer(runtime, table, host.data());
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> host(numel);
        fill_rope_rows<bf16_t>(host.data(), max_positions, head_dim, active_pairs, inv_freq);
        upload_host_buffer(runtime, table, host.data());
    } else if (dtype == DataType::kFloat16) {
        std::vector<fp16_t> host(numel);
        fill_rope_rows<fp16_t>(host.data(), max_positions, head_dim, active_pairs, inv_freq);
        upload_host_buffer(runtime, table, host.data());
    } else {
        throw std::invalid_argument("gemma4_unified RoPE table dtype must be float32, float16 or bfloat16");
    }
    return table;
}

/// Applies one precomputed table to a contiguous [.., heads, head_dim] tensor in place.
///
/// `is_neox = true` matches HF `rotate_half`:
///  * HF: out[i] = x[i]*cos[i] - x[i+D/2]*sin[i],
///        out[i+D/2] = x[i+D/2]*cos[i+D/2] + x[i]*sin[i+D/2],
///    with cos/sin built as cat(freqs, freqs) so cos[i+D/2] == cos[i] and
///    sin[i+D/2] == sin[i] -> pairs (i, i + D/2) ("front half / back half").
///  * InfiniOps CUDA/MetaX RotaryEmbedding kernel (`ApplyRotaryPair`, kIsNeox=true)
///    pairs (x_index = rot_offset, y_index = D/2 + rot_offset), reads
///    cache[rot_offset] as cos and cache[D/2 + rot_offset] as sin, and computes
///    x' = x*cos - y*sin, y' = y*cos + x*sin -> identical to HF.
/// With `is_neox = false` the kernel would pair adjacent dims (2j, 2j+1), i.e. GPT-J
/// style, which is NOT HF `rotate_half`.
void apply_rope_inplace(Runtime &runtime,
                        Tensor &x,
                        const Tensor &positions,
                        const Tensor &cos_sin_cache,
                        size_t head_size) {
    execution::submit<infini::ops::RotaryEmbedding>(
        runtime, execution::RecordingPolicy::AllowHostReplay,
        infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
        positions, x, std::optional<Tensor>{}, cos_sin_cache,
        static_cast<int64_t>(head_size), /*is_neox=*/true, int64_t{0}, false);
    INFINILM_TRACE_OP(RotaryEmbedding, x);
}

size_t checked_token_count(size_t batch_size, size_t seq_len) {
    if (batch_size == 0 || seq_len == 0) {
        throw std::invalid_argument("gemma4_unified attention requires non-empty batch and sequence");
    }
    if (batch_size > kRopeNoLimit / seq_len) {
        throw std::length_error("gemma4_unified attention token count overflows");
    }
    return batch_size * seq_len;
}

} // namespace

void Gemma4UnifiedRopeCache::require_owner(Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (runtime_owner.get() != &runtime) {
        throw std::invalid_argument("gemma4_unified RoPE table cache belongs to another Runtime owner");
    }
    if (!sliding_cos_sin || !full_cos_sin
        || sliding_cos_sin->device() != runtime.device()
        || full_cos_sin->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified RoPE table cache is uninitialized or on another device");
    }
}

std::shared_ptr<const Gemma4UnifiedRopeCache> build_gemma4_unified_rope_cache(
    Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const DataType &dtype,
    size_t max_positions) {
    runtime.assertOwnerThread();
    if (max_positions == 0) {
        throw std::invalid_argument("gemma4_unified RoPE table requires positive max_positions");
    }
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified RoPE table dtype must be float32, float16 or bfloat16");
    }
    auto cache = std::make_shared<Gemma4UnifiedRopeCache>();
    cache->runtime_owner = runtime.shared_from_this();
    cache->max_positions = max_positions;
    // Sliding layers: default theta=1e4, full-dimension rotation of head_dim (256).
    cache->sliding_cos_sin = build_rope_table(
        runtime, max_positions, config.head_dim, config.sliding_rotary_dim(),
        config.sliding_rope.rope_theta, dtype);
    // Full layers: proportional theta=1e6, partial 0.25 -> 128 rotary dims of 512.
    cache->full_cos_sin = build_rope_table(
        runtime, max_positions, config.global_head_dim, config.full_rotary_dim(),
        config.full_rope.rope_theta, dtype);
    return cache;
}

std::vector<Tensor> allocate_kv_cache_tensors(
    Runtime &runtime,
    const engine::distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    backends::AttentionBackend attention_backend) {
    if (cache_config == nullptr) {
        return {};
    }
    cache::validate_backend_cache_config(cache_config, attention_backend);
    cache::validate_cache_runtime(runtime, rank_info);
    if (!model_config) {
        throw std::runtime_error(
            "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: model_config is null");
    }
    if (config.layer_types.size() != config.num_hidden_layers) {
        throw std::invalid_argument(
            "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: layer_types size must equal num_hidden_layers");
    }
    const DataType dtype = model_config->get_kv_cache_dtype();
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument(
            "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: KV cache dtype must be floating");
    }
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const parallel::Topology topology(tp_size, rank_info.pp_size, rank_info.pp_stage);
    const auto [local_layer_begin, local_layer_end] = topology.layer_range(config.num_hidden_layers);

    std::vector<Tensor> kv_cache_vec(config.num_hidden_layers);
    try {
        switch (attention_backend) {
        case backends::AttentionBackend::STATIC_ATTN: {
            const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
            if (static_config == nullptr) {
                throw std::runtime_error(
                    "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: invalid static kv cache config type");
            }
            const size_t max_batch_size = static_config->max_batch_size();
            if (max_batch_size == 0) {
                throw std::invalid_argument(
                    "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: max_batch_size must be positive");
            }
            // Never derive capacity from max_position_embeddings (262144). An explicit
            // caller cache length is honored; otherwise full layers use the bounded
            // default and sliding layers use the sliding window capacity.
            const size_t configured_len = static_config->max_cache_len();
            const bool explicit_len = configured_len != 0
                                   && configured_len != std::numeric_limits<Size>::max();
            const size_t full_cache_len = explicit_len ? configured_len : kDefaultGemma4KvCacheLength;
            const size_t sliding_cache_len = explicit_len
                                               ? std::min(configured_len, config.sliding_window)
                                               : config.sliding_window;
            if (full_cache_len == 0 || sliding_cache_len == 0) {
                throw std::invalid_argument(
                    "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: cache length must be positive");
            }
            for (size_t layer_idx = local_layer_begin; layer_idx < local_layer_end; ++layer_idx) {
                const bool sliding = config.layer_type(layer_idx) == Gemma4LayerType::kSlidingAttention;
                const size_t layer_head_dim = sliding ? config.head_dim : config.global_head_dim;
                const size_t kv_heads = sliding ? config.num_key_value_heads : config.num_global_key_value_heads;
                const size_t cache_len = sliding ? sliding_cache_len : full_cache_len;
                // The per-layer config only carries the capacity; batch/backend type are unchanged.
                const cache::StaticKVCacheConfig layer_config(max_batch_size, cache_len);
                // Layout: {2, max_batch_size, local_kv_heads, cache_len, layer_head_dim};
                // slot 0 is K, slot 1 is V. StaticKVCache applies TP head replication/sharding.
                kv_cache_vec[layer_idx] = cache::StaticKVCache::create_layer_kv_cache(
                    runtime, rank_info,
                    layer_head_dim, layer_head_dim,
                    kv_heads, kv_heads,
                    cache_len, dtype, layer_config);
            }
            break;
        }
        case backends::AttentionBackend::FLASH_ATTN:
        case backends::AttentionBackend::PAGED_ATTN: {
            const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
            if (paged_config == nullptr) {
                throw std::runtime_error(
                    "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: invalid paged kv cache config type");
            }
            if (paged_config->num_blocks() == 0 || paged_config->block_size() == 0) {
                throw std::invalid_argument(
                    "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: paged cache sizes must be positive");
            }
            for (size_t layer_idx = local_layer_begin; layer_idx < local_layer_end; ++layer_idx) {
                const bool sliding = config.layer_type(layer_idx) == Gemma4LayerType::kSlidingAttention;
                const size_t layer_head_dim = sliding ? config.head_dim : config.global_head_dim;
                const size_t kv_heads = sliding ? config.num_key_value_heads : config.num_global_key_value_heads;
                // Layout: {2, num_blocks, block_size, local_kv_heads, layer_head_dim};
                // slot 0 is K, slot 1 is V. The paged pool is shared by every layer because
                // block_tables / slot_mapping are global, so sliding layers cannot shrink
                // their per-layer block count here without scheduler support.
                kv_cache_vec[layer_idx] = cache::PagedKVCache::create_layer_kv_cache(
                    runtime, rank_info,
                    layer_head_dim, layer_head_dim,
                    kv_heads, kv_heads,
                    dtype, *paged_config);
            }
            runtime.syncStream();
            break;
        }
        default:
            throw std::runtime_error(
                "infinilm::models::gemma4_unified::allocate_kv_cache_tensors: Unsupported attention backend: "
                + std::to_string(static_cast<int>(attention_backend)));
        }
    } catch (...) {
        // Completed layer destinations stay alive in kv_cache_vec until this drain.
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
    return kv_cache_vec;
}

Gemma4UnifiedAttention::Gemma4UnifiedAttention(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const Gemma4UnifiedConfig &config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified attention construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Gemma4UnifiedAttention construction resources");
    }
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN
        && attention_backend != ::infinilm::backends::AttentionBackend::PAGED_ATTN
        && attention_backend != ::infinilm::backends::AttentionBackend::FLASH_ATTN) {
        throw std::invalid_argument("Unsupported explicit Attention backend");
    }
    if (!rope_cache) {
        throw std::invalid_argument("gemma4_unified attention requires a shared RoPE table cache");
    }
    if (model_config->get_quant_scheme() != infinilm::quantization::QuantScheme::NONE) {
        throw std::runtime_error("gemma4_unified attention supports dense (unquantized) weights only");
    }

    layer_type_ = config.layer_type(layer_idx);
    layer_idx_ = layer_idx;
    hidden_size_ = config.hidden_size;
    head_dim_ = layer_type_ == Gemma4LayerType::kSlidingAttention ? config.head_dim : config.global_head_dim;
    rms_norm_eps_ = config.rms_norm_eps;
    attention_backend_ = attention_backend;
    device_ = runtime.device();
    construction_owner_ = &runtime;

    const bool sliding = layer_type_ == Gemma4LayerType::kSlidingAttention;
    const size_t total_q_heads = config.num_attention_heads;
    const size_t total_kv_heads = sliding ? config.num_key_value_heads : config.num_global_key_value_heads;
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    if (total_q_heads == 0 || total_kv_heads == 0 || head_dim_ < 2 || head_dim_ % 2 != 0) {
        throw std::invalid_argument("gemma4_unified attention head geometry is invalid");
    }
    if (total_q_heads % tp_size != 0) {
        throw std::invalid_argument("gemma4_unified attention query heads must be divisible by TP");
    }
    if (total_kv_heads >= tp_size ? total_kv_heads % tp_size != 0 : tp_size % total_kv_heads != 0) {
        throw std::invalid_argument("gemma4_unified attention KV head/TP geometry is invalid");
    }
    num_attention_heads_ = total_q_heads / tp_size;
    num_key_value_heads_ = total_kv_heads < tp_size ? 1 : total_kv_heads / tp_size;

    const DataType dtype = resolve_model_dtype(*model_config);
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified attention requires a floating model dtype");
    }
    if (rope_cache->sliding_cos_sin->dtype() != dtype || rope_cache->full_cos_sin->dtype() != dtype) {
        throw std::invalid_argument("gemma4_unified RoPE table dtype must match the model dtype");
    }
    // The RoPE table length is a bounded constant/override; max_position_embeddings
    // is metadata only and is never read here.
    if (rope_cache->max_positions == 0) {
        throw std::invalid_argument("gemma4_unified RoPE table cache has zero positions");
    }

    const bool attention_bias = read_attention_bias(*model_config);
    const size_t q_out_dim = total_q_heads * head_dim_;
    std::vector<int64_t> window_size{-1, -1};
    if (sliding) {
        if (config.sliding_window == 0
            || config.sliding_window > static_cast<size_t>(std::numeric_limits<int>::max() - 127LL)) {
            throw std::invalid_argument("gemma4_unified sliding_window is out of supported range");
        }
        // AttentionLayer expects a finite causal left window {left, 0}; Mistral maps
        // sliding_window tokens inclusive-of-self to left = sliding_window - 1.
        window_size = {static_cast<int64_t>(config.sliding_window) - 1, 0};
    }

    auto quantization_method = model_config->get_quantization_method();
    const auto kv_scheme = model_config->get_kv_quant_scheme();
    const auto register_fn = [this](const std::string &name, infinilm::weights::Weight parameter) {
        this->bind_weight(name, std::move(parameter));
    };
    try {
        q_norm_ = this->bind_child(
            "q_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        k_norm_ = this->bind_child(
            "k_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        // v_norm is parameter-free in HF (`with_scale=False`); keep its ones buffer
        // outside the checkpoint weight tree.
        v_norm_weight_ = make_constant_tensor(runtime, {head_dim_}, dtype, 1.0f);

        if (sliding) {
            // Fused QKV is split into checkpoint-visible q_proj/k_proj/v_proj weights
            // registered directly on this module.
            qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size_, head_dim_, total_q_heads, total_kv_heads,
                "q_proj", "k_proj", "v_proj", register_fn, quantization_method,
                attention_bias, dtype, rank_info);
        } else {
            // attention_k_eq_v: HF full-attention layers have no v_proj. q_proj and
            // k_proj are separate children; k_proj's output feeds both K and V branches.
            q_proj_ = this->bind_child(
                "q_proj", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                              runtime, hidden_size_, q_out_dim, attention_bias, dtype,
                              static_cast<Size>(rank_info.tp_rank), tp_size,
                              static_cast<int>(total_q_heads)));
            // A single KV head cannot be sharded across TP ranks; replicate it instead.
            const bool replicate_k = total_kv_heads < tp_size;
            const Size k_tp_rank = replicate_k ? 0 : static_cast<Size>(rank_info.tp_rank);
            const Size k_tp_size = replicate_k ? 1 : tp_size;
            k_proj_ = this->bind_child(
                "k_proj", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                              runtime, hidden_size_, total_kv_heads * head_dim_, attention_bias, dtype,
                              k_tp_rank, k_tp_size, static_cast<int>(total_kv_heads)));
        }
        o_proj_ = this->bind_child(
            "o_proj", std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                          runtime, q_out_dim, hidden_size_, quantization_method, attention_bias, dtype,
                          rank_info.tp_rank, rank_info.tp_size, rank_info.comm));

        infinilm::layers::attention::init_kv_cache_quant_params(
            runtime, register_fn, kv_cache_k_scale_, kv_cache_v_scale_, kv_scheme);
        // Reuse the shared AttentionLayer/backends unchanged; scale is 1.0 per HF.
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, /*scale=*/1.0f, num_key_value_heads_, layer_idx_,
            kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_, kv_scheme, window_size);
        rope_cache_ = std::move(rope_cache);
        rope_cache_->require_owner(runtime);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Gemma4UnifiedAttention::project_qkv_(
    Runtime &runtime,
    Tensor &hidden_states_mutable,
    size_t token_count,
    Tensor &q_heads,
    Tensor &k_heads,
    Tensor &v_heads) const {
    Tensor q_raw_heads;
    Tensor k_raw_heads;
    Tensor v_raw_heads;
    if (layer_type_ == Gemma4LayerType::kSlidingAttention) {
        if (!qkv_proj_) {
            throw std::logic_error("gemma4_unified sliding attention is missing qkv_proj");
        }
        auto split = qkv_proj_->forward_split(runtime, hidden_states_mutable);
        q_raw_heads = std::get<0>(split)->view({token_count, num_attention_heads_, head_dim_});
        k_raw_heads = std::get<1>(split)->view({token_count, num_key_value_heads_, head_dim_});
        v_raw_heads = std::get<2>(split)->view({token_count, num_key_value_heads_, head_dim_});
    } else {
        if (!q_proj_ || !k_proj_) {
            throw std::logic_error("gemma4_unified full attention is missing q_proj/k_proj");
        }
        auto q_proj_out = q_proj_->forward(runtime, hidden_states_mutable);
        auto k_proj_out = k_proj_->forward(runtime, hidden_states_mutable);
        q_raw_heads = q_proj_out->view({token_count, num_attention_heads_, head_dim_});
        k_raw_heads = k_proj_out->view({token_count, num_key_value_heads_, head_dim_});
        // attention_k_eq_v: V projection input is the pre-norm k_proj output.
        v_raw_heads = k_proj_out->view({token_count, num_key_value_heads_, head_dim_});
    }

    // Per-head RMSNorm: normalizes the last dimension (head_dim) over every
    // (token, head) row, i.e. the [token_count * heads, head_dim] logical row view.
    // Passing the strided 3-D view lets the InfiniOps RmsNorm kernel consume fused QKV
    // slices directly (same pattern as Qwen3Attention) without copying or Cat.
    q_heads = q_norm_->forward(runtime, q_raw_heads);
    k_heads = k_norm_->forward(runtime, k_raw_heads);

    // Parameter-free v_norm (RMSNorm with constant ones weight, eps = rms_norm_eps).
    // Applied to the raw V (or raw shared k_proj output for full layers) BEFORE K's
    // k_norm/RoPE matter: k_norm returns a new tensor, so v_raw_heads still aliases
    // the unmodified projection output.
    v_heads = Tensor::empty(runtime, v_raw_heads->shape(), v_raw_heads->dtype());
    execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        v_raw_heads, v_norm_weight_, static_cast<float>(rms_norm_eps_), v_heads);
    INFINILM_TRACE_OP(RMSNorm, v_heads);
}

Tensor Gemma4UnifiedAttention::forward(
    const Tensor &positions,
    const Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("gemma4_unified attention forward Runtime differs from construction owner");
    }
    if (!positions || !hidden_states) {
        throw std::invalid_argument("gemma4_unified attention requires positions and hidden_states");
    }
    if (runtime.device() != device_ || positions->device() != runtime.device()
        || hidden_states->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified attention Runtime/input/positions devices differ");
    }
    if (hidden_states->ndim() != 3 || hidden_states->size(2) != hidden_size_) {
        throw std::invalid_argument("gemma4_unified attention expects [batch, sequence, hidden_size]");
    }
    if (positions->dtype() != DataType::kInt64) {
        throw std::invalid_argument("gemma4_unified attention requires int64 positions");
    }
    rope_cache_->require_owner(runtime);
    if (attention_backend_ == ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

Tensor Gemma4UnifiedAttention::forward_static_(
    const Tensor &position_ids,
    const Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    Tensor hidden_states_mutable = hidden_states;
    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    const size_t token_count = checked_token_count(batch_size, seq_len);

    const auto pos_shape = position_ids->shape();
    Tensor pos_ids_for_rope;
    if (pos_shape.size() == 2) {
        if (pos_shape[0] != batch_size || pos_shape[1] != seq_len) {
            throw std::invalid_argument("gemma4_unified attention: position_ids shape does not match hidden_states");
        }
        pos_ids_for_rope = position_ids->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        if (batch_size != 1 || pos_shape[0] != seq_len) {
            throw std::invalid_argument("gemma4_unified attention: 1-D position_ids requires batch == 1");
        }
        pos_ids_for_rope = position_ids->contiguous(runtime)->view({1, seq_len});
    } else {
        throw std::runtime_error("infinilm::models::gemma4_unified::Gemma4UnifiedAttention: Unexpected position_ids shape");
    }

    Tensor q_heads;
    Tensor k_heads;
    Tensor v_heads;
    project_qkv_(runtime, hidden_states_mutable, token_count, q_heads, k_heads, v_heads);

    auto q_reshaped = q_heads->view({batch_size, seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k_heads->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v_heads->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

    const Tensor &cos_sin_cache = layer_type_ == Gemma4LayerType::kSlidingAttention
                                    ? rope_cache_->sliding_cos_sin
                                    : rope_cache_->full_cos_sin;
    apply_rope_inplace(runtime, q_reshaped, pos_ids_for_rope, cos_sin_cache, head_dim_);
    apply_rope_inplace(runtime, k_reshaped, pos_ids_for_rope, cos_sin_cache, head_dim_);

    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
    return o_proj_->forward(runtime, attn_output);
}

Tensor Gemma4UnifiedAttention::forward_paged_(
    const Tensor &position_ids,
    const Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    Tensor hidden_states_mutable = hidden_states;
    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    if (batch_size != 1) {
        throw std::invalid_argument("gemma4_unified paged attention requires batch size 1");
    }
    const size_t token_count = checked_token_count(batch_size, seq_len);

    const auto pos_shape = position_ids->shape();
    Tensor pos_ids_for_rope;
    if (pos_shape.size() == 2) {
        pos_ids_for_rope = position_ids->narrow({{0, 0, 1}})->contiguous(runtime)->view({pos_shape[1]});
    } else if (pos_shape.size() == 1) {
        pos_ids_for_rope = position_ids->contiguous(runtime);
    } else {
        throw std::runtime_error("infinilm::models::gemma4_unified::Gemma4UnifiedAttention: Unexpected position_ids shape");
    }
    if (pos_ids_for_rope->size(0) != token_count) {
        throw std::invalid_argument("gemma4_unified paged attention position_ids length does not match sequence");
    }

    Tensor q_heads;
    Tensor k_heads;
    Tensor v_heads;
    project_qkv_(runtime, hidden_states_mutable, token_count, q_heads, k_heads, v_heads);

    const Tensor &cos_sin_cache = layer_type_ == Gemma4LayerType::kSlidingAttention
                                    ? rope_cache_->sliding_cos_sin
                                    : rope_cache_->full_cos_sin;
    apply_rope_inplace(runtime, q_heads, pos_ids_for_rope, cos_sin_cache, head_dim_);
    apply_rope_inplace(runtime, k_heads, pos_ids_for_rope, cos_sin_cache, head_dim_);

    auto attn_output = attn_->forward(q_heads, k_heads, v_heads, forward_context);
    return o_proj_->forward(runtime, attn_output);
}

} // namespace infinilm::models::gemma4_unified
