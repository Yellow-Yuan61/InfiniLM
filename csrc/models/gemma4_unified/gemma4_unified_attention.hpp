#pragma once

// Gemma 4 Unified text attention and heterogeneous KV cache allocation (M2).
//
// ======================= Frozen interface contract (for M3 / M4) =======================
//
// Namespace: `infinilm::models::gemma4_unified`.
//
// Layer selection
//   `config.layer_type(layer_idx)` selects one of two paths:
//   * kSlidingAttention (head_dim = config.head_dim = 256,
//     num_kv_heads = config.num_key_value_heads = 8, causal left window
//     `config.sliding_window` = 1024 -> AttentionLayer window {sliding_window - 1, 0};
//     RoPE: default theta=1e4, full-dimension rotation (256);
//     projection: fused QKVParallelLinear "q_proj"/"k_proj"/"v_proj").
//   * kFullAttention (head_dim = config.global_head_dim = 512,
//     num_kv_heads = config.num_global_key_value_heads = 1, global causal window {-1, -1};
//     RoPE: proportional theta=1e6 partial_rotary_factor=0.25 -> 64 active pairs (128 dims);
//     projection: separate q_proj / k_proj, and the k_proj output is reused as the
//     value-projection input (`attention_k_eq_v`), matching HF where `v_proj is None`).
//
// Attention scaling is 1.0 (HF `Gemma4UnifiedTextAttention.scaling = 1.0`), not
// 1/sqrt(head_dim): the q_norm / k_norm RMSNorms already stabilize the dot product.
//
// Constructor
//   Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
//                          std::shared_ptr<infinilm::config::ModelConfig> model_config,
//                          const Gemma4UnifiedConfig &config,
//                          size_t layer_idx,
//                          const engine::distributed::RankInfo &rank_info,
//                          ::infinilm::backends::AttentionBackend attention_backend,
//                          std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache);
//   * `model_config` is used read-only for dtype / quantization scheme /
//     `text_config.attention_bias` / KV quant scheme. Nothing is written back.
//   * `rope_cache` is shared by all 48 layers: M3 must build it once with
//     `build_gemma4_unified_rope_cache(runtime, config, dtype, max_positions)` and
//     pass it to every layer (tables are host-computed once at construction).
//
// Forward
//   infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
//                                     const infinilm::runtime::Tensor &hidden_states,
//                                     infinilm::global_state::ForwardContext &forward_context) const;
//   Same signature and shapes as `Qwen3Attention`:
//   * STATIC_ATTN: hidden_states [batch, seq, hidden_size], positions int64 [batch, seq]
//     or [seq] with batch == 1; returns [batch, seq, hidden_size].
//   * PAGED_ATTN / FLASH_ATTN: hidden_states [1, seq, hidden_size], positions int64 [seq]
//     or [1, seq]; returns [1, seq, hidden_size].
//   The runtime is taken from `forward_context.require_runtime()`.
//
// Weight names (relative to this module; these are the checkpoint-required keys M4 maps
// HF names onto):
//   always:                 `q_norm.weight` [head_dim], `k_norm.weight` [head_dim],
//                           `o_proj.weight` [hidden_size, num_heads * head_dim]
//   iff attention_bias:     `q_proj.bias`, `k_proj.bias`, (`v_proj.bias` sliding only),
//                           `o_proj.bias`
//   sliding_attention:      `q_proj.weight`, `k_proj.weight`, `v_proj.weight`
//                           (each [local_out, hidden_size], fused inside one QKV buffer)
//   full_attention:         `q_proj.weight`, `k_proj.weight` only.
//                           There is NO `v_proj.*` weight on full layers: the k_proj
//                           output feeds both the K branch (k_norm + RoPE) and the V
//                           branch (v_norm without scale), as in HF.
//   `v_norm` is parameter-free in HF (`with_scale=False`) and has no checkpoint key; its
//   constant-ones buffer is a non-checkpoint member of this class.
//
// KV cache layout (`forward_context.kv_cache_vec[layer_idx]` consumed by AttentionLayer)
//   `allocate_kv_cache_tensors(...)` returns a vector of length `num_hidden_layers`
//   (entries outside this rank's pipeline stage are null, like the default allocator).
//   Every non-null entry is a canonical 5-D KV tensor whose dim 0 is [K, V]:
//   * STATIC_ATTN: shape {2, max_batch_size, local_kv_heads, cache_len, head_dim}
//     - sliding layers: cache_len = min(explicit max_cache_len, sliding_window) or
//       sliding_window (window-capacity allocation);
//     - full layers: cache_len = explicit max_cache_len, or kDefaultKvCacheLength (8192)
//       when the config leaves it unbounded. `max_position_embeddings` is never used.
//   * PAGED_ATTN / FLASH_ATTN: shape {2, num_blocks, block_size, local_kv_heads, head_dim}
//     (block pool shared by all layers; see the allocation notes in the .cpp).
//   Both K and V slots are physically allocated on every layer: HF computes
//   `K = RoPE(k_norm(k_proj(x)))` and `V = v_norm(k_proj(x))` (or v_proj(x)) so the K
//   and V tensors differ even when `attention_k_eq_v` shares the projection; a K-only
//   cache would corrupt attention.
//
// Cache / host policy
//   * No shared framework file is modified; `csrc/layers/`, `csrc/cache/` are untouched.
//   * RoPE tables are computed on the host once and uploaded at construction; they are
//     constants, not per-step CPU computation. Token data never leaves the device.
//
// Known engine-level constraints (outside M2's allowed edit scope; see M2_executor.md)
//   * `backends::AttentionLayer` consumes `kv_cache_vec[i]` as a 5-D [K, V] tensor and
//     indexes static caches by absolute position. Static sliding layers allocated with
//     `cache_len = sliding_window` therefore only work while total length <= window
//     (no ring-buffer modulo in the shared backend).
//   * `rank_worker.cpp` static decode/prefill metadata checks require every non-null
//     layer cache to share `size(1)` and `size(3)`; heterogeneous static cache lengths
//     (1024 sliding vs kDefaultGemma4KvCacheLength full) conflict with that check.
//   * M3 should override `supports_kv_only_prepare()` to true so the worker attaches
//     `attn_metadata.static_prefill_host` needed by finite-window static prefill.
//   * Prefill/decode on core-cached devices also relies on the AttentionLayer backends
//     being able to serve head_dim 512 for the global layers (InfiniOps base validation
//     caps regular MHA head_dim at 256; see the unverified-items list in the report).
// =======================================================================================

#include "../../backends/attention_backends.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/dtype.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::layers::attention {
class AttentionLayer;
}

namespace infinilm::models::gemma4_unified {

/// Default capacity (in positions) for full-attention KV caches when the cache config
/// leaves `max_cache_len` unbounded, and default host RoPE table length. This is a
/// fixed, bounded constant: `max_position_embeddings` (262144) is never used for
/// any allocation. Callers serving longer sequences must pass an explicit cache
/// length and a matching `build_gemma4_unified_rope_cache(..., max_positions)`.
inline constexpr size_t kDefaultGemma4KvCacheLength = 8192;
inline constexpr size_t kDefaultGemma4RopeTablePositions = kDefaultGemma4KvCacheLength;

/// Host-computed RoPE cos/sin tables shared by all gemma4_unified attention layers.
///
/// Row layout of each table matches InfiniOps `RotaryEmbedding` with `is_neox=true`:
/// row[pos] = [ cos_0 .. cos_{D/2-1} | sin_0 .. sin_{D/2-1} ], width D = head_dim.
/// * sliding_cos_sin: [max_positions, config.head_dim], default theta, full rotation.
/// * full_cos_sin:    [max_positions, config.global_head_dim], proportional theta=1e6,
///   partial_rotary_factor=0.25: inv_freq has 64 non-zero entries computed with the
///   full 512 exponent denominator, padded with zeros so the remaining pairs have
///   cos=1 / sin=0 (exact identity pass-through).
struct Gemma4UnifiedRopeCache {
    std::shared_ptr<infinilm::runtime::Runtime> runtime_owner;
    infinilm::runtime::Tensor sliding_cos_sin;
    infinilm::runtime::Tensor full_cos_sin;
    size_t max_positions{0};

    /// Throws unless this cache was built on `runtime` and stays on its device.
    void require_owner(infinilm::runtime::Runtime &runtime) const;
};

/// Builds both cos/sin tables on the host once and uploads them to `runtime`'s device.
/// `dtype` must be float32, float16 or bfloat16 (the model dtype).
std::shared_ptr<const Gemma4UnifiedRopeCache> build_gemma4_unified_rope_cache(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const infinilm::runtime::DataType &dtype,
    size_t max_positions = kDefaultGemma4RopeTablePositions);

/// Allocates the per-layer heterogeneous KV cache consumed by `AttentionLayer` through
/// `forward_context.kv_cache_vec[layer_idx]`.
///
/// * Returns `{}` when `cache_config == nullptr`.
/// * Otherwise returns `config.num_hidden_layers` entries, with null entries for layers
///   outside this rank's pipeline stage (same convention as the default allocator).
/// * Shapes, dtype (`model_config->get_kv_cache_dtype()`), zero-initialisation and
///   window-capacity sizing follow the contract in the file header.
/// * Allocation is model-local: `csrc/cache/` is reused as-is and never modified.
///   See the implementation notes for the engine-level constraints that still assume
///   uniform cache shapes across layers.
std::vector<infinilm::runtime::Tensor> allocate_kv_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    backends::AttentionBackend attention_backend);

/// Gemma 4 Unified text attention layer (one decoder layer's self-attention).
class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    /// See the frozen interface contract above for every parameter's role.
    Gemma4UnifiedAttention(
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

    /// Includes the fused QKV projection owner so post-load weight processing reaches it
    /// (its split q_proj/k_proj/v_proj weights are registered on this module).
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }

    size_t layer_idx() const { return layer_idx_; }
    size_t num_heads() const { return num_attention_heads_; }
    size_t num_kv_heads() const { return num_key_value_heads_; }
    size_t head_dim() const { return head_dim_; }
    size_t hidden_size() const { return hidden_size_; }
    Gemma4LayerType layer_type() const { return layer_type_; }
    bool is_sliding_layer() const { return layer_type_ == Gemma4LayerType::kSlidingAttention; }

private:
    infinilm::runtime::Tensor forward_static_(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_paged_(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    /// Projects hidden_states with the layer-appropriate path, then applies per-head
    /// q_norm / k_norm and parameter-free v_norm. Outputs are 3-D (contiguous, normed,
    /// not yet rotated): [token_count, heads, head_dim].
    void project_qkv_(
        infinilm::runtime::Runtime &runtime,
        infinilm::runtime::Tensor &hidden_states_mutable,
        size_t token_count,
        infinilm::runtime::Tensor &q_heads,
        infinilm::runtime::Tensor &k_heads,
        infinilm::runtime::Tensor &v_heads) const;

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    /// Constant-ones buffer for the parameter-free v_norm (not a checkpoint weight).
    infinilm::runtime::Tensor v_norm_weight_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    std::shared_ptr<const Gemma4UnifiedRopeCache> rope_cache_;

    ::infinilm::backends::AttentionBackend attention_backend_;
    Gemma4LayerType layer_type_;
    size_t layer_idx_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    size_t hidden_size_;
    size_t head_dim_;
    double rms_norm_eps_;
    infinilm::runtime::Device device_;
    /// Non-owning worker-owned Runtime lifetime, checked on every forward.
    infinilm::runtime::Runtime *construction_owner_ = nullptr;

    // For off-line KV cache quantization (empty tensors for KVQuantAlgo::NONE).
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;
};

} // namespace infinilm::models::gemma4_unified
