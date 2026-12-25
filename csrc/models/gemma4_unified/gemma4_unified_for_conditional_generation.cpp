#include "gemma4_unified_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../global_state/forward_context.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <utility>

namespace infinilm::models::gemma4_unified {

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    (void)ep_config;
    if (rank_info.pp_size != 1) {
        throw std::invalid_argument("gemma4_unified requires pipeline parallelism size 1");
    }
    try {
        model_config_ = std::move(model_config);
        config_ = Gemma4UnifiedConfig::from_model_config(*model_config_);

        language_model_ = std::make_shared<Gemma4UnifiedTextModel>(
            runtime, model_config_, config_, rank_info, attention_backend);
        // HF `Gemma4UnifiedForConditionalGeneration` state_dict prefix for the text
        // backbone is `model.language_model.*`; binding with the dotted child key
        // keeps every internal weight key aligned with the HF checkpoint.
        this->bind_child("model.language_model", language_model_);
        // M5: HF `Gemma4UnifiedModel.embed_vision` (Gemma4UnifiedVisionEmbedder); its
        // weights live under `model.embed_vision.*` (on-disk aliases handled by the remapper).
        embed_vision_ = this->bind_child(
            "model.embed_vision",
            std::make_shared<Gemma4UnifiedImageProjection>(
                runtime, model_config_, config_, rank_info));
        // M6: HF `Gemma4UnifiedModel.embed_audio` (Gemma4UnifiedMultimodalEmbedder for the
        // audio config, reusing the shared embedder); its single weight lives under
        // `model.embed_audio.embedding_projection.weight`.
        embed_audio_ = this->bind_child(
            "model.embed_audio",
            std::make_shared<Gemma4UnifiedAudioProjection>(
                runtime, model_config_, config_, rank_info));
        // HF `lm_head.weight` is tied to `model.language_model.embed_tokens.weight`;
        // the head shares the embedding tensor storage (no second allocation), and
        // is exposed at top level so its key is exactly `lm_head.weight`.
        lm_head_ = this->bind_child("lm_head", language_model_->lm_head());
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

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!language_model_) {
        throw std::runtime_error("gemma4_unified model is not initialized");
    }
    infinilm::runtime::Tensor logits = language_model_->forward(input, forward_context, embed_vision_.get(), embed_audio_.get());
    // HF `Gemma4UnifiedForConditionalGeneration.forward` returns `hidden_states=None`
    // unless hidden state capture is requested; leave the optional field empty.
    return {std::move(logits), infinilm::runtime::Tensor()};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        cache_config_.reset();
    } else {
        cache::validate_cache_runtime(forward_context.require_runtime(), rank_info);
        cache_config_ = cache_config->unique_copy();
    }
    if (!language_model_) {
        forward_context.kv_cache_vec.clear();
        return;
    }
    language_model_->reset_cache(cache_config, forward_context, attention_backend, rank_info);
}

} // namespace infinilm::models::gemma4_unified

namespace {

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);

} // namespace
