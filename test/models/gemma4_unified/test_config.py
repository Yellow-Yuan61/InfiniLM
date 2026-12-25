"""Configuration contract tests for ``model_type = "gemma4_unified"``.

These tests never download weights. They build a native HuggingFace
``gemma4_unified`` config locally with transformers and also assert the static
contract of ``csrc/models/gemma4_unified/gemma4_unified_config.cpp`` so the C++
parser is guarded even when the native ``_infinilm`` extension is unavailable.
"""

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO_ROOT / "csrc" / "models" / "gemma4_unified"
CONFIG_CPP = MODEL_DIR / "gemma4_unified_config.cpp"
CONFIG_HPP = MODEL_DIR / "gemma4_unified_config.hpp"


def _strip_cpp_comments(source: str) -> str:
    source = re.sub(
        r"/\*.*?\*/",
        lambda match: "\n" * match.group(0).count("\n"),
        source,
        flags=re.S,
    )
    return re.sub(r"//[^\n]*", "", source)


def _build_hf_full_config(tmp_path: Path) -> dict:
    """Write and reload the native 48-layer HF config.json (no weights)."""
    pytest.importorskip("transformers")
    from transformers.models.gemma4_unified import configuration_gemma4_unified as hf

    text_config = hf.Gemma4UnifiedTextConfig(
        vocab_size=262144,
        hidden_size=3840,
        intermediate_size=15360,
        num_hidden_layers=48,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        global_head_dim=512,
        num_global_key_value_heads=1,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        sliding_window=1024,
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
    )
    vision_config = hf.Gemma4UnifiedVisionConfig()
    audio_config = hf.Gemma4UnifiedAudioConfig()
    config = hf.Gemma4UnifiedConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
    )
    config.save_pretrained(tmp_path)
    return json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))


def test_hf_native_48_layer_config_shape(tmp_path):
    config = _build_hf_full_config(tmp_path)

    assert config["model_type"] == "gemma4_unified"
    text_config = config["text_config"]
    assert text_config["num_hidden_layers"] == 48
    assert len(text_config["layer_types"]) == 48
    assert text_config["layer_types"][-1] == "full_attention"
    full_layers = [
        index
        for index, layer_type in enumerate(text_config["layer_types"])
        if layer_type == "full_attention"
    ]
    assert full_layers == [5, 11, 17, 23, 29, 35, 41, 47]

    # HF 5.22.1 serializes global_head_dim / num_global_key_value_heads as
    # zero-padded per_layer_config keys on every full_attention layer, not as
    # top-level text_config keys.
    assert "global_head_dim" not in text_config
    assert "num_global_key_value_heads" not in text_config
    per_layer = text_config["per_layer_config"]
    assert list(per_layer.keys()) == ["05", "11", "17", "23", "29", "35", "41", "47"]
    for entry in per_layer.values():
        assert entry == {"head_dim": 512, "num_key_value_heads": 1}

    # Two independent RoPE sets must stay separate after serialization.
    rope = text_config["rope_parameters"]
    assert set(rope) == {"sliding_attention", "full_attention"}
    assert rope["sliding_attention"] == {
        "rope_type": "default",
        "rope_theta": 10000.0,
    }
    assert rope["full_attention"] == {
        "rope_type": "proportional",
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
    }

    assert text_config["attention_k_eq_v"] is True
    assert text_config["tie_word_embeddings"] is True
    assert text_config["hidden_activation"] == "gelu_pytorch_tanh"
    assert text_config["max_position_embeddings"] == 262144
    assert text_config["final_logit_softcapping"] == 30.0
    # HF defaults for the three switches the C++ config rejects if enabled.
    assert text_config["attention_bias"] is False
    assert text_config["num_kv_shared_layers"] == 0
    assert text_config["use_double_wide_mlp"] is False

    # HF omits fields the architecture treats as implicit defaults.
    assert "num_soft_tokens" not in config["vision_config"]
    assert config["audio_config"]["audio_embed_dim"] == 640
    assert "audio_samples_per_token" not in config["audio_config"]


def test_hf_default_vision_and_audio_fields_match_cpp_defaults():
    pytest.importorskip("transformers")
    from transformers.models.gemma4_unified import configuration_gemma4_unified as hf

    vision = hf.Gemma4UnifiedVisionConfig().to_dict()
    audio = hf.Gemma4UnifiedAudioConfig().to_dict()
    assert vision["patch_size"] == 16
    assert vision["pooling_kernel_size"] == 3
    assert vision["mm_embed_dim"] == 3840
    assert vision["output_proj_dims"] == 3840
    assert vision["mm_posemb_size"] == 1120
    assert "num_soft_tokens" not in vision
    assert audio["audio_embed_dim"] == 640
    assert "audio_samples_per_token" not in audio


def test_hf_layer_types_length_and_value_validation():
    pytest.importorskip("transformers")
    from transformers.models.gemma4_unified import configuration_gemma4_unified as hf

    with pytest.raises(Exception, match="must be equal to the number of `layer_types`"):
        hf.Gemma4UnifiedTextConfig(
            num_hidden_layers=48,
            layer_types=["sliding_attention"],
        )

    # Keep the bad value off the last layer: HF forces the last layer to
    # full_attention before the entry validator runs.
    bad_types = ["bad_layer_type"] + ["sliding_attention"] * 46 + ["full_attention"]
    with pytest.raises(Exception, match="The `layer_types` entries must be in"):
        hf.Gemma4UnifiedTextConfig(
            num_hidden_layers=48,
            layer_types=bad_types,
        )


def test_cpp_config_parser_source_contract_static():
    """Static guard for the C++ parser when native code cannot be built here."""
    header_raw = CONFIG_HPP.read_text(encoding="utf-8")
    header = _strip_cpp_comments(header_raw)
    source = _strip_cpp_comments(CONFIG_CPP.read_text(encoding="utf-8"))

    # Per-layer overrides are authoritative and only valid on full_attention layers.
    assert "read_per_layer_full_geometry" in source
    assert "points to a sliding_attention layer" in source
    assert "is missing an entry for full_attention layer" in source
    assert "conflicts with per_layer_config full_attention head_dim" in source
    assert (
        "conflicts with per_layer_config full_attention num_key_value_heads" in source
    )
    assert "must define num_key_value_heads when attention_k_eq_v is true" in source
    assert (
        "full_attention layers must agree on head_dim and num_key_value_heads" in source
    )

    # Zero-padded decimal layer keys ("05") are parsed as decimal indices.
    parse_fn = source.split("size_t parse_layer_index", 1)[1].split(
        "struct FullLayerGeometry", 1
    )[0]
    assert "c < '0' || c > '9'" in parse_fn
    assert "value >= num_layers" in parse_fn

    # num_soft_tokens is optional at parse time and defaults to 280.
    assert 'read_optional_positive_size(vision, "num_soft_tokens", 280' in source
    assert "vision.num_soft_tokens == 0" in source

    # layer_types length and enum values are validated twice (parse + validate).
    assert source.count("layer_types.size() != config.num_hidden_layers") >= 1
    assert source.count("layer_types size must equal num_hidden_layers") >= 2
    assert "has unsupported layer_type" in source

    # Two RoPE sets are separate structs / members and parsed from separate keys.
    assert "Gemma4RopeParameters sliding_rope" in header
    assert "Gemma4RopeParameters full_rope" in header
    assert 'read_rope_parameters(rope_parameters, "sliding_attention"' in source
    assert 'read_rope_parameters(rope_parameters, "full_attention"' in source
    assert "sliding_rope.partial_rotary_factor != 1.0" in source
    assert "full_rope.rope_type != Gemma4RopeType::kProportional" in source

    # Other hard validation clauses (invalid values are rejected).
    assert 'hidden_activation != "gelu_pytorch_tanh"' in source
    assert "if (!attention_k_eq_v)" in source
    assert "if (!tie_word_embeddings)" in source
    assert "final_logit_softcapping <= 0.0" in source
    assert "rms_norm_eps <= 0.0" in source
    assert (
        "vision dimensions must be positive" in source
        or "vision_config dimensions must be positive" in source
    )
    assert "audio_config dimensions must be positive" in source
    assert "is outside [0, vocab_size)" in source or "outside [0, vocab_size)" in source

    # max_position_embeddings is metadata only: stored and checked for zero only.
    assert source.count("max_position_embeddings") == 4
    assert "max_position_embeddings must be positive metadata" in source
    for cpp in MODEL_DIR.glob("*.cpp"):
        if cpp == CONFIG_CPP:
            continue
        code = _strip_cpp_comments(cpp.read_text(encoding="utf-8"))
        assert "max_position_embeddings" not in code, cpp.name

    # create_gemma4_unified_model_config validates and returns the shared config
    # without writing flattened fields back into it.
    factory = source.split("create_gemma4_unified_model_config(", 1)[1]
    assert "const Gemma4UnifiedConfig validated_config" in factory
    assert "from_model_config(*model_config)" in factory
    assert "return model_config;" in factory
    assert "without mutating" in header_raw


def test_config_cpp_does_not_reference_native_extension():
    """The parser is pure JSON validation; no native runtime is required here."""
    source = _strip_cpp_comments(CONFIG_CPP.read_text(encoding="utf-8"))
    assert "infinilm::runtime" not in source
    assert "infinicore" not in source
    assert "infinilm_model.hpp" not in source


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
