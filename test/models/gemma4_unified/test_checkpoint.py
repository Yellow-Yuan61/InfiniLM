"""Checkpoint remap tests for ``model_type = "gemma4_unified"``.

A tiny 7-layer HuggingFace ``Gemma4UnifiedForConditionalGeneration`` (5 sliding
+ 2 full layers) is created with random weights and saved to a temporary
directory. No pretrained weights are downloaded. The resulting in-memory
(110 keys) and on-disk safetensors (109 keys) state dicts are passed through the
repository's Python remapper and checked against an explicit internal key table.
"""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO_ROOT / "csrc" / "models" / "gemma4_unified"
CHECKPOINT_CPP = MODEL_DIR / "gemma4_unified_checkpoint.cpp"
MODELING_UTILS = REPO_ROOT / "python" / "infinilm" / "modeling_utils.py"

COMMON_LAYER_SUFFIXES = (
    "layer_scalar",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
SLIDING_ONLY_SUFFIXES = ("self_attn.v_proj.weight",)

VISION_INTERNAL_KEYS = frozenset(
    {
        "model.embed_vision.patch_ln1.weight",
        "model.embed_vision.patch_ln1.bias",
        "model.embed_vision.patch_dense.weight",
        "model.embed_vision.patch_dense.bias",
        "model.embed_vision.patch_ln2.weight",
        "model.embed_vision.patch_ln2.bias",
        "model.embed_vision.pos_embedding",
        "model.embed_vision.pos_norm.weight",
        "model.embed_vision.pos_norm.bias",
        "model.embed_vision.multimodal_embedder.embedding_projection.weight",
    }
)
VISION_DISK_ALIASES = {
    "model.vision_embedder.patch_ln1.weight": "model.embed_vision.patch_ln1.weight",
    "model.vision_embedder.patch_ln1.bias": "model.embed_vision.patch_ln1.bias",
    "model.vision_embedder.patch_dense.weight": "model.embed_vision.patch_dense.weight",
    "model.vision_embedder.patch_dense.bias": "model.embed_vision.patch_dense.bias",
    "model.vision_embedder.patch_ln2.weight": "model.embed_vision.patch_ln2.weight",
    "model.vision_embedder.patch_ln2.bias": "model.embed_vision.patch_ln2.bias",
    "model.vision_embedder.pos_embedding": "model.embed_vision.pos_embedding",
    "model.vision_embedder.pos_norm.weight": "model.embed_vision.pos_norm.weight",
    "model.vision_embedder.pos_norm.bias": "model.embed_vision.pos_norm.bias",
    "model.embed_vision.embedding_projection.weight": (
        "model.embed_vision.multimodal_embedder.embedding_projection.weight"
    ),
}
AUDIO_KEY = "model.embed_audio.embedding_projection.weight"


def _strip_cpp_comments(source: str) -> str:
    source = re.sub(
        r"/\*.*?\*/",
        lambda match: "\n" * match.group(0).count("\n"),
        source,
        flags=re.S,
    )
    return re.sub(r"//[^\n]*", "", source)


def _load_modeling_utils_without_native():
    """Load ``modeling_utils.py`` with a stub ``_core`` when native is absent."""
    pkg_name = "_gemma4_unified_checkpoint_testpkg"
    if pkg_name + ".modeling_utils" in sys.modules:
        return sys.modules[pkg_name + ".modeling_utils"]

    python_package = REPO_ROOT / "python" / "infinilm"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(python_package)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg

    core = types.ModuleType(pkg_name + "._core")
    core.__package__ = pkg_name
    for symbol in (
        "Tensor",
        "dtype",
        "utils",
        "float32",
        "float16",
        "bfloat16",
        "int8",
        "int16",
        "int32",
        "int64",
        "float64",
        "uint8",
    ):
        setattr(core, symbol, symbol)
    for symbol in ("empty", "from_blob", "ones"):
        setattr(core, symbol, lambda *args, **kwargs: None)
    sys.modules[core.__name__] = core
    pkg._core = core

    spec = importlib.util.spec_from_file_location(
        pkg_name + ".modeling_utils", MODELING_UTILS
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


modeling_utils = _load_modeling_utils_without_native()


def _expected_internal_keys(layer_types):
    keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    for layer_idx, layer_type in enumerate(layer_types):
        prefix = f"model.language_model.layers.{layer_idx}."
        keys.update(prefix + suffix for suffix in COMMON_LAYER_SUFFIXES)
        if layer_type == "sliding_attention":
            keys.update(prefix + suffix for suffix in SLIDING_ONLY_SUFFIXES)
    keys.update(VISION_INTERNAL_KEYS)
    keys.add(AUDIO_KEY)
    return keys


@pytest.fixture(autouse=True)
def _reset_tie_tracking():
    modeling_utils._gemma4_unified_checkpoint_begin()
    yield
    modeling_utils._gemma4_unified_checkpoint_begin()


@pytest.fixture(scope="module")
def tiny_hf_checkpoint(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    from safetensors.torch import load_file
    from transformers import Gemma4UnifiedForConditionalGeneration
    from transformers.models.gemma4_unified import configuration_gemma4_unified as hf

    text_config = hf.Gemma4UnifiedTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=7,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        max_position_embeddings=64,
        sliding_window=8,
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
    )
    vision_config = hf.Gemma4UnifiedVisionConfig(
        patch_size=16,
        pooling_kernel_size=3,
        mm_embed_dim=16,
        mm_posemb_size=8,
        output_proj_dims=16,
    )
    audio_config = hf.Gemma4UnifiedAudioConfig(audio_embed_dim=8)
    config = hf.Gemma4UnifiedConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
    )
    model = Gemma4UnifiedForConditionalGeneration(config)
    memory_state_dict = dict(model.state_dict())

    checkpoint_dir = tmp_path_factory.mktemp("gemma4_unified_tiny_hf")
    model.save_pretrained(checkpoint_dir)
    config_dict = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    disk_state_dict = load_file(str(checkpoint_dir / "model.safetensors"))

    layer_types = list(config.text_config.layer_types)
    expected_internal = _expected_internal_keys(layer_types)
    bound_keys = set(expected_internal) | {"lm_head.weight"}
    return types.SimpleNamespace(
        layer_types=layer_types,
        config_dict=config_dict,
        memory_state_dict=memory_state_dict,
        disk_state_dict=disk_state_dict,
        expected_internal=expected_internal,
        bound_keys=bound_keys,
    )


def test_remapper_aligns_memory_and_disk_checkpoints(tiny_hf_checkpoint):
    ckpt = tiny_hf_checkpoint
    assert ckpt.layer_types == ["sliding_attention"] * 5 + ["full_attention"] * 2

    memory = ckpt.memory_state_dict
    disk = ckpt.disk_state_dict
    # 98 text backbone keys + lm_head + 10 vision + 1 audio = 110 in memory.
    assert len(memory) == 110
    assert sum(key.startswith("model.language_model.") for key in memory) == 98
    assert sum(key.startswith("model.embed_vision.") for key in memory) == 10
    assert sum(key == AUDIO_KEY for key in memory) == 1
    assert sum(key == "lm_head.weight" for key in memory) == 1

    # save_pretrained drops tied lm_head, spells 9 vision keys under
    # model.vision_embedder.* and flattens the projector key = 109 keys.
    assert len(disk) == 109
    assert "lm_head.weight" not in disk
    assert sum(key.startswith("model.vision_embedder.") for key in disk) == 9
    assert sum(key.startswith("model.embed_vision.") for key in disk) == 1
    assert sum(key == AUDIO_KEY for key in disk) == 1
    assert sum(key.startswith("model.language_model.") for key in disk) == 98

    modeling_utils._gemma4_unified_checkpoint_begin()
    remapped_memory = modeling_utils._remap_gemma4_unified(memory, ckpt.config_dict)
    modeling_utils._gemma4_unified_checkpoint_begin()
    remapped_disk = modeling_utils._remap_gemma4_unified(disk, ckpt.config_dict)

    expected = ckpt.expected_internal
    assert len(expected) == 109
    assert set(remapped_memory) == expected
    assert set(remapped_disk) == expected
    assert not expected - set(remapped_memory)
    assert not set(remapped_memory) - expected
    assert not expected - set(remapped_disk)
    assert not set(remapped_disk) - expected
    assert "lm_head.weight" not in remapped_memory
    assert "lm_head.weight" not in remapped_disk

    # The alias and in-memory spellings load the exact same tensor.
    import torch

    assert torch.equal(
        remapped_disk["model.embed_vision.patch_ln1.weight"],
        remapped_memory["model.embed_vision.patch_ln1.weight"],
    )
    assert torch.equal(
        remapped_disk[
            "model.embed_vision.multimodal_embedder.embedding_projection.weight"
        ],
        remapped_memory[
            "model.embed_vision.multimodal_embedder.embedding_projection.weight"
        ],
    )

    # Bound keys minus the derived tied lm_head alias are all present: missing
    # and unexpected are both zero, and the tied head was loaded exactly once.
    assert len(ckpt.bound_keys) == 110
    modeling_utils._gemma4_unified_checkpoint_finish(
        ckpt.bound_keys, remapped_memory.keys()
    )
    modeling_utils._gemma4_unified_checkpoint_finish(
        ckpt.bound_keys, remapped_disk.keys()
    )
    assert modeling_utils._GEMMA4_UNIFIED_SKIP_KEYS == frozenset()

    # Guard the duplicate helper tables against drift.
    assert modeling_utils._GEMMA4_UNIFIED_VISION_DISK_ALIASES == VISION_DISK_ALIASES
    assert (
        frozenset(modeling_utils._GEMMA4_UNIFIED_VISION_INTERNAL_KEYS)
        == VISION_INTERNAL_KEYS
    )
    assert modeling_utils._GEMMA4_UNIFIED_AUDIO_PROJECTION_KEY == AUDIO_KEY


def test_remapper_keeps_only_one_tied_lm_head_copy(tiny_hf_checkpoint):
    disk = tiny_hf_checkpoint.disk_state_dict
    config_dict = tiny_hf_checkpoint.config_dict
    modeling_utils._gemma4_unified_checkpoint_begin()
    remapped = modeling_utils._remap_gemma4_unified(disk, config_dict)
    assert "lm_head.weight" not in remapped
    assert "model.language_model.embed_tokens.weight" in remapped

    # The loader never calls defer_tie=True, but finish must reject a loader
    # that hands the tied head to the native side separately.
    modeling_utils._gemma4_unified_checkpoint_begin()
    with pytest.raises(ValueError, match="must not be loaded separately"):
        modeling_utils._gemma4_unified_checkpoint_finish(
            tiny_hf_checkpoint.bound_keys,
            set(remapped) | {"lm_head.weight"},
        )


def test_remapper_rejects_missing_audio_and_missing_embedding(tiny_hf_checkpoint):
    ckpt = tiny_hf_checkpoint
    disk_without_audio = {
        key: value for key, value in ckpt.disk_state_dict.items() if key != AUDIO_KEY
    }
    modeling_utils._gemma4_unified_checkpoint_begin()
    remapped = modeling_utils._remap_gemma4_unified(
        disk_without_audio, ckpt.config_dict
    )
    assert AUDIO_KEY not in remapped
    with pytest.raises(
        ValueError, match="did not load required key.*" + re.escape(AUDIO_KEY)
    ):
        modeling_utils._gemma4_unified_checkpoint_finish(
            ckpt.bound_keys, remapped.keys()
        )

    # A checkpoint with lm_head but without embed_tokens must fail and explain
    # that the tied head alone cannot replace the embedding weight.
    memory = ckpt.memory_state_dict
    memory_without_embed = {
        key: value
        for key, value in memory.items()
        if key != "model.language_model.embed_tokens.weight"
    }
    assert "lm_head.weight" in memory_without_embed
    modeling_utils._gemma4_unified_checkpoint_begin()
    remapped = modeling_utils._remap_gemma4_unified(
        memory_without_embed, ckpt.config_dict
    )
    with pytest.raises(
        ValueError,
        match="stored the tied lm_head.weight without model.language_model.embed_tokens.weight",
    ):
        modeling_utils._gemma4_unified_checkpoint_finish(
            ckpt.bound_keys, remapped.keys()
        )


@pytest.mark.parametrize(
    "unexpected_key",
    [
        "model.language_model.embed_tokens_per_layer.weight",
        "model.language_model.layers.0.per_layer_input_gate.weight",
        "model.language_model.layers.0.self_attn.rotary_emb.inv_freq",
        "model.language_model.layers.5.self_attn.v_proj.weight",
        "model.vision_embedder.extra.weight",
        "model.embed_audio.embedding_projection.bias",
        "model.encoder.layers.0.weight",
    ],
)
def test_remapper_rejects_unexpected_and_ple_keys(tiny_hf_checkpoint, unexpected_key):
    disk = dict(tiny_hf_checkpoint.disk_state_dict)
    disk[unexpected_key] = next(iter(disk.values()))
    with pytest.raises(ValueError, match="unexpected gemma4_unified checkpoint key"):
        modeling_utils._remap_gemma4_unified(disk, tiny_hf_checkpoint.config_dict)


def test_remapper_rejects_both_vision_spellings_in_one_shard(tiny_hf_checkpoint):
    disk = dict(tiny_hf_checkpoint.disk_state_dict)
    disk["model.embed_vision.patch_ln1.weight"] = disk[
        "model.vision_embedder.patch_ln1.weight"
    ]
    with pytest.raises(ValueError, match="remap collision"):
        modeling_utils._remap_gemma4_unified(disk, tiny_hf_checkpoint.config_dict)


def test_remapper_rejects_invalid_config_layer_types(tiny_hf_checkpoint):
    config = dict(tiny_hf_checkpoint.config_dict)
    text_config = dict(config["text_config"])
    text_config["layer_types"] = ["sliding_attention"]
    config["text_config"] = text_config
    with pytest.raises(
        ValueError, match="layer_types must have num_hidden_layers entries"
    ):
        modeling_utils._remap_gemma4_unified(tiny_hf_checkpoint.disk_state_dict, config)

    bad_type_config = dict(config)
    text_config = dict(config["text_config"])
    text_config["layer_types"] = ["sliding_attention"] * 6 + ["unknown_attention"]
    bad_type_config["text_config"] = text_config
    with pytest.raises(ValueError, match="unsupported gemma4_unified layer_type"):
        modeling_utils._remap_gemma4_unified(
            tiny_hf_checkpoint.disk_state_dict, bad_type_config
        )


def test_cpp_checkpoint_contract_static():
    source = _strip_cpp_comments(CHECKPOINT_CPP.read_text(encoding="utf-8"))

    # Skip table is empty since M6; the compatibility flag is an explicit no-op.
    assert "kSkippedCheckpointKeys" not in source
    assert "(void)require_skipped_keys;" in source
    assert "validate_keys_against_contract(" in source
    assert (
        "void validate_checkpoint_keys(const std::vector<std::string> &checkpoint_keys"
        in source
    )
    assert "bool attention_bias" in source
    assert "bool require_skipped_keys" in source

    # All 11 multimodal keys are real required whitelist mappings.
    assert "model.embed_audio.embedding_projection.weight" in source
    assert "model.language_model.embed_tokens.weight" in source
    assert "lm_head.weight" in source
    for internal_key in VISION_INTERNAL_KEYS:
        assert internal_key in source
    for disk_key in VISION_DISK_ALIASES:
        assert disk_key in source
    for suffix in COMMON_LAYER_SUFFIXES + SLIDING_ONLY_SUFFIXES:
        assert f'"{suffix}"' in source
    assert "attention_bias" in source
    assert "kSlidingOnly" in source


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
