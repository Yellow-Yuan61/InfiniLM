"""Text-only inference tests for ``model_type = "gemma4_unified"``.

The CPU tests load the real processor source with an offline package stub and
check that text-only requests stay on the text path. Static checks assert that
the model sources do not contain operator-level CPU fallbacks. The real device
test is skipped with an explicit reason unless InfiniCore reports a device and
a local checkpoint is provided via ``INFINILM_GEMMA4_UNIFIED_MODEL``; no weights
are ever downloaded by this test file.
"""

import importlib.util
import json
import os
import re
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO_ROOT / "csrc" / "models" / "gemma4_unified"
PYTHON_PACKAGE_DIR = REPO_ROOT / "python" / "infinilm"


def _strip_cpp_comments(source: str) -> str:
    source = re.sub(
        r"/\*.*?\*/",
        lambda match: "\n" * match.group(0).count("\n"),
        source,
        flags=re.S,
    )
    return re.sub(r"//[^\n]*", "", source)


def _model_sources():
    return sorted(MODEL_DIR.glob("*.hpp")) + sorted(MODEL_DIR.glob("*.cpp"))


def _assert_no_cpu_fallback_static():
    banned = (
        r"\.cpu\s*\(",
        r"\bDevice::CPU\b",
        r"\bops::Cat\b",
        r"\bCat\s*(?:<|\()",
        r"\bTanh\b",
        r"\bFusedQkRmsNorm\b",
        r"\bAvgPool2d\b",
        r"\bConv2d\b",
    )
    for path in _model_sources():
        code = _strip_cpp_comments(path.read_text(encoding="utf-8"))
        for pattern in banned:
            assert re.search(pattern, code) is None, (
                f"{path.name} contains forbidden fallback/unsupported pattern {pattern!r}"
            )


def test_text_source_has_no_cpu_fallback():
    _assert_no_cpu_fallback_static()
    text_cpp = _strip_cpp_comments(
        (MODEL_DIR / "gemma4_unified_text.cpp").read_text(encoding="utf-8")
    )
    # The text entry points validate device residency instead of copying to host.
    assert "input_ids->device() != runtime.device()" in text_cpp
    assert "runtime.device() != device_" in text_cpp
    assert "apply_logit_softcap" in text_cpp
    assert "logits_from_hidden" in text_cpp


def _install_offline_processor_package():
    """Load the real processor module without importing ``infinilm._core``."""
    pkg_name = "_gemma4_unified_text_offline"
    if pkg_name + ".processors.gemma4_unified_processor" in sys.modules:
        return sys.modules[
            pkg_name + ".processors.gemma4_unified_processor"
        ]._test_bundle

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_PACKAGE_DIR)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg

    processors_pkg = types.ModuleType(pkg_name + ".processors")
    processors_pkg.__path__ = [str(PYTHON_PACKAGE_DIR / "processors")]
    processors_pkg.__package__ = pkg_name + ".processors"
    sys.modules[processors_pkg.__name__] = processors_pkg
    pkg.processors = processors_pkg

    llm_pkg = types.ModuleType(pkg_name + ".llm")
    llm_pkg.__path__ = [str(PYTHON_PACKAGE_DIR / "llm")]
    llm_pkg.__package__ = pkg_name + ".llm"
    sys.modules[llm_pkg.__name__] = llm_pkg
    pkg.llm = llm_pkg

    core = types.ModuleType(pkg_name + "._core")
    core.__package__ = pkg_name
    core.int32 = "int32"
    core.int64 = "int64"

    def _from_list(values, dtype=None):
        import torch

        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        return torch.tensor(values, dtype=torch_dtype)

    def _from_torch(tensor):
        return tensor.clone()

    core.from_list = _from_list
    core.from_torch = _from_torch
    sys.modules[core.__name__] = core
    pkg._core = core

    scheduler_module = types.ModuleType(pkg_name + ".llm.scheduler")
    scheduler_module.__package__ = pkg_name + ".llm"

    class SchedulerOutput:
        pass

    scheduler_module.SchedulerOutput = SchedulerOutput
    sys.modules[scheduler_module.__name__] = scheduler_module
    llm_pkg.scheduler = scheduler_module

    static_scheduler_module = types.ModuleType(pkg_name + ".llm.static_scheduler")
    static_scheduler_module.__package__ = pkg_name + ".llm"

    class StaticSchedulerOutput:
        pass

    static_scheduler_module.StaticSchedulerOutput = StaticSchedulerOutput
    sys.modules[static_scheduler_module.__name__] = static_scheduler_module
    llm_pkg.static_scheduler = static_scheduler_module

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    processor_module = load(
        pkg_name + ".processors.processor",
        PYTHON_PACKAGE_DIR / "processors" / "processor.py",
    )
    load(
        pkg_name + ".processors.basic_llm_processor",
        PYTHON_PACKAGE_DIR / "processors" / "basic_llm_processor.py",
    )
    gemma_module = load(
        pkg_name + ".processors.gemma4_unified_processor",
        PYTHON_PACKAGE_DIR / "processors" / "gemma4_unified_processor.py",
    )
    bundle = types.SimpleNamespace(
        processor_cls=gemma_module.Gemma4UnifiedProcessor,
        get_processor_class=processor_module.get_processor_class,
        registry=processor_module._BUILTIN_PROCESSORS,
        SchedulerOutput=SchedulerOutput,
        StaticSchedulerOutput=StaticSchedulerOutput,
        core=core,
        gemma_module=gemma_module,
    )
    gemma_module._test_bundle = bundle
    return bundle


class _FakeTokenizer:
    image_token_id = 258880
    audio_token_id = 258881

    def encode(self, text):
        ids = []
        index = 0
        while index < len(text):
            if text.startswith("<image>", index):
                ids.append(self.image_token_id)
                index += len("<image>")
            elif text.startswith("<audio>", index):
                ids.append(self.audio_token_id)
                index += len("<audio>")
            else:
                ids.append(1000 + ord(text[index]))
                index += 1
        return ids

    def __call__(self, text, add_special_tokens=False, return_tensors=None, **kwargs):
        ids = self.encode(text)
        data = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_tensors == "pt":
            import torch

            return {
                key: torch.tensor([value], dtype=torch.int64)
                for key, value in data.items()
            }
        if return_tensors == "np":
            import numpy as np

            return {
                key: np.array([value], dtype=np.int64) for key, value in data.items()
            }
        return data


@contextmanager
def _fake_auto_tokenizer(tokenizer):
    transformers = pytest.importorskip("transformers")
    with patch.object(
        transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
    ):
        yield


def _write_model_config(model_dir: Path):
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "gemma4_unified",
        "torch_dtype": "float32",
        "image_token_id": 258880,
        "audio_token_id": 258881,
        "eoi_token_id": 258882,
        "eoa_token_index": 258883,
        "boi_token_id": 255999,
        "boa_token_id": 256000,
        "vision_config": {
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "num_soft_tokens": 280,
        },
        "audio_config": {"audio_embed_dim": 640},
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_processor_text_only_does_not_emit_multimodal_inputs(tmp_path):
    pytest.importorskip("torch")
    bundle = _install_offline_processor_package()
    model_dir = tmp_path / "tiny_model"
    _write_model_config(model_dir)
    tokenizer = _FakeTokenizer()
    with _fake_auto_tokenizer(tokenizer):
        processor = bundle.processor_cls(str(model_dir))

    result = processor("hello")
    assert result["input_ids"] == tokenizer.encode("hello")
    assert result["attention_mask"] == [1] * len(tokenizer.encode("hello"))
    assert "pixel_values" not in result
    assert "input_features" not in result
    assert "image_bound" not in result
    assert "audio_bound" not in result


def test_processor_registry_registers_gemma4_unified():
    bundle = _install_offline_processor_package()
    assert bundle.registry["gemma4_unified"] == (
        "gemma4_unified_processor",
        "Gemma4UnifiedProcessor",
    )
    assert bundle.get_processor_class("gemma4_unified") is bundle.processor_cls


def _c550_device_or_skip():
    try:
        import infinilm  # noqa: F401
        from infinilm import _core as infinicore
    except Exception as exc:
        pytest.skip(
            "C550 device test skipped: native InfiniLM runtime is not built/importable "
            f"({type(exc).__name__}: {exc})."
        )
    device = (
        os.environ.get("INFINILM_GEMMA4_UNIFIED_DEVICE")
        or os.environ.get("INFINILM_TEST_DEVICE")
        or "metax"
    )
    try:
        count = int(infinicore.get_device_count(device))
    except Exception as exc:
        pytest.skip(
            f"C550 device test skipped: cannot query {device!r} device via InfiniCore "
            f"({type(exc).__name__}: {exc})."
        )
    if count <= 0:
        pytest.skip(
            f"C550 device test skipped: InfiniCore reports no {device!r} device "
            f"(get_device_count={count})."
        )
    return device


def _model_path_or_skip():
    model_path = os.environ.get("INFINILM_GEMMA4_UNIFIED_MODEL")
    if not model_path:
        pytest.skip(
            "C550 device test skipped: set INFINILM_GEMMA4_UNIFIED_MODEL to a local "
            "gemma4_unified checkpoint directory (tests never download weights)."
        )
    if not (Path(model_path) / "config.json").is_file():
        pytest.skip(
            "C550 device test skipped: INFINILM_GEMMA4_UNIFIED_MODEL does not contain "
            f"config.json ({model_path})."
        )
    return model_path


def test_text_infer_on_device():
    device = _c550_device_or_skip()
    model_path = _model_path_or_skip()
    from infinilm.llm.llm import LLM
    from infinilm.llm.request import SamplingParams

    dtype = os.environ.get("INFINILM_GEMMA4_UNIFIED_DTYPE", "bfloat16")
    sampling = SamplingParams(
        temperature=0.0, top_p=1.0, top_k=1, max_tokens=4, ignore_eos=True
    )
    llm = LLM(
        model_path=model_path,
        device=device,
        dtype=dtype,
        cache_type="static",
        max_cache_len=int(
            os.environ.get("INFINILM_GEMMA4_UNIFIED_MAX_CACHE_LEN", "2048")
        ),
        max_tokens=4,
        enable_prefix_caching=False,
    )
    try:
        assert type(llm.engine.processor).__name__ == "Gemma4UnifiedProcessor"
        engine_device = getattr(getattr(llm.engine, "device", None), "type", None)
        assert engine_device is not None and str(engine_device).lower() != "cpu", (
            f"expected accelerator device residency, got {engine_device!r}"
        )

        first = llm.generate(
            prompts="The capital of France is", sampling_params=sampling, use_tqdm=False
        )
        second = llm.generate(
            prompts="The capital of France is", sampling_params=sampling, use_tqdm=False
        )
        assert len(first) == 1 and len(first[0].outputs) == 1
        first_ids = list(first[0].outputs[0].token_ids)
        second_ids = list(second[0].outputs[0].token_ids)
        assert 1 <= len(first_ids) <= 4
        assert first_ids == second_ids, "greedy decoding must be reproducible"
        assert first[0].prompt_token_ids, "expanded prompt tokens must be returned"
    finally:
        llm.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
