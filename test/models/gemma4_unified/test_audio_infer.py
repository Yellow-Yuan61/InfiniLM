"""Audio+text inference tests for ``model_type = "gemma4_unified"``.

CPU tests synthesize 16 kHz PCM WAV bytes, drive the real processor source with
an offline package stub, and check framing, zero padding, token expansion and
mixed image+audio ``build_model_inputs`` ranges. Real accelerator inference is
skipped with an explicit reason unless InfiniCore reports a device and a local
checkpoint is provided via ``INFINILM_GEMMA4_UNIFIED_MODEL``.
"""

import importlib.util
import io
import json
import os
import re
import sys
import types
import wave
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


def test_audio_source_has_no_cpu_fallback():
    _assert_no_cpu_fallback_static()
    audio_cpp = _strip_cpp_comments(
        (MODEL_DIR / "gemma4_unified_audio_projection.cpp").read_text(encoding="utf-8")
    )
    image_cpp = _strip_cpp_comments(
        (MODEL_DIR / "gemma4_unified_image_projection.cpp").read_text(encoding="utf-8")
    )
    assert "copy_into(" in audio_cpp
    # Audio projection reuses the shared embedder, which asserts device residency.
    assert (
        "Gemma4UnifiedMultimodalEmbedder::forward(runtime, audio_frames)" in audio_cpp
    )
    assert "inputs_embeds->device() != runtime.device()" in image_cpp
    assert "audio_frames->device()" not in audio_cpp  # checked by shared embedder
    text_cpp = _strip_cpp_comments(
        (MODEL_DIR / "gemma4_unified_text.cpp").read_text(encoding="utf-8")
    )
    assert (
        "gemma4_unified text model requires the audio projection for audio input"
        in text_cpp
    )
    assert "visual_token_ranges must hold [start, end) for every" in text_cpp
    assert "image followed by every audio segment" in text_cpp


def _install_offline_processor_package():
    pkg_name = "_gemma4_unified_audio_offline"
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
        SchedulerOutput=SchedulerOutput,
        StaticSchedulerOutput=StaticSchedulerOutput,
        core=core,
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


def _make_processor(tmp_path):
    bundle = _install_offline_processor_package()
    model_dir = tmp_path / "tiny_model"
    _write_model_config(model_dir)
    tokenizer = _FakeTokenizer()
    with _fake_auto_tokenizer(tokenizer):
        processor = bundle.processor_cls(str(model_dir))
    return bundle, processor, tokenizer


def _wav_bytes(pcm):
    import numpy as np

    buffer = io.BytesIO()
    writer = wave.open(buffer, "wb")
    writer.setnchannels(1)
    writer.setsampwidth(2)
    writer.setframerate(16000)
    writer.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    writer.close()
    return buffer.getvalue()


def _expected_frames(pcm, num_frames):
    import numpy as np

    frames = np.zeros(num_frames * 640, dtype=np.float32)
    frames[: len(pcm)] = np.asarray(pcm, dtype=np.float32) / 32768.0
    return frames.reshape(num_frames, 640)


class _FakeRequest:
    def __init__(self, processed_inputs, prompt_token_ids):
        self.processed_inputs = processed_inputs
        self.prompt_token_ids = list(prompt_token_ids)
        self.generated_token_ids = []
        self.num_local_cached_tokens = 0
        self.num_scheduled_tokens = None
        self.block_table = [0]
        self.slot_mapping = list(range(len(self.prompt_token_ids)))

    def get_input_tokens(self):
        return list(self.prompt_token_ids)

    def get_total_length(self):
        return len(self.prompt_token_ids) + len(self.generated_token_ids)


def _make_static_output(bundle, processed, prefix_hit_len=0):
    request = _FakeRequest(processed, processed["input_ids"].reshape(-1).tolist())
    output = bundle.StaticSchedulerOutput()
    output.scheduled_requests = [request]
    output.num_requests = 1
    output.is_prefill = True
    output.prefix_hit_len = prefix_hit_len
    output.physical_row = 0
    output.cache_capacity = 1
    output.cache_row_length = 4096
    return output


def test_audio_processor_frames_pads_and_expands(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    bundle, processor, tokenizer = _make_processor(tmp_path)

    pcm_long = np.linspace(-3000, 3000, 1000).astype("<i2")
    pcm_exact = np.linspace(-5000, 5000, 640).astype("<i2")
    prompt = "x<audio>y<audio>z"
    result = processor(prompt, audios=[_wav_bytes(pcm_long), _wav_bytes(pcm_exact)])

    expected_ids = [
        1120,
        256000,
        258881,
        258881,
        258883,
        1121,
        256000,
        258881,
        258883,
        1122,
    ]
    assert result["input_ids"].tolist() == [expected_ids]
    # 1000 samples -> ceil(1000/640) = 2 frames; 640 samples -> 1 frame.
    assert result["num_audio_tokens_per_audio"].tolist() == [2, 1]
    assert result["audio_bound"].tolist() == [[2, 4], [7, 8]]

    features = result["input_features"]
    mask = result["input_features_mask"]
    assert features.shape == (2, 2, 640)
    assert features.dtype == torch.float32
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True, True], [True, False]]
    np.testing.assert_array_equal(features[0].numpy(), _expected_frames(pcm_long, 2))
    np.testing.assert_array_equal(
        features[1, 0].numpy(), _expected_frames(pcm_exact, 1)[0]
    )
    assert torch.count_nonzero(features[1, 1]) == 0
    assert features[1, 1].numpy().tolist() == [0.0] * 640

    mm_list = processor.get_mm_token_index_list(
        result["input_ids"][0].tolist(), audio_ids=["a0", "a1"]
    )
    assert mm_list == [
        {"start_index": 2, "end_index": 3, "identifier": "a0"},
        {"start_index": 7, "end_index": 7, "identifier": "a1"},
    ]

    np_result = processor(
        "x<audio>y", audios=[_wav_bytes(pcm_exact)], return_tensors="np"
    )
    assert isinstance(np_result["input_features"], np.ndarray)
    assert np_result["input_features"].shape == (1, 1, 640)
    assert np_result["num_audio_tokens_per_audio"].tolist() == [1]

    with pytest.raises(ValueError, match="RIFF/WAVE"):
        processor("x<audio>y", audios=[b"not a wav"])
    with pytest.raises(ValueError, match="more audio placeholders than audio"):
        processor("x<audio>y<audio>z", audios=[_wav_bytes(pcm_exact)])
    with pytest.raises(ValueError, match="audio placeholder"):
        processor("x<audio>y", audios=[_wav_bytes(pcm_exact), _wav_bytes(pcm_exact)])


def test_mixed_image_audio_build_model_inputs_range_order(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from PIL import Image

    bundle, processor, _ = _make_processor(tmp_path)
    pcm_1 = [1000] * 1000
    pcm_2 = [-1000] * 640
    image = Image.new("RGB", (96, 64), (255, 0, 0))
    prompt = "x<audio>y<image>z<audio>w"
    result = processor(
        prompt,
        images=[image],
        audios=[_wav_bytes(pcm_1), _wav_bytes(pcm_2)],
    )

    assert result["image_bound"].tolist() == [[7, 267]]
    assert result["audio_bound"].tolist() == [[2, 4], [270, 271]]
    assert result["num_soft_tokens_per_image"].tolist() == [260]
    assert result["num_audio_tokens_per_audio"].tolist() == [2, 1]

    model_inputs = processor.build_model_inputs(_make_static_output(bundle, result))
    # All image ranges precede all audio ranges even when the prompt interleaves them.
    assert model_inputs["visual_token_ranges"] == [7, 267, 2, 4, 270, 271]
    assert model_inputs["image_req_ids"] == [0]
    assert [tuple(t.shape) for t in model_inputs["pixel_values"]] == [(260, 6912)]
    assert [tuple(t.shape) for t in model_inputs["tgt_sizes"]] == [(260, 2)]
    assert [tuple(t.shape) for t in model_inputs["image_grid_thw"]] == [
        (2, 640),
        (1, 640),
    ]
    assert model_inputs["tgt_sizes"][0].dtype == torch.int64
    assert model_inputs["image_grid_thw"][0].dtype == torch.float32
    assert "input_features" not in model_inputs

    # Partially cached audio span is rejected.
    with pytest.raises(RuntimeError, match="partially cached audio spans"):
        processor.build_model_inputs(
            _make_static_output(bundle, result, prefix_hit_len=3)
        )

    # A fully cached audio span is skipped, while remaining ranges are rebased.
    fully_hit = processor.build_model_inputs(
        _make_static_output(bundle, result, prefix_hit_len=4)
    )
    assert fully_hit["visual_token_ranges"] == [3, 263, 266, 267]
    assert [tuple(t.shape) for t in fully_hit["image_grid_thw"]] == [(1, 640)]

    # Valid-frame mask must agree with num_audio_tokens_per_audio.
    bad_mask = dict(result)
    bad_mask["input_features_mask"] = result["input_features_mask"].clone()
    bad_mask["input_features_mask"][1, 1] = True
    with pytest.raises(RuntimeError, match="marks valid frames beyond"):
        processor.build_model_inputs(_make_static_output(bundle, bad_mask))

    # A span length that disagrees with the audio frame count is rejected.
    bad_span = dict(result)
    bad_span["audio_bound"] = result["audio_bound"].clone()
    bad_span["audio_bound"][0, 1] += 1
    with pytest.raises(
        RuntimeError, match="audio placeholder span length does not match"
    ):
        processor.build_model_inputs(_make_static_output(bundle, bad_span))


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


def test_audio_infer_on_device(tmp_path):
    device = _c550_device_or_skip()
    model_path = _model_path_or_skip()
    from infinilm.llm.llm import LLM
    from infinilm.llm.request import SamplingParams

    wav_path = tmp_path / "synthetic.wav"
    wav_path.write_bytes(_wav_bytes([500] * 1000))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What sound is this?"},
                {"type": "audio_url", "audio_url": {"url": str(wav_path)}},
            ],
        }
    ]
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
        engine_device = getattr(getattr(llm.engine, "device", None), "type", None)
        assert engine_device is not None and str(engine_device).lower() != "cpu", (
            f"expected accelerator device residency, got {engine_device!r}"
        )
        first = llm.generate(
            messages=messages, sampling_params=sampling, use_tqdm=False
        )
        second = llm.generate(
            messages=messages, sampling_params=sampling, use_tqdm=False
        )
        assert len(first) == 1 and len(first[0].outputs) == 1
        first_ids = list(first[0].outputs[0].token_ids)
        second_ids = list(second[0].outputs[0].token_ids)
        assert 1 <= len(first_ids) <= 4
        assert first_ids == second_ids, "greedy audio decoding must be reproducible"

        prompt_ids = list(first[0].prompt_token_ids or [])
        audio_positions = [i for i, token in enumerate(prompt_ids) if token == 258881]
        assert audio_positions, "processor must expand <audio> into audio soft tokens"
        assert prompt_ids[audio_positions[0] - 1] == 256000  # boa
        assert prompt_ids[audio_positions[-1] + 1] == 258883  # eoa
    finally:
        llm.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
