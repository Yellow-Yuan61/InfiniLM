"""Processor for ``model_type = "gemma4_unified"`` (Gemma 4 Unified, encoder-free).

The Python side owns every CPU preprocessing step (image decoding/resize/rescale/patch
merge and audio decoding/resampling/framing), mirroring transformers 5.22.1:

* ``Gemma4UnifiedImageProcessor`` (``image_processing_gemma4_unified.py``):
  aspect-ratio-preserving bicubic resize whose height and width are multiples of
  ``pooling_kernel_size * patch_size`` (= 48), rescale by 1/255 (no mean/std
  normalization), split into 48x48 patches flattened row-major into 6912 values,
  and emit ``(x, y)`` merged-patch grid positions. HF implements the 3x3 merge via
  ``patches_merge`` (a rearrange, not average pooling); the result is identical to
  reshaping the resized image into 48x48 blocks (verified against HF on CPU).
* ``Gemma4UnifiedAudioFeatureExtractor`` (``feature_extraction_gemma4_unified.py``):
  raw waveform is decoded/resampled to 16 kHz (no mel spectrogram, no audio tower),
  zero-padded so its length is a multiple of ``audio_samples_per_token`` (640) and
  reshaped into ``[num_frames, 640]`` float32 frames; every frame is valid.
* ``Gemma4UnifiedProcessor`` (``processing_gemma4_unified.py``): replaces each
  ``<image>`` placeholder with ``boi_token + image_token * N + eoi_token`` where
  ``N = num_soft_tokens_per_image`` is the valid merged patch count, and replaces each
  ``<audio>`` placeholder with ``boa_token + audio_token * M + eoa_token`` where
  ``M = ceil(num_samples / 640)`` (``replace_audio_token``; ``modeling_gemma4_unified.py``
  only overwrites positions whose token id is ``image_token_id`` / ``audio_token_id``,
  so the boi/eoi/boa/eoa wrapper tokens stay text tokens). It returns
  ``pixel_values`` / ``image_position_ids`` / ``num_soft_tokens_per_image`` and
  ``input_features`` / ``input_features_mask`` / ``num_audio_tokens_per_audio``.

The C++ model (``Gemma4UnifiedImageProjection`` / ``Gemma4UnifiedAudioProjection`` +
``splice_image_embeddings`` / ``splice_audio_embeddings``) consumes ``pixel_values``
(valid patches trimmed per image), ``tgt_sizes`` (HF ``image_position_ids`` per image),
``image_grid_thw`` (reused to carry the per-audio waveform frames ``[M_i, 640]``),
``visual_token_ranges`` (packed token spans to overwrite: image spans first, then
audio spans) and ``image_req_ids`` (image requests only).
"""

import base64
import binascii
import io
import json
import math
import os

from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor

# transformers 5.22.1 `image_processing_gemma4_unified.py` constants.
_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
_DEFAULT_PATCH_SIZE = 16
_DEFAULT_POOLING_KERNEL_SIZE = 3
_DEFAULT_MAX_SOFT_TOKENS = 280
# transformers 5.22.1 `configuration_gemma4_unified.py` top-level special token ids.
_DEFAULT_IMAGE_TOKEN_ID = 258880
_DEFAULT_BOI_TOKEN_ID = 255999
_DEFAULT_EOI_TOKEN_ID = 258882
_DEFAULT_AUDIO_TOKEN_ID = 258881
_DEFAULT_BOA_TOKEN_ID = 256000
_DEFAULT_EOA_TOKEN_INDEX = 258883
# transformers 5.22.1 `feature_extraction_gemma4_unified.py` / audio config defaults.
_AUDIO_SAMPLING_RATE = 16000
_DEFAULT_AUDIO_EMBED_DIM = 640
_DEFAULT_AUDIO_SAMPLES_PER_TOKEN = 640


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int,
    max_patches: int,
    pooling_kernel_size: int,
):
    """Mirror ``transformers`` ``get_aspect_ratio_preserving_size`` exactly.

    The image is resized to preserve aspect ratio so it fits within the patch
    budget; target height/width are the largest multiples of
    ``pooling_kernel_size * patch_size`` that produce at most ``max_patches``
    patches when patchified with ``patch_size``.
    """
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    ideal_height = factor * height
    ideal_width = factor * width
    side_mult = pooling_kernel_size * patch_size

    # Round down to the nearest multiple of side_mult.
    target_height = int(math.floor(ideal_height / side_mult)) * side_mult
    target_width = int(math.floor(ideal_width / side_mult)) * side_mult

    # Handle edge cases where one or both dimensions round to 0.
    if target_height == 0 and target_width == 0:
        raise ValueError(
            "Attempting to resize to a 0 x 0 image. Resized height should be divisible by "
            f"`pooling_kernel_size * patch_size`={pooling_kernel_size * patch_size}."
        )

    max_side_length = (max_patches // pooling_kernel_size**2) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(
            int(math.floor(width / height)) * side_mult,
            max_side_length,
        )
    elif target_width == 0:
        target_width = side_mult
        target_height = min(
            int(math.floor(height / width)) * side_mult,
            max_side_length,
        )

    if target_height * target_width > target_px:
        raise ValueError(
            f"Resizing [{height}x{width}] to [{target_height}x{target_width}] "
            f"but this exceeds {max_patches} patches with patch_size {patch_size}"
        )

    return target_height, target_width


def _load_pil_image(image):
    """Decodes an image input (PIL image, local path, or base64 data URL) to RGB."""
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        if image.startswith("data:image/"):
            try:
                _, encoded = image.split(",", 1)
            except ValueError as exc:
                raise ValueError("Invalid data image URL.") from exc
            try:
                image_data = base64.b64decode(encoded, validate=True)
            except binascii.Error as exc:
                raise ValueError("Invalid base64 image data.") from exc
            with Image.open(io.BytesIO(image_data)) as loaded:
                return loaded.convert("RGB")
        with Image.open(image) as loaded:
            return loaded.convert("RGB")
    raise TypeError(
        "gemma4_unified processor expects images as PIL images or paths, "
        f"got {type(image).__name__}"
    )


def _preprocess_image(
    image,
    patch_size: int,
    max_soft_tokens: int,
    pooling_kernel_size: int,
):
    """Runs the HF image preprocessing for one image and returns trimmed arrays.

    Returns ``(patches, positions)`` with shapes ``[N, patch_dim]`` float32 (values in
    [0, 1]) and ``[N, 2]`` int64; the merged patch layout and (x, y) positions match
    transformers 5.22.1 ``Gemma4UnifiedImageProcessor``.
    """
    import numpy as np
    from PIL import Image

    max_patches = max_soft_tokens * pooling_kernel_size**2
    pil_image = _load_pil_image(image)
    width, height = pil_image.size
    target_height, target_width = get_aspect_ratio_preserving_size(
        height=height,
        width=width,
        patch_size=patch_size,
        max_patches=max_patches,
        pooling_kernel_size=pooling_kernel_size,
    )
    if (target_height, target_width) != (height, width):
        # HF resizes with bicubic interpolation (torchvision, antialias=True). Pillow's
        # bicubic resize matches within one uint8 quantization step.
        pil_image = pil_image.resize(
            (target_width, target_height), resample=Image.Resampling.BICUBIC
        )
    # HF rescale: uint8 -> float32 * (1 / 255); do_normalize is False (no mean/std).
    array = np.asarray(pil_image, dtype=np.float32) / 255.0

    model_patch = patch_size * pooling_kernel_size
    grid_h = target_height // model_patch
    grid_w = target_width // model_patch
    patch_dim = model_patch * model_patch * 3
    # Merged patch layout (row-major 48x48x3) == HF `patches_merge` of 16x16 teacher
    # patches with pooling_kernel_size=3.
    patches = (
        array.reshape(grid_h, model_patch, grid_w, model_patch, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid_h * grid_w, patch_dim)
    )
    # Position ids: (x = column index, y = row index) per merged patch, row-major.
    xs = np.tile(np.arange(grid_w, dtype=np.int64), grid_h)
    ys = np.repeat(np.arange(grid_h, dtype=np.int64), grid_w)
    positions = np.stack([xs, ys], axis=-1)
    return patches, positions


def _decode_wav_bytes(data: bytes):
    """Decodes a RIFF/WAVE byte buffer into ``(mono_float32_waveform, sample_rate)``.

    Supports PCM 8/16/24/32-bit and IEEE float 32/64-bit (including
    ``WAVE_FORMAT_EXTENSIBLE``), with multi-channel input averaged to mono like HF's
    torchaudio loader. The repository declares no audio library (pyproject.toml has
    numpy/Pillow only), so this uses the standard library plus numpy; compressed
    codecs (mp3/flac/ogg) are rejected explicitly.
    """
    import numpy as np

    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(
            "gemma4_unified audio decoder only supports RIFF/WAVE (.wav) input"
        )
    fmt = None
    payload = None
    offset = 12
    total = len(data)
    while offset + 8 <= total:
        chunk_id = data[offset : offset + 4]
        chunk_size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        body_start = offset + 8
        body_end = min(total, body_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16 and body_start + 16 <= total:
            audio_format = int.from_bytes(data[body_start : body_start + 2], "little")
            channels = int.from_bytes(data[body_start + 2 : body_start + 4], "little")
            sample_rate = int.from_bytes(
                data[body_start + 4 : body_start + 8], "little"
            )
            bits = int.from_bytes(data[body_start + 14 : body_start + 16], "little")
            if audio_format == 0xFFFE and chunk_size >= 40 and body_start + 26 <= total:
                # WAVE_FORMAT_EXTENSIBLE: real tag is the first two bytes of SubFormat.
                audio_format = int.from_bytes(
                    data[body_start + 24 : body_start + 26], "little"
                )
            fmt = (audio_format, channels, sample_rate, bits)
        elif chunk_id == b"data":
            payload = data[body_start:body_end]
        offset = body_start + chunk_size + (chunk_size & 1)
    if fmt is None or payload is None:
        raise ValueError("gemma4_unified WAV input is missing its fmt or data chunk")
    audio_format, channels, sample_rate, bits = fmt
    if channels <= 0 or sample_rate <= 0:
        raise ValueError(
            "gemma4_unified WAV input has an invalid channel count or sample rate"
        )
    if audio_format == 1:
        if bits == 8:
            samples = (
                np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0
            ) / 128.0
        elif bits == 16:
            samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 24:
            raw = np.frombuffer(payload, dtype=np.uint8)
            raw = raw[: (raw.size // 3) * 3].reshape(-1, 3).astype(np.int32)
            vals = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            samples = vals.astype(np.float32) / 8388608.0
        elif bits == 32:
            samples = (
                np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2147483648.0
            )
        else:
            raise ValueError(
                f"gemma4_unified WAV PCM bit depth {bits} is not supported"
            )
    elif audio_format == 3:
        if bits == 32:
            samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
        elif bits == 64:
            samples = np.frombuffer(payload, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(
                f"gemma4_unified WAV float bit depth {bits} is not supported"
            )
    else:
        raise ValueError(
            f"gemma4_unified WAV format tag {audio_format} is not supported "
            "(PCM/float only)"
        )
    usable = (samples.size // channels) * channels
    samples = samples[:usable].reshape(-1, channels)
    if channels > 1:
        samples = samples.mean(axis=1)
    else:
        samples = samples[:, 0]
    return samples.astype(np.float32), int(sample_rate)


def _resample_audio(
    waveform,
    src_rate: int,
    dst_rate: int = _AUDIO_SAMPLING_RATE,
):
    """Resamples a mono waveform to ``dst_rate`` (16 kHz) in pure numpy.

    HF ``audio_utils.load_audio(..., sampling_rate=16000)`` resamples on load with
    librosa/soxr/torchaudio; those libraries are not repository dependencies, so this
    uses a Hann-windowed sinc interpolator low-passed at the destination Nyquist.
    A 16 kHz input is returned unchanged (exact HF path). The kernel differs from
    soxr/librosa for non-16 kHz sources (recorded as an unverified numeric item).
    """
    import numpy as np

    x = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(
            "gemma4_unified audio resampling requires positive sample rates"
        )
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    if src_rate == dst_rate:
        return x.astype(np.float32)
    ratio = float(dst_rate) / float(src_rate)
    n_out = int(math.ceil(x.size * ratio))
    # Destination Nyquist expressed in cycles per source sample.
    cutoff = 0.5 * min(1.0, ratio)
    # About 16 sinc zero crossings on each side of the kernel.
    radius = max(1, int(math.ceil(8.0 / cutoff)))
    t = np.arange(n_out, dtype=np.float64) / ratio
    k0 = np.floor(t).astype(np.int64)
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    padded = np.concatenate(
        [
            np.zeros(radius, dtype=np.float64),
            x,
            np.zeros(radius, dtype=np.float64),
        ]
    )
    pad_len = padded.shape[0]
    out = np.empty(n_out, dtype=np.float64)
    chunk = 4096
    for start in range(0, n_out, chunk):
        stop = min(n_out, start + chunk)
        idx = k0[start:stop, None] + offsets[None, :]
        u = t[start:stop, None] - idx
        window = 0.5 * (1.0 + np.cos(np.pi * np.clip(u / radius, -1.0, 1.0)))
        weights = np.sinc(2.0 * cutoff * u) * window
        valid = (idx >= 0) & (idx < x.size)
        weights = weights * valid
        denom = weights.sum(axis=1, keepdims=True)
        weights = np.divide(
            weights, denom, out=np.zeros_like(weights), where=denom != 0.0
        )
        gathered = padded[np.clip(idx + radius, 0, pad_len - 1)]
        out[start:stop] = (gathered * weights).sum(axis=1)
    return out.astype(np.float32)


def _load_audio_waveform(audio):
    """Loads one audio input to a mono float32 waveform at 16 kHz.

    Accepted forms:
      * local ``.wav`` path (PCM/float RIFF/WAVE), or ``data:audio/...;base64,`` URL;
      * WAV ``bytes``/``bytearray``/``memoryview`` or a binary file-like object;
      * ``(waveform, sample_rate)`` tuple or ``{"array": ..., "sampling_rate": ...}``
        dict (waveform: 1-D numpy array / torch tensor / sequence of floats);
      * 1-D numpy array, torch tensor or sequence of floats already at 16 kHz
        (HF ``load_audio`` returns an ndarray unchanged, assuming the target rate).
    """
    import numpy as np

    def _as_1d_waveform(value):
        if isinstance(value, np.ndarray):
            arr = value.astype(np.float32)
        elif hasattr(value, "detach"):
            arr = value.detach().cpu().float().numpy().astype(np.float32)
        else:
            arr = np.asarray(value, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(
                "gemma4_unified raw audio waveforms must be 1-D; got shape "
                f"{tuple(arr.shape)}"
            )
        return arr

    if isinstance(audio, dict):
        if "array" in audio:
            waveform = audio["array"]
        elif "raw" in audio:
            waveform = audio["raw"]
        else:
            raise ValueError(
                "gemma4_unified audio dict requires an 'array' waveform entry"
            )
        sample_rate = audio.get(
            "sampling_rate", audio.get("sample_rate", _AUDIO_SAMPLING_RATE)
        )
        return _resample_audio(
            _as_1d_waveform(waveform), int(sample_rate), _AUDIO_SAMPLING_RATE
        )
    if (
        isinstance(audio, tuple)
        and len(audio) == 2
        and isinstance(audio[1], (int, np.integer))
        and not isinstance(audio[0], (int, float, np.number))
    ):
        return _resample_audio(
            _as_1d_waveform(audio[0]), int(audio[1]), _AUDIO_SAMPLING_RATE
        )
    if isinstance(audio, str):
        if audio.startswith("data:audio/") or audio.startswith(
            "data:application/octet-stream"
        ):
            try:
                _, encoded = audio.split(",", 1)
            except ValueError as exc:
                raise ValueError("Invalid data audio URL.") from exc
            try:
                raw = base64.b64decode(encoded, validate=True)
            except binascii.Error as exc:
                raise ValueError("Invalid base64 audio data.") from exc
        else:
            if not os.path.isfile(audio):
                raise FileNotFoundError(f"gemma4_unified audio file not found: {audio}")
            with open(audio, "rb") as audio_file:
                raw = audio_file.read()
        samples, sample_rate = _decode_wav_bytes(raw)
        return _resample_audio(samples, sample_rate, _AUDIO_SAMPLING_RATE)
    if isinstance(audio, (bytes, bytearray, memoryview)):
        samples, sample_rate = _decode_wav_bytes(bytes(audio))
        return _resample_audio(samples, sample_rate, _AUDIO_SAMPLING_RATE)
    if hasattr(audio, "read"):
        samples, sample_rate = _decode_wav_bytes(bytes(audio.read()))
        return _resample_audio(samples, sample_rate, _AUDIO_SAMPLING_RATE)
    if hasattr(audio, "detach") or isinstance(audio, (np.ndarray, list, tuple)):
        return _as_1d_waveform(audio)
    raise TypeError(
        "gemma4_unified audio input must be a .wav path/data URL, WAV bytes, file-like "
        "object, (waveform, sample_rate) pair, or 1-D waveform at 16 kHz; got "
        f"{type(audio).__name__}"
    )


def _preprocess_audio(audio, samples_per_token: int, embedding_dim: int):
    """Mirrors HF ``Gemma4UnifiedAudioFeatureExtractor._extract_waveform_features``
    (``feature_extraction_gemma4_unified.py:67-93``): zero-pad the waveform tail so
    its length is a multiple of ``samples_per_token`` (640), reshape into
    ``[num_frames, samples_per_token]`` float32; every frame is valid.
    """
    import numpy as np

    waveform = _load_audio_waveform(audio)
    if waveform.shape[0] == 0:
        raise ValueError("gemma4_unified audio input is empty")
    pad_len = (-waveform.shape[0]) % samples_per_token
    if pad_len:
        waveform = np.pad(waveform, (0, pad_len))
    num_frames = waveform.shape[0] // samples_per_token
    frames = waveform.reshape(num_frames, samples_per_token).astype(np.float32)
    if frames.shape[1] != embedding_dim:
        raise ValueError(
            f"gemma4_unified audio frame width {frames.shape[1]} does not match "
            f"audio_embed_dim {embedding_dim}"
        )
    return frames


def _to_int(value) -> int:
    return int(value.item()) if hasattr(value, "item") else int(value)


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        self.pixel_values_dtype = None
        self.patch_size = _DEFAULT_PATCH_SIZE
        self.pooling_kernel_size = _DEFAULT_POOLING_KERNEL_SIZE
        self.max_soft_tokens = _DEFAULT_MAX_SOFT_TOKENS
        self.image_token_id = _DEFAULT_IMAGE_TOKEN_ID
        self.boi_token_id = _DEFAULT_BOI_TOKEN_ID
        self.eoi_token_id = _DEFAULT_EOI_TOKEN_ID
        self.audio_token_id = _DEFAULT_AUDIO_TOKEN_ID
        self.boa_token_id = _DEFAULT_BOA_TOKEN_ID
        self.eoa_token_index = _DEFAULT_EOA_TOKEN_INDEX
        self.audio_embed_dim = _DEFAULT_AUDIO_EMBED_DIM
        self.audio_samples_per_token = _DEFAULT_AUDIO_SAMPLES_PER_TOKEN

        config_path = os.path.join(model_dir_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config_json = json.load(f)
            vision_config = config_json.get("vision_config") or {}
            if vision_config.get("patch_size") is not None:
                self.patch_size = int(vision_config["patch_size"])
            if vision_config.get("pooling_kernel_size") is not None:
                self.pooling_kernel_size = int(vision_config["pooling_kernel_size"])
            if vision_config.get("num_soft_tokens") is not None:
                self.max_soft_tokens = int(vision_config["num_soft_tokens"])
            audio_config = config_json.get("audio_config") or {}
            if audio_config.get("audio_embed_dim") is not None:
                self.audio_embed_dim = int(audio_config["audio_embed_dim"])
            if audio_config.get("audio_samples_per_token") is not None:
                self.audio_samples_per_token = int(
                    audio_config["audio_samples_per_token"]
                )
            else:
                # HF Gemma4UnifiedAudioConfig aliases audio_samples_per_token to
                # audio_embed_dim (and released configs omit the former).
                self.audio_samples_per_token = self.audio_embed_dim
            for attr, key in (
                ("image_token_id", "image_token_id"),
                ("boi_token_id", "boi_token_id"),
                ("eoi_token_id", "eoi_token_id"),
                ("audio_token_id", "audio_token_id"),
                ("boa_token_id", "boa_token_id"),
                ("eoa_token_index", "eoa_token_index"),
            ):
                if config_json.get(key) is not None:
                    setattr(self, attr, int(config_json[key]))
            dtype_name = (
                config_json.get("torch_dtype")
                or config_json.get("dtype")
                or (config_json.get("text_config") or {}).get("torch_dtype")
                or (config_json.get("text_config") or {}).get("dtype")
            )
            if dtype_name is not None:
                import torch

                self.pixel_values_dtype = getattr(torch, str(dtype_name))

        # `preprocessor_config.json` is what HF Gemma4UnifiedImageProcessor loads; prefer
        # its fields when present (same values as vision_config on the official model).
        preprocessor_path = os.path.join(model_dir_path, "preprocessor_config.json")
        if os.path.exists(preprocessor_path):
            with open(preprocessor_path, "r") as f:
                preprocessor_json = json.load(f)
            if preprocessor_json.get("patch_size") is not None:
                self.patch_size = int(preprocessor_json["patch_size"])
            if preprocessor_json.get("pooling_kernel_size") is not None:
                self.pooling_kernel_size = int(preprocessor_json["pooling_kernel_size"])
            if preprocessor_json.get("max_soft_tokens") is not None:
                self.max_soft_tokens = int(preprocessor_json["max_soft_tokens"])

        if self.max_soft_tokens not in _SUPPORTED_SOFT_TOKENS:
            raise ValueError(
                f"`max_soft_tokens` must be one of {_SUPPORTED_SOFT_TOKENS}, "
                f"got {self.max_soft_tokens}."
            )
        if self.patch_size <= 0 or self.pooling_kernel_size <= 0:
            raise ValueError("gemma4_unified requires positive patch/pooling sizes")
        if self.audio_embed_dim <= 0 or self.audio_samples_per_token <= 0:
            raise ValueError("gemma4_unified requires positive audio dimensions")
        if self.audio_samples_per_token != self.audio_embed_dim:
            raise ValueError(
                "gemma4_unified requires audio_samples_per_token == audio_embed_dim "
                f"(got {self.audio_samples_per_token} vs {self.audio_embed_dim})"
            )
        special_tokens = {
            "image_token_id": self.image_token_id,
            "audio_token_id": self.audio_token_id,
            "boi_token_id": self.boi_token_id,
            "eoi_token_id": self.eoi_token_id,
            "boa_token_id": self.boa_token_id,
            "eoa_token_index": self.eoa_token_index,
        }
        if len(set(special_tokens.values())) != len(special_tokens):
            raise ValueError(
                "gemma4_unified multimodal special token ids must be distinct: "
                f"{special_tokens}"
            )

        super().__init__(model_dir_path)

        tokenizer_image_id = getattr(self.tokenizer, "image_token_id", None)
        if (
            tokenizer_image_id is not None
            and int(tokenizer_image_id) != self.image_token_id
        ):
            raise ValueError(
                "gemma4_unified config image_token_id "
                f"({self.image_token_id}) does not match tokenizer.image_token_id "
                f"({tokenizer_image_id})"
            )
        tokenizer_audio_id = getattr(self.tokenizer, "audio_token_id", None)
        if (
            tokenizer_audio_id is not None
            and int(tokenizer_audio_id) != self.audio_token_id
        ):
            raise ValueError(
                "gemma4_unified config audio_token_id "
                f"({self.audio_token_id}) does not match tokenizer.audio_token_id "
                f"({tokenizer_audio_id})"
            )

    def _expand_placeholders(self, prompt: str, image_counts, audio_counts):
        """Tokenizes ``prompt`` and expands multimodal placeholders in prompt order.

        Each ``image_token_id`` becomes ``boi_token_id + image_token_id * N + eoi_token_id``
        (HF ``replace_image_token``) and each ``audio_token_id`` becomes
        ``boa_token_id + audio_token_id * M + eoa_token_index`` (HF ``replace_audio_token``).
        Bounds cover only the soft-token run (excluding the wrapper tokens), matching
        HF's ``input_ids == image_token_id`` / ``input_ids == audio_token_id`` masks.
        """
        import torch

        encoded = self.tokenizer(prompt, add_special_tokens=False)
        token_ids = encoded["input_ids"]
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            raise ValueError(
                "gemma4_unified multimodal processor expects a single prompt"
            )
        expanded = []
        image_bounds = []
        audio_bounds = []
        image_idx = 0
        audio_idx = 0
        for token in token_ids:
            token_int = _to_int(token)
            if token_int == self.image_token_id:
                if image_idx >= len(image_counts):
                    raise ValueError(
                        "gemma4_unified prompt contains more image placeholders than images"
                    )
                expanded.append(self.boi_token_id)
                start = len(expanded)
                expanded.extend([self.image_token_id] * image_counts[image_idx])
                end = len(expanded)
                expanded.append(self.eoi_token_id)
                image_bounds.append([start, end])
                image_idx += 1
            elif token_int == self.audio_token_id:
                if audio_idx >= len(audio_counts):
                    raise ValueError(
                        "gemma4_unified prompt contains more audio placeholders than audio inputs"
                    )
                expanded.append(self.boa_token_id)
                start = len(expanded)
                expanded.extend([self.audio_token_id] * audio_counts[audio_idx])
                end = len(expanded)
                expanded.append(self.eoa_token_index)
                audio_bounds.append([start, end])
                audio_idx += 1
            else:
                expanded.append(token_int)
        if image_idx != len(image_counts):
            raise ValueError(
                f"gemma4_unified prompt contains {image_idx} image placeholder(s) "
                f"but {len(image_counts)} image(s) were provided"
            )
        if audio_idx != len(audio_counts):
            raise ValueError(
                f"gemma4_unified prompt contains {audio_idx} audio placeholder(s) "
                f"but {len(audio_counts)} audio input(s) were provided"
            )
        input_ids = torch.tensor([expanded], dtype=torch.int64)
        image_bound = torch.tensor(image_bounds, dtype=torch.int64).reshape(-1, 2)
        audio_bound = torch.tensor(audio_bounds, dtype=torch.int64).reshape(-1, 2)
        return input_ids, image_bound, audio_bound

    def _expand_image_placeholders(self, prompt: str, counts):
        """Image-only compatibility wrapper around ``_expand_placeholders``."""
        input_ids, image_bound, _ = self._expand_placeholders(prompt, counts, [])
        return input_ids, image_bound

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if videos:
            raise NotImplementedError(
                "gemma4_unified processor does not support video inputs"
            )
        images = list(images) if images else []
        audios = list(audios) if audios else []
        if not images and not audios:
            return self.tokenizer(
                prompt, return_tensors=return_tensors, add_special_tokens=False
            )
        if not isinstance(prompt, str):
            raise ValueError("gemma4_unified multimodal prompt must be a single string")

        import numpy as np
        import torch

        output = {}
        if images:
            max_tokens = self.max_soft_tokens
            patch_dim = (self.patch_size * self.pooling_kernel_size) ** 2 * 3
            pixel_list = []
            position_list = []
            image_counts = []
            for image in images:
                patches, positions = _preprocess_image(
                    image,
                    self.patch_size,
                    self.max_soft_tokens,
                    self.pooling_kernel_size,
                )
                count = int(patches.shape[0])
                if count <= 0 or count > max_tokens:
                    raise ValueError(
                        f"gemma4_unified image produced {count} soft tokens, "
                        f"expected 1..{max_tokens}"
                    )
                image_counts.append(count)
                # Same padded layout as HF `Gemma4UnifiedImageProcessor`: zero patches and
                # (-1, -1) positions after the `count` valid rows.
                padded_pixels = np.zeros((max_tokens, patch_dim), dtype=np.float32)
                padded_pixels[:count] = patches
                padded_positions = np.full((max_tokens, 2), -1, dtype=np.int64)
                padded_positions[:count] = positions
                pixel_list.append(padded_pixels)
                position_list.append(padded_positions)
        else:
            image_counts = []

        if audios:
            audio_counts = []
            frames_list = []
            for audio in audios:
                frames = _preprocess_audio(
                    audio, self.audio_samples_per_token, self.audio_embed_dim
                )
                audio_counts.append(int(frames.shape[0]))
                frames_list.append(frames)
            # Same padded layout as HF `Gemma4UnifiedAudioFeatureExtractor.pad("longest")`:
            # zero frames past each audio's valid count with a boolean valid-frame mask.
            max_frames = max(audio_counts)
            num_audios = len(frames_list)
            padded_features = np.zeros(
                (num_audios, max_frames, self.audio_embed_dim), dtype=np.float32
            )
            padded_mask = np.zeros((num_audios, max_frames), dtype=bool)
            for audio_idx, frames in enumerate(frames_list):
                count = audio_counts[audio_idx]
                padded_features[audio_idx, :count] = frames
                padded_mask[audio_idx, :count] = True
        else:
            audio_counts = []

        input_ids, image_bound, audio_bound = self._expand_placeholders(
            prompt, image_counts, audio_counts
        )
        output["input_ids"] = input_ids
        output["attention_mask"] = torch.ones_like(input_ids)
        if images:
            output["pixel_values"] = torch.from_numpy(np.stack(pixel_list, axis=0))
            output["image_position_ids"] = torch.from_numpy(
                np.stack(position_list, axis=0)
            )
            output["num_soft_tokens_per_image"] = torch.tensor(
                image_counts, dtype=torch.int64
            )
            output["image_bound"] = image_bound
        if audios:
            output["input_features"] = torch.from_numpy(padded_features)
            output["input_features_mask"] = torch.from_numpy(padded_mask)
            output["num_audio_tokens_per_audio"] = torch.tensor(
                audio_counts, dtype=torch.int64
            )
            output["audio_bound"] = audio_bound
        if return_tensors == "np":
            return {key: value.numpy() for key, value in output.items()}
        return output

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = []
        for message in conversation:
            content = message.get("content")
            if not isinstance(content, list):
                normalized_conversation.append(message)
                continue
            normalized_content = []
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    normalized_content.append(
                        {"type": "text", "text": item.get("text", "")}
                    )
                elif item_type in ("image_url", "image"):
                    normalized_content.append({"type": "image"})
                elif item_type in ("video_url", "video"):
                    raise NotImplementedError(
                        "gemma4_unified chat template does not support video inputs"
                    )
                elif item_type in ("audio_url", "audio"):
                    normalized_content.append({"type": "audio"})
                else:
                    raise NotImplementedError(
                        f"Unsupported gemma4_unified content type: {item_type}"
                    )
            normalized_conversation.append(
                {
                    **message,
                    "role": message.get("role", "user"),
                    "content": normalized_content,
                }
            )
        return self.tokenizer.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        elif isinstance(scheduler_output, SchedulerOutput):
            model_inputs = self._build_model_input_from_batch_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        else:
            raise ValueError(
                "scheduler_output must be an instance of SchedulerOutput or StaticSchedulerOutput"
            )
        self._append_mm_inputs(model_inputs, scheduler_output)
        return model_inputs

    def _scheduled_rows_with_offsets(self, scheduler_output):
        """Yields ``(req_id, req, prefix, compute_len, packed_offset, is_prefill_row)``
        in the same packed order as the base ``build_model_inputs`` helpers."""
        rows = []
        offset = 0
        if isinstance(scheduler_output, StaticSchedulerOutput):
            if not scheduler_output.is_prefill:
                return rows
            if scheduler_output.num_requests != 1:
                raise RuntimeError(
                    "gemma4_unified static prefill requires a single request"
                )
            req = scheduler_output.scheduled_requests[0]
            prefix = int(scheduler_output.prefix_hit_len)
            compute_len = len(req.get_input_tokens()) - prefix
            rows.append((0, req, prefix, compute_len, 0, True))
            return rows
        num_decode = int(getattr(scheduler_output, "num_decode_requests", 0))
        for row, req in enumerate(scheduler_output.scheduled_requests):
            prefix = int(req.num_local_cached_tokens)
            if row < num_decode:
                compute_len = 1
                is_prefill_row = False
            else:
                is_prefill_row = True
                tokens = req.get_input_tokens()
                compute_len = (
                    int(req.num_scheduled_tokens)
                    if req.num_scheduled_tokens is not None
                    else len(tokens) - prefix
                )
            rows.append((row, req, prefix, compute_len, offset, is_prefill_row))
            offset += compute_len
        return rows

    def _append_mm_inputs(
        self,
        model_inputs: dict,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
    ) -> None:
        import torch

        from .. import _core as infinicore

        if not scheduler_output.is_prefill:
            return
        if self.pixel_values_dtype is None:
            raise RuntimeError(
                "gemma4_unified model dtype is missing from config.json; "
                "cannot cast pixel_values"
            )

        pixel_chunks = []
        position_chunks = []
        image_ranges = []
        image_req_ids = []
        audio_chunks = []
        audio_ranges = []
        for (
            req_id,
            req,
            prefix,
            compute_len,
            row_offset,
            is_prefill_row,
        ) in self._scheduled_rows_with_offsets(scheduler_output):
            if not is_prefill_row:
                continue
            processed = getattr(req, "processed_inputs", None)
            if not processed:
                continue
            has_images = "pixel_values" in processed
            has_audio = "input_features" in processed
            if not has_images and not has_audio:
                continue
            compute_end = prefix + compute_len
            if has_images:
                bounds = torch.as_tensor(processed["image_bound"], dtype=torch.int64)
                pixels = processed["pixel_values"]
                positions = processed["image_position_ids"]
                counts = processed["num_soft_tokens_per_image"]
                if bounds.ndim != 2 or bounds.shape[-1] != 2:
                    raise RuntimeError(
                        "gemma4_unified image_bound must have shape [num_images, 2]"
                    )
                if not isinstance(pixels, torch.Tensor) or pixels.ndim != 3:
                    raise RuntimeError(
                        "gemma4_unified pixel_values must be a tensor "
                        "[num_images, max_soft_tokens, patch_dim]"
                    )
                if not isinstance(positions, torch.Tensor) or positions.ndim != 3:
                    raise RuntimeError(
                        "gemma4_unified image_position_ids must be a tensor "
                        "[num_images, max_soft_tokens, 2]"
                    )
                num_images = int(bounds.shape[0])
                if (
                    pixels.shape[0] != num_images
                    or positions.shape[0] != num_images
                    or len(counts) != num_images
                ):
                    raise RuntimeError(
                        "gemma4_unified image inputs count mismatch between pixel_values, "
                        "image_position_ids, num_soft_tokens_per_image and image_bound"
                    )
                for image_idx in range(num_images):
                    start = int(bounds[image_idx, 0].item())
                    end = int(bounds[image_idx, 1].item())
                    if start < 0 or end < start:
                        raise RuntimeError(
                            "gemma4_unified image_bound range is invalid"
                        )
                    if end <= prefix:
                        # The whole image span is already in the KV cache (prefix hit).
                        continue
                    if start < prefix or end > compute_end:
                        raise RuntimeError(
                            "gemma4_unified does not support chunked or partially cached "
                            "image spans"
                        )
                    count = int(counts[image_idx])
                    if end - start != count:
                        raise RuntimeError(
                            "gemma4_unified image placeholder span length does not match "
                            "num_soft_tokens_per_image"
                        )
                    packed_start = row_offset + (start - prefix)
                    image_ranges.extend([packed_start, packed_start + count])
                    # Only the valid rows (HF strips padding after `num_soft_tokens`).
                    chunk_pixels = pixels[image_idx, :count].to(self.pixel_values_dtype)
                    chunk_positions = positions[image_idx, :count].to(torch.int64)
                    pixel_chunks.append(chunk_pixels.contiguous())
                    position_chunks.append(chunk_positions.contiguous())
                    image_req_ids.append(req_id)
            if has_audio:
                bounds = torch.as_tensor(processed["audio_bound"], dtype=torch.int64)
                features = processed["input_features"]
                mask = processed["input_features_mask"]
                counts = processed["num_audio_tokens_per_audio"]
                if bounds.ndim != 2 or bounds.shape[-1] != 2:
                    raise RuntimeError(
                        "gemma4_unified audio_bound must have shape [num_audios, 2]"
                    )
                if not isinstance(features, torch.Tensor) or features.ndim != 3:
                    raise RuntimeError(
                        "gemma4_unified input_features must be a tensor "
                        "[num_audios, max_frames, audio_embed_dim]"
                    )
                if (
                    not isinstance(mask, torch.Tensor)
                    or mask.ndim != 2
                    or mask.shape[0] != features.shape[0]
                    or mask.shape[1] != features.shape[1]
                ):
                    raise RuntimeError(
                        "gemma4_unified input_features_mask must be a tensor "
                        "[num_audios, max_frames]"
                    )
                if int(features.shape[2]) != self.audio_embed_dim:
                    raise RuntimeError(
                        "gemma4_unified input_features width does not match audio_embed_dim"
                    )
                num_audios = int(bounds.shape[0])
                if features.shape[0] != num_audios or len(counts) != num_audios:
                    raise RuntimeError(
                        "gemma4_unified audio inputs count mismatch between input_features, "
                        "input_features_mask, num_audio_tokens_per_audio and audio_bound"
                    )
                for audio_idx in range(num_audios):
                    start = int(bounds[audio_idx, 0].item())
                    end = int(bounds[audio_idx, 1].item())
                    if start < 0 or end < start:
                        raise RuntimeError(
                            "gemma4_unified audio_bound range is invalid"
                        )
                    if end <= prefix:
                        # The whole audio span is already in the KV cache (prefix hit).
                        continue
                    if start < prefix or end > compute_end:
                        raise RuntimeError(
                            "gemma4_unified does not support chunked or partially cached "
                            "audio spans"
                        )
                    count = int(counts[audio_idx])
                    if end - start != count:
                        raise RuntimeError(
                            "gemma4_unified audio placeholder span length does not match "
                            "num_audio_tokens_per_audio"
                        )
                    if count <= 0 or not bool(mask[audio_idx, :count].all()):
                        raise RuntimeError(
                            "gemma4_unified input_features_mask does not mark "
                            "num_audio_tokens_per_audio frames valid"
                        )
                    if bool(mask[audio_idx, count:].any()):
                        raise RuntimeError(
                            "gemma4_unified input_features_mask marks valid frames beyond "
                            "num_audio_tokens_per_audio"
                        )
                    packed_start = row_offset + (start - prefix)
                    audio_ranges.extend([packed_start, packed_start + count])
                    chunk_frames = features[audio_idx, :count].to(
                        self.pixel_values_dtype
                    )
                    audio_chunks.append(chunk_frames.contiguous())
        if not pixel_chunks and not audio_chunks:
            return
        if pixel_chunks:
            model_inputs["pixel_values"] = [
                infinicore.from_torch(chunk) for chunk in pixel_chunks
            ]
            # `tgt_sizes` transports HF `image_position_ids` ([count, 2] int64 per image):
            # the shared InfinilmModel::Input has no dedicated image_position_ids field.
            model_inputs["tgt_sizes"] = [
                infinicore.from_torch(chunk) for chunk in position_chunks
            ]
            model_inputs["image_req_ids"] = image_req_ids
        if audio_chunks:
            # `image_grid_thw` is unused by gemma4_unified's image path; its existing
            # engine plumbing transports the per-audio waveform frames [M_i, 640].
            model_inputs["image_grid_thw"] = [
                infinicore.from_torch(chunk) for chunk in audio_chunks
            ]
        # Shared host range vector convention: image spans first, then audio spans
        # (see gemma4_unified_text.cpp and M6 report).
        model_inputs["visual_token_ranges"] = image_ranges + audio_ranges

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        if video_ids:
            raise NotImplementedError(
                "gemma4_unified cache token mapping does not support video inputs"
            )
        image_ids = image_ids or []
        audio_ids = audio_ids or []
        mm_token_index_list = []
        image_idx = 0
        audio_idx = 0
        i = 0
        total = len(prompt_token_ids)
        while i < total:
            token_int = _to_int(prompt_token_ids[i])
            if token_int == self.image_token_id:
                start = i
                while i < total and _to_int(prompt_token_ids[i]) == self.image_token_id:
                    i += 1
                if image_idx >= len(image_ids):
                    raise RuntimeError(
                        "The number of gemma4_unified image token spans exceeds image inputs"
                    )
                mm_token_index_list.append(
                    {
                        "start_index": start,
                        "end_index": i - 1,
                        "identifier": image_ids[image_idx],
                    }
                )
                image_idx += 1
                continue
            if token_int == self.audio_token_id:
                start = i
                while i < total and _to_int(prompt_token_ids[i]) == self.audio_token_id:
                    i += 1
                if audio_idx >= len(audio_ids):
                    raise RuntimeError(
                        "The number of gemma4_unified audio token spans exceeds audio inputs"
                    )
                mm_token_index_list.append(
                    {
                        "start_index": start,
                        "end_index": i - 1,
                        "identifier": audio_ids[audio_idx],
                    }
                )
                audio_idx += 1
                continue
            i += 1
        if image_idx != len(image_ids):
            raise RuntimeError(
                "The number of gemma4_unified image token spans does not match image inputs"
            )
        if audio_idx != len(audio_ids):
            raise RuntimeError(
                "The number of gemma4_unified audio token spans does not match audio inputs"
            )
        return mm_token_index_list
