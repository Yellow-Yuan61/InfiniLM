import base64
import binascii
import hashlib
from io import BytesIO
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _load_audio(audio_url):
    """Resolve one audio_url into processor-ready bytes plus an identifier.

    Mirrors ``_load_image`` (same data-URL handling/id convention): a
    ``data:audio/...;base64,...`` payload is base64-decoded to bytes and a local path
    is read to bytes here; WAV decoding, resampling and framing stay in the processor
    (``Gemma4UnifiedProcessor``). Unsupported URL shapes fail loudly.
    """
    if not isinstance(audio_url, str):
        raise TypeError(
            "Invalid audio_url url: expected a string (local path or "
            f"data:audio/...;base64 URI), got {type(audio_url).__name__}."
        )
    if not audio_url:
        raise ValueError("Invalid audio_url url: empty string.")

    if audio_url.startswith("data:"):
        if not audio_url.startswith("data:audio/"):
            media_type = audio_url.split(",", 1)[0]
            raise ValueError(
                f"Unsupported audio data URL media type: {media_type!r}; "
                "expected data:audio/...;base64,..."
            )
        try:
            header, encoded = audio_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc
        if ";base64" not in header:
            raise ValueError(
                "data audio URL must be base64-encoded (data:audio/...;base64,...)."
            )
        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc

        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        return audio_data, audio_id

    if audio_url.startswith(("http://", "https://")):
        raise NotImplementedError(
            "Remote audio URLs are not supported; pass a local WAV path or a "
            "data:audio/...;base64,... URI."
        )

    with open(audio_url, "rb") as audio_file:
        audio_data = audio_file.read()
    return audio_data, audio_url


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                # Multimodal input dispatch extension point (H9 / T15): resolve
                # audio_url payloads for processors with audio support. llm.py already
                # wires audios -> processor and audio_urls -> audio_ids
                # (llm.py:690-708 and llm.py:1191-1211).
                audio_item = item.get("audio_url")
                if not isinstance(audio_item, dict) or "url" not in audio_item:
                    raise ValueError(
                        "audio_url content item requires an 'audio_url' object with a "
                        "'url' field."
                    )
                audio, audio_id = _load_audio(audio_item["url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:  # TODO support audio
                raise NotImplementedError("Only image/video input is supported for now")

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
