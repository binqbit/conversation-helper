import contextlib
import json
import os
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union, cast

from .openai_client import get_openai_client

DEFAULT_TRANSCRIPTION_MODEL = os.getenv("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe")
CONFIGURED_RESPONSE_FORMAT = os.getenv("OPENAI_TRANSCRIPTION_RESPONSE_FORMAT")
FALLBACK_RESPONSE_FORMATS = ("verbose_json", "json", "text")


def _extract_field(response: Union[dict, object], field: str) -> Optional[str]:
    if isinstance(response, dict):
        value = response.get(field)
        return value.strip() if isinstance(value, str) else value
    value = getattr(response, field, None)
    return value.strip() if isinstance(value, str) else value


def _prepare_audio_file(
    audio_source: Union[str, Path, BinaryIO],
    stack: contextlib.ExitStack,
) -> BinaryIO:
    if isinstance(audio_source, (str, Path)):
        path = Path(audio_source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        return stack.enter_context(path.open("rb"))

    if hasattr(audio_source, "seek"):
        try:
            audio_source.seek(0)
        except (OSError, ValueError):
            pass

    return cast(BinaryIO, audio_source)


def _parse_transcription_result(result: Union[str, dict, object]) -> Tuple[str, Optional[str]]:
    if isinstance(result, str):
        trimmed = result.strip()
        if trimmed.startswith("{"):
            try:
                parsed = json.loads(trimmed)
                return _parse_transcription_result(parsed)
            except json.JSONDecodeError:
                pass
        return trimmed, None

    text = _extract_field(result, "text") or ""
    detected_language = _extract_field(result, "language")
    return text.strip(), detected_language


def transcribe_audio(
    audio_source: Union[str, Path, BinaryIO],
    *,
    language: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    client = get_openai_client()

    preferred_formats = []
    if CONFIGURED_RESPONSE_FORMAT:
        preferred_formats.append(CONFIGURED_RESPONSE_FORMAT)
    preferred_formats.extend(fmt for fmt in FALLBACK_RESPONSE_FORMATS if fmt not in preferred_formats)

    last_error: Optional[Exception] = None

    for response_format in preferred_formats:
        request_kwargs = {
            "model": DEFAULT_TRANSCRIPTION_MODEL,
            "response_format": response_format,
        }
        if language:
            request_kwargs["language"] = language

        try:
            with contextlib.ExitStack() as stack:
                audio_file = _prepare_audio_file(audio_source, stack)
                transcription = client.audio.transcriptions.create(file=audio_file, **request_kwargs)
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if "response_format" in message and ("unsupported" in message or "not compatible" in message):
                last_error = exc
                continue
            raise

        return _parse_transcription_result(transcription)

    if last_error:
        raise last_error
    raise RuntimeError("Transcription failed for all response formats.")
