# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Xinference ASR adapter for TelegramMessenger/TinyASR (libtinyasr C API)."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...constants import XINFERENCE_CACHE_DIR
from ...core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ...core.realtime.protocol import RealtimeError
from ..realtime import RealtimeSession
from .realtime import PCM_FORMAT, validate_config
from .tinyasr_runtime import (
    SAMPLE_RATE,
    TinyASRCatalog,
    TinyASRLibrary,
    TinyASRLiveSessionHandle,
    TinyASRPackHandle,
    TinyLIDHandle,
    ensure_unpacked,
    format_words_to_text,
    load_tinyasr_library,
    read_model_bytes,
    resolve_local_catalog,
    words_to_segments,
)

if TYPE_CHECKING:
    from ...core.realtime.runtime import RealtimeRuntime
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)

_LID_MAX_SECONDS = 60
_LID_MAX_SAMPLES = _LID_MAX_SECONDS * SAMPLE_RATE
_REALTIME_LID_CHECKPOINTS = (
    (1.0, 0.85),
    (2.0, 0.75),
    (5.0, 0.60),
    (10.0, 0.60),
    (20.0, 0.60),
)
_REALTIME_LID_FINAL_MIN_PROB = 0.40


def _parse_language_list(
    value: Optional[Union[str, Sequence[str]]],
) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
        return items or None
    if isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value if str(part).strip()]
        return items or None
    raise ValueError("languages must be a comma-separated string or list of strings.")


def _decode_wav_bytes(audio: bytes) -> np.ndarray:
    """Decode standard PCM WAV audio without FFmpeg."""
    with wave.open(io.BytesIO(audio), "rb") as wav:
        channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        framerate = wav.getframerate()
        nframes = wav.getnframes()
        raw = wav.readframes(nframes)

    if channels < 1 or framerate <= 0 or nframes <= 0:
        raise InvalidAudioInputError("Invalid audio file: empty WAV stream.")

    if sampwidth == 1:
        samples = (
            np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            triplets[:, 0].astype(np.int32)
            | (triplets[:, 1].astype(np.int32) << 8)
            | (triplets[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise InvalidAudioInputError(
            f"Unsupported WAV sample width without FFmpeg: {sampwidth} bytes."
        )

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if framerate != SAMPLE_RATE:
        target_len = max(1, int(round(samples.size * SAMPLE_RATE / framerate)))
        x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)


def decode_audio_to_16k_mono_float32(audio: bytes) -> np.ndarray:
    """Decode uploaded audio bytes to 16 kHz mono float32 in [-1, 1]."""
    if not audio:
        raise InvalidAudioInputError("Invalid audio file: audio is empty.")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        # Use a temporary file so container formats with trailing metadata (e.g. M4A/MP4)
        # can seek reliably across Linux, macOS, and Windows FFmpeg builds.
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = Path(tmp_dir) / "input"
            src_path.write_bytes(audio)
            try:
                result = subprocess.run(
                    [
                        ffmpeg,
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(src_path),
                        "-map",
                        "0:a:0",
                        "-ac",
                        "1",
                        "-ar",
                        str(SAMPLE_RATE),
                        "-f",
                        "f32le",
                        "pipe:1",
                    ],
                    capture_output=True,
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise InvalidAudioInputError(
                    "Invalid audio file: unable to decode audio."
                ) from exc
        if not result.stdout:
            raise InvalidAudioInputError(
                "Invalid audio file: FFmpeg returned no audio samples."
            )
        samples = np.frombuffer(result.stdout, dtype="<f4")
        if not np.isfinite(samples).all():
            raise InvalidAudioInputError("Invalid audio file: non-finite samples.")
        return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)

    # Pure-Python fallback for PCM WAV when FFmpeg is absent.
    try:
        return _decode_wav_bytes(audio)
    except InvalidAudioInputError:
        raise
    except Exception as exc:
        raise InvalidAudioInputError(
            "Invalid audio file: FFmpeg is not installed and input is not a standard PCM WAV."
        ) from exc


class TinyASRModel:
    """Multilingual streaming and file ASR model backed by `libtinyasr`."""

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        library_path: Optional[str] = None,
        threads: Optional[int] = None,
        languages: Optional[Union[str, Sequence[str]]] = None,
        default_language: Optional[str] = None,
        preload_languages: Optional[Union[str, Sequence[str]]] = None,
        max_loaded_packs: int = 4,
        enable_paragraphing: bool = True,
        beam: int = 0,
        low_cpu: bool = False,
        unpacked_cache_dir: Optional[str] = None,
        auto_build: bool = True,
        realtime: bool = False,
        **kwargs: Any,
    ) -> None:
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._library_path = library_path
        self._threads = (
            max(1, int(threads))
            if threads is not None
            else max(1, min(4, os.cpu_count() or 1))
        )
        self._configured_languages = _parse_language_list(languages)
        self._configured_default_language = (
            default_language.strip() if isinstance(default_language, str) else None
        )
        self._configured_preload_languages = _parse_language_list(preload_languages)
        if max_loaded_packs < 1:
            raise ValueError("max_loaded_packs must be >= 1.")
        self._max_loaded_packs = int(max_loaded_packs)
        self._enable_paragraphing = bool(enable_paragraphing)
        if beam < 0:
            raise ValueError("beam must be >= 0.")
        self._beam = int(beam)
        self._low_cpu = bool(low_cpu)
        self._unpacked_cache_dir = (
            Path(unpacked_cache_dir) if unpacked_cache_dir else None
        )
        self._auto_build = bool(auto_build)
        if not isinstance(realtime, bool):
            raise ValueError("realtime must be a boolean.")
        self._realtime_enabled = realtime
        self._extra_kwargs = kwargs

        self._lib: Optional[TinyASRLibrary] = None
        self._catalog: Optional[TinyASRCatalog] = None
        self._lid: Optional[TinyLIDHandle] = None
        self._vad_unpacked: Optional[Path] = None
        self._para_unpacked: Optional[Path] = None
        self._allowed_canonical_languages: Tuple[str, ...] = ()
        self._default_language: Optional[str] = None
        self._lid_candidates: str = ""
        self._packs: "OrderedDict[Path, TinyASRPackHandle]" = OrderedDict()
        # Locks are created lazily in load() so xoscar can pickle the model
        # instance when shipping it to a worker subpool before load().
        self._pack_lock: Optional[threading.Lock] = None
        self._lid_lock: Optional[threading.Lock] = None

    @property
    def model_ability(self):
        return self.model_family.model_ability

    def _get_unpacked_dir(self) -> Path:
        if self._unpacked_cache_dir is not None:
            return self._unpacked_cache_dir
        resolved = str(Path(self._model_path).resolve())
        digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
        return Path(XINFERENCE_CACHE_DIR) / "v2" / ".tinyasr_unpacked" / digest

    def _get_pack_lock(self) -> threading.Lock:
        if self._pack_lock is None:
            self._pack_lock = threading.Lock()
        return self._pack_lock

    def _get_lid_lock(self) -> threading.Lock:
        if self._lid_lock is None:
            self._lid_lock = threading.Lock()
        return self._lid_lock

    def load(self) -> None:
        if self._lib is not None:
            return
        self._get_pack_lock()
        self._get_lid_lock()
        try:
            self._lib = load_tinyasr_library(
                library_path=self._library_path,
                model_path=self._model_path,
                auto_build=self._auto_build,
            )
            self._catalog = resolve_local_catalog(
                self._model_path, self._lib.api_version
            )
            unpacked_dir = self._get_unpacked_dir()
            self._vad_unpacked = ensure_unpacked(self._catalog.vad_path, unpacked_dir)

            if self._enable_paragraphing and self._catalog.para_path is not None:
                self._para_unpacked = ensure_unpacked(
                    self._catalog.para_path, unpacked_dir
                )
            else:
                self._para_unpacked = None

            if self._catalog.lid_path is not None:
                lid_bytes = read_model_bytes(self._catalog.lid_path)
                vad_bytes = self._vad_unpacked.read_bytes()
                self._lid = self._lib.load_lid(
                    lid_bytes, vad_bytes=vad_bytes, threads=self._threads
                )

            if self._configured_languages is not None:
                allowed: List[str] = []
                for code in self._configured_languages:
                    resolved = self._catalog.resolve_language(code)
                    if resolved is None:
                        raise ValueError(
                            f"Configured TinyASR language {code!r} is not available in "
                            f"{self._model_path}."
                        )
                    if resolved[0] not in allowed:
                        allowed.append(resolved[0])
                self._allowed_canonical_languages = tuple(allowed)
            else:
                self._allowed_canonical_languages = self._catalog.canonical_languages

            if self._configured_default_language:
                resolved_default = self._catalog.resolve_language(
                    self._configured_default_language
                )
                if resolved_default is None:
                    raise ValueError(
                        f"Configured default_language "
                        f"{self._configured_default_language!r} "
                        f"is not available in {self._model_path}."
                    )
                if (
                    self._configured_languages is not None
                    and resolved_default[0] not in self._allowed_canonical_languages
                ):
                    raise ValueError(
                        f"Configured default_language "
                        f"{self._configured_default_language!r} "
                        f"(resolved to {resolved_default[0]!r}) conflicts with "
                        f"configured languages "
                        f"{list(self._allowed_canonical_languages)}."
                    )
                self._default_language = resolved_default[0]
            else:
                en_resolved = self._catalog.resolve_language("en")
                if (
                    en_resolved is not None
                    and en_resolved[0] in self._allowed_canonical_languages
                ):
                    self._default_language = en_resolved[0]
                else:
                    self._default_language = self._allowed_canonical_languages[0]

            self._lid_candidates = self._catalog.build_lid_candidates(
                self._allowed_canonical_languages
                if self._configured_languages is not None
                else None
            )

            # Preload at least the default language pack (or user-requested packs) to verify
            # native runtime + unpacked model files eagerly during startup.
            preload = self._configured_preload_languages or [self._default_language]
            for code in preload[: self._max_loaded_packs]:
                resolved = self._catalog.resolve_language(code)
                if resolved is None:
                    raise ValueError(
                        f"Configured preload language {code!r} is not available in "
                        f"{self._model_path}."
                    )
                self._get_or_load_pack(resolved[1])
        except BaseException:
            self.stop()
            raise

        logger.info(
            "Loaded TinyASR (API v%d, %d language variants, lid=%s, para=%s, default=%s)",
            self._lib.api_version,
            len(self._allowed_canonical_languages),
            self._lid is not None,
            self._para_unpacked is not None,
            self._default_language,
        )

    def stop(self) -> None:
        with self._get_pack_lock():
            packs = list(self._packs.values())
            self._packs.clear()
        for pack in packs:
            pack.close()
        with self._get_lid_lock():
            lid, self._lid = self._lid, None
        if lid is not None:
            lid.close()
        self._lib = None
        self._catalog = None
        self._vad_unpacked = None
        self._para_unpacked = None

    def _get_or_load_pack(self, pack_source: Path) -> TinyASRPackHandle:
        if self._lib is None or self._vad_unpacked is None:
            raise RuntimeError("TinyASR model is not loaded.")
        key = pack_source.resolve()
        with self._get_pack_lock():
            existing = self._packs.get(key)
            if existing is not None:
                self._packs.move_to_end(key)
                return existing

            unpacked_asr = ensure_unpacked(pack_source, self._get_unpacked_dir())
            pack = self._lib.load_pack(
                unpacked_asr,
                self._vad_unpacked,
                para_path=self._para_unpacked,
                threads=self._threads,
            )
            self._packs[key] = pack
            while len(self._packs) > self._max_loaded_packs:
                _, evicted = self._packs.popitem(last=False)
                evicted.close()
            return pack

    def _resolve_requested_language(
        self, language: Optional[str]
    ) -> Optional[Tuple[str, Path]]:
        if self._catalog is None:
            raise RuntimeError("TinyASR model is not loaded.")
        if language is None:
            return None
        cleaned = language.strip()
        if not cleaned or cleaned.lower() == "auto":
            return None
        resolved = self._catalog.resolve_language(cleaned)
        if resolved is None:
            raise InvalidModelRequestError(
                f"Unsupported TinyASR language: {language!r}."
            )
        if (
            self._configured_languages is not None
            and resolved[0] not in self._allowed_canonical_languages
        ):
            raise InvalidModelRequestError(
                f"Language {language!r} is disabled by this TinyASR instance's "
                "languages configuration."
            )
        return resolved

    def _detect_language(
        self, samples: np.ndarray
    ) -> Optional[Tuple[str, Path, float]]:
        if self._catalog is None or self._default_language is None:
            raise RuntimeError("TinyASR model is not loaded.")

        if len(self._allowed_canonical_languages) == 1 or self._lid is None:
            resolved = self._catalog.resolve_language(self._default_language)
            assert resolved is not None
            return resolved[0], resolved[1], 1.0

        head = samples[:_LID_MAX_SAMPLES]
        with self._get_lid_lock():
            lid = self._lid
            if lid is None:
                resolved = self._catalog.resolve_language(self._default_language)
                assert resolved is not None
                return resolved[0], resolved[1], 1.0
            detected = lid.detect(head, candidates=self._lid_candidates or None)

        if detected is None:
            return None

        detected_code, prob = detected
        resolved = self._catalog.resolve_language(detected_code)
        if resolved is None or (
            self._configured_languages is not None
            and resolved[0] not in self._allowed_canonical_languages
        ):
            resolved = self._catalog.resolve_language(self._default_language)
            assert resolved is not None
        return resolved[0], resolved[1], prob

    @staticmethod
    def _validate_transcription_options(
        response_format: str,
        temperature: float,
        timestamp_granularities: Optional[List[str]],
        kwargs: Dict[str, Any],
    ) -> Tuple[
        Optional[set[str]],
        int,
        Optional[Tuple[Optional[str], Optional[str], Optional[str], float]],
    ]:
        if response_format not in ("json", "verbose_json"):
            raise InvalidModelRequestError(
                f"Unsupported response format: {response_format}. "
                "TinyASR supports 'json' and 'verbose_json' (plus 'text', 'srt', 'vtt' via API)."
            )
        if temperature != 0:
            raise InvalidModelRequestError(
                "`temperature` is not supported for TinyASR and must be 0."
            )

        granularities: Optional[set[str]] = None
        if timestamp_granularities is not None:
            if response_format != "verbose_json":
                raise InvalidModelRequestError(
                    "`timestamp_granularities` requires response_format='verbose_json'."
                )
            granularities = set(timestamp_granularities)
            if not granularities or not granularities <= {"segment", "word"}:
                raise InvalidModelRequestError(
                    f"Unsupported timestamp_granularities: {timestamp_granularities}."
                )

        allowed_extra = {
            "beam",
            "context_title",
            "context_description",
            "context_caption",
            "context_score",
        }
        unknown = set(kwargs) - allowed_extra
        if unknown:
            raise InvalidModelRequestError(
                f"Unsupported transcription option: {sorted(unknown)[0]}."
            )

        beam_val = kwargs.get("beam")
        if beam_val is not None:
            if (
                isinstance(beam_val, bool)
                or not isinstance(beam_val, int)
                or beam_val < 0
            ):
                raise InvalidModelRequestError("`beam` must be a non-negative integer.")
            beam = beam_val
        else:
            beam = -1  # sentinel for model default

        title = kwargs.get("context_title")
        description = kwargs.get("context_description")
        caption = kwargs.get("context_caption")
        score = kwargs.get("context_score", 0.0)
        for name, val in (
            ("context_title", title),
            ("context_description", description),
            ("context_caption", caption),
        ):
            if val is not None and not isinstance(val, str):
                raise InvalidModelRequestError(f"`{name}` must be a string.")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise InvalidModelRequestError("`context_score` must be a number.")

        context = (
            (title, description, caption, float(score))
            if any(x is not None for x in (title, description, caption))
            else None
        )
        return granularities, beam, context

    @staticmethod
    def _format_response(
        response_format: str,
        text: str,
        language: str,
        duration: float,
        words: Sequence[Dict[str, Any]],
        granularities: Optional[set[str]],
    ) -> Dict[str, Any]:
        if response_format == "json":
            return {"text": text}

        result: Dict[str, Any] = {
            "task": "transcribe",
            "language": language,
            "duration": round(duration, 3),
            "text": text,
        }
        effective = granularities or {"segment"}
        if "segment" in effective:
            result["segments"] = words_to_segments(words, text)
        if "word" in effective:
            result["words"] = [
                {
                    "word": w["text"],
                    "start": round(float(w.get("start", 0.0)), 3),
                    "end": round(float(w.get("end", 0.0)), 3),
                }
                for w in words
                if w.get("text") not in ("", "\n", "\n\n")
            ]
        return result

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if self._lib is None or self._catalog is None:
            raise RuntimeError("TinyASR model is not loaded.")

        granularities, req_beam, extra_context = self._validate_transcription_options(
            response_format, temperature, timestamp_granularities, kwargs
        )
        explicit = self._resolve_requested_language(language)
        samples = decode_audio_to_16k_mono_float32(audio)
        duration = float(samples.size) / SAMPLE_RATE

        if explicit is not None:
            resolved_lang, pack_path = explicit
        else:
            detected = self._detect_language(samples)
            if detected is None:
                fallback_lang = self._default_language or "en"
                return self._format_response(
                    response_format, "", fallback_lang, duration, (), granularities
                )
            resolved_lang, pack_path, _ = detected

        if prompt and isinstance(prompt, str) and prompt.strip():
            if extra_context is None:
                context: Optional[
                    Tuple[Optional[str], Optional[str], Optional[str], float]
                ] = (None, None, prompt.strip(), 0.0)
            else:
                title, description, caption, score = extra_context
                combined_caption = (
                    f"{caption}\n{prompt.strip()}" if caption else prompt.strip()
                )
                context = (title, description, combined_caption, score)
        else:
            context = extra_context

        beam = self._beam if req_beam < 0 else req_beam
        pack = self._get_or_load_pack(pack_path)
        actual_lang, words = pack.transcribe_file(
            samples, resolved_lang, beam=beam, context=context
        )
        text = format_words_to_text(words)
        return self._format_response(
            response_format, text, actual_lang, duration, words, granularities
        )

    def translations(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise InvalidModelRequestError("TinyASR does not support translations API.")

    def get_realtime_capabilities(self) -> Dict[str, Any]:
        if not self._realtime_enabled or self._lib is None or self._catalog is None:
            return {}
        return {
            "protocol_versions": [1],
            "tasks": {
                "audio.transcription": {
                    "input_modalities": ["audio"],
                    "output_modalities": ["text"],
                    "input_formats": [PCM_FORMAT.copy()],
                    "partial_results": True,
                    "execution_mode": "streaming",
                    "server_vad": True,
                    "request_batching": False,
                }
            },
        }

    def create_realtime_session(
        self, config: Dict[str, Any], runtime: "RealtimeRuntime"
    ) -> "TinyASRRealtimeSession":
        if not self._realtime_enabled:
            raise ValueError("Realtime input is not enabled for this model instance.")
        if self._lib is None or self._catalog is None:
            raise ValueError("TinyASR model is not loaded.")
        return TinyASRRealtimeSession(self, config, runtime)


class TinyASRRealtimeSession(RealtimeSession):
    """Streaming WebSocket transcription session backed by `tinyasr_session_*`."""

    def __init__(
        self,
        owner: TinyASRModel,
        config: Dict[str, Any],
        runtime: "RealtimeRuntime",
    ) -> None:
        super().__init__(runtime.limits.output_queue_size)
        parameters = validate_config(config)

        self._owner = owner
        self._runtime = runtime
        self._hotwords = parameters["hotwords"]
        self._context = (
            (", ".join(self._hotwords), None, None, 0.0) if self._hotwords else None
        )

        requested_lang = parameters["language"]
        if requested_lang.strip().lower() == "auto":
            self._auto_detect = owner._lid is not None and (
                len(owner._allowed_canonical_languages) > 1
            )
            assert owner._default_language is not None
            assert owner._catalog is not None
            resolved = owner._catalog.resolve_language(owner._default_language)
            assert resolved is not None
            self._language, self._pack_path = resolved
        else:
            self._auto_detect = False
            try:
                resolved = owner._resolve_requested_language(requested_lang)
            except InvalidModelRequestError as exc:
                raise RealtimeError("invalid_config", str(exc)) from exc
            assert resolved is not None
            self._language, self._pack_path = resolved

        self._session: Optional[TinyASRLiveSessionHandle] = None
        self._pending = bytearray()
        self._audio_history: np.ndarray = np.empty(0, dtype=np.float32)
        self._lid_checkpoint_idx = 0
        self._total_samples = 0
        self._committed_words: List[Dict[str, Any]] = []
        self._partial_text = ""
        self._ended = False

    def _open_native_session(self, language: str, pack_path: Path) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        pack = self._owner._get_or_load_pack(pack_path)
        self._session = pack.open_session(
            language,
            beam=self._owner._beam,
            low_cpu=self._owner._low_cpu,
            context=self._context,
        )
        self._language = self._session.language or language
        self._pack_path = pack_path

    def _apply_events(self, events: Sequence[Dict[str, Any]]) -> bool:
        changed = False
        for event in events:
            ev_type = event.get("type")
            if ev_type == "commit":
                words = event.get("words") or []
                if words:
                    self._committed_words.extend(words)
                    self._partial_text = ""
                    changed = True
            elif ev_type == "replace":
                self._committed_words = list(event.get("words") or [])
                self._partial_text = ""
                changed = True
            elif ev_type == "partial":
                open_words = event.get("open") or []
                tail_words = event.get("tail") or []
                partial = format_words_to_text([*open_words, *tail_words])
                if partial != self._partial_text:
                    self._partial_text = partial
                    changed = True
        return changed

    def _maybe_switch_language(self, final: bool) -> bool:
        if (
            not self._auto_detect
            or self._audio_history.size == 0
            or self._audio_history.size != self._total_samples
        ):
            return False

        seconds = self._audio_history.size / SAMPLE_RATE
        min_prob: Optional[float] = None
        if final:
            min_prob = _REALTIME_LID_FINAL_MIN_PROB
        else:
            while (
                self._lid_checkpoint_idx < len(_REALTIME_LID_CHECKPOINTS)
                and seconds >= _REALTIME_LID_CHECKPOINTS[self._lid_checkpoint_idx][0]
            ):
                min_prob = _REALTIME_LID_CHECKPOINTS[self._lid_checkpoint_idx][1]
                self._lid_checkpoint_idx += 1

        if min_prob is None:
            return False

        detected = self._owner._detect_language(self._audio_history)
        if detected is None:
            return False
        new_lang, new_pack, prob = detected
        if prob < min_prob or new_lang == self._language:
            return False

        # Re-decode accumulated audio in the newly identified language.
        self._committed_words.clear()
        self._partial_text = ""
        self._open_native_session(new_lang, new_pack)
        assert self._session is not None
        self._apply_events(self._session.push(self._audio_history))
        return True

    def _snapshot(self, final: bool) -> Dict[str, Any]:
        full_text = format_words_to_text(self._committed_words)
        segments = words_to_segments(self._committed_words, full_text)
        sentences = [
            {
                "start": int(round(seg["start"] * 1000)),
                "end": int(round(seg["end"] * 1000)),
                "text": seg["text"],
            }
            for seg in segments
        ]
        data: Dict[str, Any] = {
            "sentences": sentences,
            "partial": "" if final else self._partial_text,
            "duration_ms": self._total_samples * 1000 // SAMPLE_RATE,
            "is_final": final,
            "language": self._language,
        }
        if final:
            data["text"] = full_text
        return data

    def _process_pcm(self, pcm: bytes, final: bool) -> Optional[Dict[str, Any]]:
        if self._session is None:
            self._open_native_session(self._language, self._pack_path)
        assert self._session is not None

        changed = False
        if pcm:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            self._total_samples += samples.size
            if self._total_samples > self._runtime.limits.max_duration * SAMPLE_RATE:
                raise RealtimeError(
                    "duration_exceeded", "Maximum audio duration exceeded"
                )
            if self._auto_detect:
                if self._total_samples <= _LID_MAX_SAMPLES:
                    self._audio_history = np.concatenate((self._audio_history, samples))
                else:
                    # History no longer covers all processed samples; disable
                    # further language switching so a late reset cannot drop
                    # audio beyond _LID_MAX_SAMPLES.
                    self._auto_detect = False
                    self._audio_history = np.empty(0, dtype=np.float32)
            if self._apply_events(self._session.push(samples)):
                changed = True
            if self._maybe_switch_language(final=False):
                changed = True

        if final:
            if self._maybe_switch_language(final=True):
                changed = True
            self._apply_events(self._session.finish())
            return self._snapshot(final=True)

        return self._snapshot(final=False) if changed else None

    async def receive_input(self, frame: bytes) -> None:
        if self._closed or self._ended:
            raise RealtimeError("invalid_state", "Session no longer accepts audio")
        self._pending.extend(frame)
        size = len(self._pending) // 2 * 2
        if not size:
            return
        pcm = bytes(self._pending[:size])
        del self._pending[:size]
        snapshot = await self._runtime.invoke(self._process_pcm, pcm, False)
        if snapshot is not None and not self._closed:
            await self.emit(snapshot)

    async def finish_input(self) -> None:
        if self._closed or self._ended:
            raise RealtimeError("invalid_state", "Session no longer accepts audio")
        self._ended = True
        if len(self._pending) % 2:
            raise RealtimeError("invalid_audio", "Incomplete PCM16 sample at input.end")
        pcm = bytes(self._pending)
        self._pending.clear()
        snapshot = await self._runtime.invoke(self._process_pcm, pcm, True)
        if not self._closed:
            if snapshot is not None:
                await self.emit(snapshot)
            await self.end_outputs()

    def observations(self) -> Dict[str, Any]:
        return {
            "processed_samples": self._total_samples,
            "language": self._language,
        }

    async def close(self, reason: str) -> None:
        await super().close(reason)
        if self._session is not None:
            self._session.close()
            self._session = None
        self._pending.clear()
        self._audio_history = np.empty(0, dtype=np.float32)
        self._committed_words.clear()
        self._partial_text = ""
