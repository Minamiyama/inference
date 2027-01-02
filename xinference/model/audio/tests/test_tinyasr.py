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

# CI: linux

import asyncio
import fnmatch
import gzip
import io
import json
import pickle
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ....core.realtime.protocol import RealtimeError
from ...cache_manager import CacheManager
from .. import tinyasr, tinyasr_runtime
from ..core import create_audio_model_instance, match_audio
from ..tinyasr import TinyASRModel, decode_audio_to_16k_mono_float32
from ..tinyasr_runtime import (
    ensure_unpacked,
    find_tinyasr_library,
    format_words_to_text,
    inspect_tzf_header,
    resolve_local_catalog,
    resolve_manifest_entries,
    words_to_segments,
)


def _make_tzf_bytes(
    magic: bytes,
    langs: List[str],
    extra_cfg: Optional[Dict[str, int]] = None,
    extra_text: Optional[Dict[str, str]] = None,
) -> bytes:
    buf = bytearray(magic)
    cfg = {"n_langs": len(langs)}
    if extra_cfg:
        cfg.update(extra_cfg)
    buf.extend(struct.pack("<I", len(cfg)))
    for key, val in cfg.items():
        encoded = key.encode("utf-8")
        buf.extend(struct.pack("<H", len(encoded)))
        buf.extend(encoded)
        buf.extend(struct.pack("<i", val))

    if magic >= b"TZF3":
        text = {f"lang.{idx}": code for idx, code in enumerate(langs)}
        if extra_text:
            text.update(extra_text)
        buf.extend(struct.pack("<I", len(text)))
        for key, text_val in text.items():
            k_bytes = key.encode("utf-8")
            v_bytes = text_val.encode("utf-8")
            buf.extend(struct.pack("<H", len(k_bytes)))
            buf.extend(k_bytes)
            buf.extend(struct.pack("<H", len(v_bytes)))
            buf.extend(v_bytes)

    buf.extend(b"\x00" * 16)
    return bytes(buf)


def _write_gz(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(payload)
    return path


def _make_wav_bytes(
    seconds: float = 0.5, sample_rate: int = 16000, channels: int = 1
) -> bytes:
    n_frames = int(seconds * sample_rate)
    t = np.arange(n_frames, dtype=np.float32) / sample_rate
    mono = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    if channels == 2:
        frames = np.stack([mono, mono], axis=1).tobytes()
    else:
        frames = mono.tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)
    return buf.getvalue()


class _FakeSession:
    def __init__(self, language: str, events_fn):
        self.language = language
        self._events_fn = events_fn
        self.context = None
        self.pushed_samples = 0
        self.closed = False

    def set_context(self, title=None, description=None, caption=None, score=0.0):
        self.context = (title, description, caption, score)

    def push(self, samples: np.ndarray) -> List[Dict[str, Any]]:
        self.pushed_samples += int(samples.size)
        return self._events_fn("push", self.language, samples)

    def finish(self) -> List[Dict[str, Any]]:
        return self._events_fn("finish", self.language, np.empty(0, dtype=np.float32))

    def close(self) -> None:
        self.closed = True


class _FakePack:
    def __init__(self, pack_path: Path, transcribe_fn, events_fn):
        self.pack_path = pack_path
        self._transcribe_fn = transcribe_fn
        self._events_fn = events_fn
        self.closed = False
        self.sessions: List[_FakeSession] = []

    def transcribe_file(self, samples, language, beam=0, context=None):
        return self._transcribe_fn(self.pack_path, samples, language, beam, context)

    def open_session(self, language, beam=0, low_cpu=False, context=None):
        sess = _FakeSession(language, self._events_fn)
        if context is not None:
            sess.set_context(*context)
        self.sessions.append(sess)
        return sess

    def close(self) -> None:
        self.closed = True


class _FakeLID:
    def __init__(self, detect_fn):
        self._detect_fn = detect_fn
        self.closed = False
        self.calls: List[Tuple[int, Optional[str]]] = []

    def detect(self, samples, candidates=None):
        self.calls.append((int(samples.size), candidates))
        return self._detect_fn(samples, candidates)

    def close(self) -> None:
        self.closed = True


class _FakeLibrary:
    def __init__(
        self,
        api_version: int = 11,
        transcribe_fn=None,
        detect_fn=None,
        events_fn=None,
    ):
        self.api_version = api_version
        self.loaded_packs: List[Tuple[Path, Path, Optional[Path], int]] = []
        self.pack_handles: List[_FakePack] = []
        self.lid_handles: List[_FakeLID] = []
        self._transcribe_fn = transcribe_fn or (
            lambda pack_path, samples, lang, beam, context: (
                lang,
                [
                    {"text": "Hello,", "start": 0.1, "end": 0.4},
                    {"text": "world.", "start": 0.45, "end": 0.8},
                ],
            )
        )
        self._detect_fn = detect_fn or (lambda samples, candidates: ("en", 0.95))
        self._events_fn = events_fn or (
            lambda kind, lang, samples: (
                [
                    {
                        "type": "partial",
                        "open": [{"text": "Hello", "start": 0.0, "end": 0.2}],
                        "tail": [],
                    }
                ]
                if kind == "push"
                else [
                    {
                        "type": "commit",
                        "words": [{"text": "Hello.", "start": 0.0, "end": 0.4}],
                    }
                ]
            )
        )

    def load_pack(self, asr_path, vad_path, para_path=None, threads=1):
        self.loaded_packs.append((asr_path, vad_path, para_path, threads))
        pack = _FakePack(asr_path, self._transcribe_fn, self._events_fn)
        self.pack_handles.append(pack)
        return pack

    def load_lid(self, lid_bytes, vad_bytes=None, threads=1):
        handle = _FakeLID(self._detect_fn)
        self.lid_handles.append(handle)
        return handle


class _FakeRealtimeRuntime:
    def __init__(self, max_duration: float = 60.0):
        self.limits = SimpleNamespace(output_queue_size=32, max_duration=max_duration)

    async def invoke(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


@pytest.mark.parametrize(
    "hub, revision",
    [("huggingface", "main"), ("modelscope", "master")],
)
def test_tinyasr_catalog_registration_and_allow_patterns(
    monkeypatch, tmp_path, hub, revision
):
    spec = match_audio("TinyASR", download_hub=hub)
    assert spec.model_hub == hub
    assert spec.model_id == "TelegramMessenger/TinyASR"
    assert spec.model_revision == revision
    assert spec.model_family == "tinyasr"
    assert spec.model_ability == ["audio2text"]
    assert spec.multilingual is True
    assert "en" in (spec.model_lang or [])
    assert "zh" in (spec.model_lang or [])
    assert "ru" in (spec.model_lang or [])
    assert "yue" in (spec.model_lang or [])

    patterns = (spec.cache_config or {}).get("allow_patterns")
    assert patterns is not None
    # Runtime assets must match; float32 training checkpoints must NOT match.
    for wanted in (
        "models.json",
        "models/en-ru-uk.tzf.gz",
        "models/zh.tzf.gz",
        "models/silero_vad.onnx.gz",
        "models/tinylid.bin.gz",
        "models/tinypar.tpar.gz",
    ):
        assert any(fnmatch.fnmatchcase(wanted, pat) for pat in patterns)
    for unwanted in (
        "checkpoints/float32/en/model.safetensors",
        "checkpoints/float32/zh/tokenizer.model",
        "train/run.py",
    ):
        assert not any(fnmatch.fnmatchcase(unwanted, pat) for pat in patterns)

    cached_specs = []

    def fake_cache(manager):
        cached_specs.append(manager._model_family)
        return str(tmp_path)

    monkeypatch.setattr(CacheManager, "cache", fake_cache)
    model = create_audio_model_instance(
        "tinyasr-test",
        "TinyASR",
        download_hub=hub,
        enable_virtual_env=False,
        _xinference_cache_only=True,
    )
    assert cached_specs == [spec]
    assert isinstance(model, TinyASRModel)
    # Xoscar pickles newly constructed models before shipping them to a subpool.
    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, TinyASRModel)


def test_resolve_manifest_version_and_variant_rules():
    entries = [
        {
            "languages": ["en", "ru", "uk"],
            "model": "models/en-ru-uk.tzf.gz",
            "version": 10,
        },
        {
            "languages": ["en-US", "en-CA", "en-GB", "en-AU"],
            "model": "models/en.tzf.gz",
            "version": 11,
        },
        {"languages": ["uz"], "model": "models/uz-old.tzf.gz", "version": 10},
        {
            "languages": ["uz-Latn", "uz-Latin-Russian", "uz-Cyrl"],
            "model": "models/uz.tzf.gz",
            "version": 10,
        },
        {"languages": ["fr"], "model": "models/fr-future.tzf.gz", "version": 99},
    ]

    v10 = resolve_manifest_entries(entries, lib_version=10)
    assert v10["en"]["model"] == "models/en-ru-uk.tzf.gz"
    assert "en-US" not in v10
    assert v10["ru"]["model"] == "models/en-ru-uk.tzf.gz"
    assert v10["uz-Latn"]["model"] == "models/uz.tzf.gz"
    assert "uz" not in v10
    assert "fr" not in v10

    v11 = resolve_manifest_entries(entries, lib_version=11)
    assert v11["en-US"]["model"] == "models/en.tzf.gz"
    assert "en" not in v11
    assert v11["ru"]["model"] == "models/en-ru-uk.tzf.gz"


def test_resolve_local_catalog_hf_and_modelscope_compat(tmp_path):
    # Case 1: ModelScope-style snapshot (NO models.json, NO en.tzf.gz, has extra en-fa.tzf.gz)
    ms_dir = tmp_path / "ms_snapshot"
    models_dir = ms_dir / "models"
    _write_gz(models_dir / "silero_vad.onnx.gz", b"vad")
    _write_gz(models_dir / "tinylid.bin.gz", b"lid")
    _write_gz(models_dir / "tinypar.tpar.gz", b"par")
    _write_gz(
        models_dir / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(models_dir / "en-fa.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "fa"]))
    _write_gz(models_dir / "fa.tzf.gz", _make_tzf_bytes(b"TZF7", ["fa"]))
    _write_gz(
        models_dir / "zh.tzf.gz", _make_tzf_bytes(b"TZF7", ["zh-Hans", "zh-Hant"])
    )
    _write_gz(
        models_dir / "ku.tzf.gz", _make_tzf_bytes(b"TZF7", ["ku-Kurmanji", "ku-Sorani"])
    )
    # Custom extra pack discovered solely via local directory TZF header scan
    _write_gz(models_dir / "custom-pack.tzf.gz", _make_tzf_bytes(b"TZF7", ["sw"]))

    ms_catalog = resolve_local_catalog(str(ms_dir), lib_version=11)
    assert ms_catalog.vad_path == models_dir / "silero_vad.onnx.gz"
    assert ms_catalog.lid_path == models_dir / "tinylid.bin.gz"
    assert ms_catalog.para_path == models_dir / "tinypar.tpar.gz"
    assert ms_catalog.resolve_language("en") == ("en", models_dir / "en-ru-uk.tzf.gz")
    assert ms_catalog.resolve_language("fa") == ("fa", models_dir / "fa.tzf.gz")
    assert ms_catalog.resolve_language("zh-CN") == ("zh-Hans", models_dir / "zh.tzf.gz")
    assert ms_catalog.resolve_language("zh-TW") == ("zh-Hant", models_dir / "zh.tzf.gz")
    assert ms_catalog.resolve_language("Chinese") == (
        "zh-Hans",
        models_dir / "zh.tzf.gz",
    )
    assert ms_catalog.resolve_language("sw") == (
        "sw",
        models_dir / "custom-pack.tzf.gz",
    )
    assert ms_catalog.resolve_language("unknown-xx") is None
    # Kurdish passes plain "ku" to tinylid when both variants exist.
    candidates = ms_catalog.build_lid_candidates().split(",")
    assert "ku" in candidates
    assert "ku-Kurmanji" not in candidates

    # Case 2: HuggingFace-style snapshot WITH models.json and v11 en.tzf.gz
    hf_dir = tmp_path / "hf_snapshot"
    hf_models = hf_dir / "models"
    _write_gz(hf_models / "silero_vad.onnx.gz", b"vad")
    _write_gz(
        hf_models / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(
        hf_models / "en.tzf.gz",
        _make_tzf_bytes(b"TZF8", ["en-US", "en-CA", "en-GB", "en-AU"]),
    )
    (hf_dir / "models.json").write_text(
        json.dumps(
            [
                {
                    "languages": ["silero-vad"],
                    "model": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz",
                    "version": 10,
                },
                {
                    "languages": ["en-US", "en-CA", "en-GB", "en-AU"],
                    "model": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en.tzf.gz",
                    "version": 11,
                },
                {
                    "languages": ["en", "ru", "uk"],
                    "model": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
                    "version": 10,
                },
            ]
        ),
        encoding="utf-8",
    )

    hf_catalog_v11 = resolve_local_catalog(str(hf_dir), lib_version=11)
    assert hf_catalog_v11.resolve_language("en") == ("en-US", hf_models / "en.tzf.gz")
    assert hf_catalog_v11.resolve_language("en_GB") == (
        "en-GB",
        hf_models / "en.tzf.gz",
    )
    assert hf_catalog_v11.resolve_language("ru") == (
        "ru",
        hf_models / "en-ru-uk.tzf.gz",
    )

    hf_catalog_v10 = resolve_local_catalog(str(hf_dir), lib_version=10)
    assert hf_catalog_v10.resolve_language("en") == (
        "en",
        hf_models / "en-ru-uk.tzf.gz",
    )


def test_inspect_tzf_header_and_ensure_unpacked(tmp_path):
    tzf8 = _write_gz(
        tmp_path / "en.tzf.gz",
        _make_tzf_bytes(b"TZF8", ["en-US", "en-GB"]),
    )
    assert inspect_tzf_header(tzf8) == (11, ["en-US", "en-GB"])

    zap = tmp_path / "zap.tzf"
    zap.write_bytes(_make_tzf_bytes(b"TZF7", ["ru"], extra_cfg={"arch": 1}))
    assert inspect_tzf_header(zap) == (9, ["ru"])

    unpacked_dir = tmp_path / "unpacked"
    out1 = ensure_unpacked(tzf8, unpacked_dir)
    assert out1 == unpacked_dir / "en.tzf"
    assert out1.read_bytes().startswith(b"TZF8")
    # Second call reuses unpacked file without error; raw file returns itself.
    assert ensure_unpacked(tzf8, unpacked_dir) == out1
    assert ensure_unpacked(zap, unpacked_dir) == zap


def test_word_formatting_and_segments():
    words = [
        {"text": "Hello,", "start": 0.1, "end": 0.35},
        {"text": "world.", "start": 0.4, "end": 0.8},
        {"text": "\n\n", "start": 0.8, "end": 0.8, "join": True},
        {"text": "你", "start": 1.0, "end": 1.2, "join": True},
        {"text": "好", "start": 1.2, "end": 1.4, "join": True},
        {"text": "！", "start": 1.4, "end": 1.5, "join": True},
    ]
    text = format_words_to_text(words)
    assert text == "Hello, world.\n\n你好！"

    segments = words_to_segments(words, text)
    assert len(segments) == 2
    assert segments[0]["text"] == "Hello, world."
    assert segments[0]["start"] == 0.1
    assert segments[0]["end"] == 0.8
    assert segments[1]["text"] == "你好！"
    assert segments[1]["start"] == 1.0
    assert segments[1]["end"] == 1.5


def test_find_tinyasr_library_precedence(monkeypatch, tmp_path):
    explicit = tmp_path / "explicit.so"
    explicit.write_bytes(b"lib")
    assert find_tinyasr_library(library_path=str(explicit)) == explicit

    with pytest.raises(FileNotFoundError, match="library_path"):
        find_tinyasr_library(library_path=str(tmp_path / "missing.so"))

    env_lib = tmp_path / "env.so"
    env_lib.write_bytes(b"lib")
    monkeypatch.setenv("XINFERENCE_TINYASR_LIB_PATH", str(env_lib))
    assert find_tinyasr_library() == env_lib

    monkeypatch.delenv("XINFERENCE_TINYASR_LIB_PATH")
    monkeypatch.delenv("TINYASR_LIB_PATH", raising=False)
    monkeypatch.setattr(tinyasr_runtime, "XINFERENCE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(tinyasr_runtime.ctypes.util, "find_library", lambda _: None)
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()
    in_model = model_dir / tinyasr_runtime.shared_library_filename()
    in_model.write_bytes(b"lib")
    assert find_tinyasr_library(model_path=str(model_dir)) == in_model


def test_decode_audio_wav_fallback_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(tinyasr.shutil, "which", lambda _: None)
    samples = decode_audio_to_16k_mono_float32(
        _make_wav_bytes(seconds=0.25, sample_rate=8000, channels=2)
    )
    assert samples.dtype == np.float32
    assert samples.shape == (4000,)
    assert np.isfinite(samples).all()
    assert float(np.max(np.abs(samples))) <= 1.0

    with pytest.raises(InvalidAudioInputError, match="empty"):
        decode_audio_to_16k_mono_float32(b"")


def test_tinyasr_model_transcriptions_lru_and_validation(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    _write_gz(models_dir / "silero_vad.onnx.gz", b"vad")
    _write_gz(models_dir / "tinylid.bin.gz", b"lid")
    _write_gz(models_dir / "tinypar.tpar.gz", b"par")
    _write_gz(
        models_dir / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(
        models_dir / "zh.tzf.gz", _make_tzf_bytes(b"TZF7", ["zh-Hans", "zh-Hant"])
    )
    _write_gz(models_dir / "ja.tzf.gz", _make_tzf_bytes(b"TZF7", ["ja"]))

    transcribe_calls: List[Tuple[str, str, int, Any]] = []

    def fake_transcribe(pack_path, samples, lang, beam, context):
        transcribe_calls.append((pack_path.name, lang, beam, context))
        if lang.startswith("zh"):
            return lang, [
                {"text": "你", "start": 0.1, "end": 0.25, "join": True},
                {"text": "好。", "start": 0.25, "end": 0.5, "join": True},
            ]
        return lang, [
            {"text": "Hello", "start": 0.1, "end": 0.3},
            {"text": "world.", "start": 0.35, "end": 0.7},
        ]

    detect_result = [("zh-Hans", 0.91)]
    fake_lib = _FakeLibrary(
        api_version=11,
        transcribe_fn=fake_transcribe,
        detect_fn=lambda samples, candidates: detect_result[0],
    )
    monkeypatch.setattr(tinyasr, "load_tinyasr_library", lambda **kwargs: fake_lib)
    monkeypatch.setattr(tinyasr.shutil, "which", lambda _: None)

    spec = match_audio("TinyASR", download_hub="modelscope")
    model = TinyASRModel(
        "tinyasr-uid",
        str(tmp_path),
        spec,
        max_loaded_packs=2,
        unpacked_cache_dir=str(tmp_path / "unpacked"),
    )
    model.load()

    # Preloaded default English pack (en-ru-uk.tzf) and realtime disabled by default
    assert model.get_realtime_capabilities() == {}
    assert len(fake_lib.loaded_packs) == 1
    assert fake_lib.loaded_packs[0][0].name == "en-ru-uk.tzf"
    assert fake_lib.loaded_packs[0][2] is not None
    assert fake_lib.loaded_packs[0][2].name == "tinypar.tpar"

    wav = _make_wav_bytes(seconds=0.5, sample_rate=16000)

    # 1. Auto language detection -> zh-Hans (loads zh.tzf)
    res_auto = model.transcriptions(wav, prompt="Xinference")
    assert res_auto == {"text": "你好。"}
    assert transcribe_calls[-1] == (
        "zh.tzf",
        "zh-Hans",
        0,
        (None, None, "Xinference", 0.0),
    )

    # 2. Explicit language + verbose_json with word & segment timestamps
    res_verbose = model.transcriptions(
        wav,
        language="en",
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
        beam=2,
    )
    assert res_verbose["task"] == "transcribe"
    assert res_verbose["language"] == "en"
    assert res_verbose["text"] == "Hello world."
    assert len(res_verbose["words"]) == 2
    assert res_verbose["words"][0]["word"] == "Hello"
    assert len(res_verbose["segments"]) == 1
    assert transcribe_calls[-1][2] == 2

    # 3. Loading a 3rd pack evicts LRU pack (zh.tzf evicted since en-ru-uk was just used)
    model.transcriptions(wav, language="ja")
    assert len(fake_lib.pack_handles) == 3
    assert fake_lib.pack_handles[1].closed is True
    assert fake_lib.pack_handles[0].closed is False
    assert fake_lib.pack_handles[2].closed is False

    # 4. No speech detected by tinylid -> clean empty transcript
    detect_result[0] = None
    empty_res = model.transcriptions(wav, response_format="verbose_json")
    assert empty_res["text"] == ""
    assert empty_res["segments"] == []

    # 5. Request validation errors
    with pytest.raises(InvalidModelRequestError, match="Unsupported TinyASR language"):
        model.transcriptions(wav, language="xx-invalid")
    with pytest.raises(InvalidModelRequestError, match="Unsupported response format"):
        model.transcriptions(wav, response_format="xml")
    with pytest.raises(InvalidModelRequestError, match="temperature"):
        model.transcriptions(wav, temperature=0.5)
    with pytest.raises(InvalidModelRequestError, match="timestamp_granularities"):
        model.transcriptions(
            wav, response_format="json", timestamp_granularities=["word"]
        )
    with pytest.raises(InvalidModelRequestError, match="translations"):
        model.translations(wav)

    model.stop()
    assert all(p.closed for p in fake_lib.pack_handles)
    assert all(h.closed for h in fake_lib.lid_handles)


def test_tinyasr_realtime_session_streaming_and_auto_switch(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    _write_gz(models_dir / "silero_vad.onnx.gz", b"vad")
    _write_gz(models_dir / "tinylid.bin.gz", b"lid")
    _write_gz(
        models_dir / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(
        models_dir / "zh.tzf.gz", _make_tzf_bytes(b"TZF7", ["zh-Hans", "zh-Hant"])
    )

    def fake_events(kind, lang, samples):
        if kind == "push":
            if lang == "zh-Hans":
                return [
                    {
                        "type": "partial",
                        "open": [
                            {"text": "你好", "start": 0.0, "end": 0.5, "join": True}
                        ],
                        "tail": [],
                    }
                ]
            return [
                {
                    "type": "partial",
                    "open": [{"text": "hello", "start": 0.0, "end": 0.5}],
                    "tail": [],
                }
            ]
        return [
            {
                "type": "replace",
                "words": [
                    {"text": "你", "start": 0.0, "end": 0.3, "join": True},
                    {"text": "好。", "start": 0.3, "end": 0.7, "join": True},
                ],
            }
        ]

    fake_lib = _FakeLibrary(
        api_version=11,
        detect_fn=lambda samples, candidates: ("zh-Hans", 0.92),
        events_fn=fake_events,
    )
    monkeypatch.setattr(tinyasr, "load_tinyasr_library", lambda **kwargs: fake_lib)

    spec = match_audio("TinyASR", download_hub="modelscope")
    model = TinyASRModel(
        "tinyasr-rt",
        str(tmp_path),
        spec,
        unpacked_cache_dir=str(tmp_path / "unpacked"),
        realtime=True,
    )
    model.load()

    caps = model.get_realtime_capabilities()
    assert caps["tasks"]["audio.transcription"]["execution_mode"] == "streaming"
    assert caps["tasks"]["audio.transcription"]["server_vad"] is True

    async def _run():
        runtime = _FakeRealtimeRuntime()
        config = {
            "task": "audio.transcription",
            "input": {
                "audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
            },
            "parameters": {"language": "auto", "hotwords": ["Xinference"]},
        }
        session = model.create_realtime_session(config, runtime)
        # 1.2s of PCM16 triggers the 1.0s tinylid checkpoint and switches en -> zh-Hans.
        pcm_chunk = np.zeros(19200, dtype="<i2").tobytes()
        await session.receive_input(pcm_chunk)
        await session.finish_input()

        emitted = [item async for item in session.iter_outputs()]
        await session.close("done")
        return emitted

    outputs = asyncio.run(_run())
    assert len(outputs) >= 2
    assert outputs[-1]["is_final"] is True
    assert outputs[-1]["language"] == "zh-Hans"
    assert outputs[-1]["text"] == "你好。"
    assert outputs[-1]["sentences"][0]["text"] == "你好。"

    # Invalid language in realtime config raises RealtimeError.
    with pytest.raises(RealtimeError):
        model.create_realtime_session(
            {
                "task": "audio.transcription",
                "input": {
                    "audio": {
                        "encoding": "pcm_s16le",
                        "sample_rate": 16000,
                        "channels": 1,
                    }
                },
                "parameters": {"language": "invalid-xx"},
            },
            _FakeRealtimeRuntime(),
        )
    model.stop()


def test_tinyasr_default_language_validated_against_allowed_languages(
    monkeypatch, tmp_path
):
    models_dir = tmp_path / "models"
    _write_gz(models_dir / "silero_vad.onnx.gz", b"vad")
    _write_gz(models_dir / "tinylid.bin.gz", b"lid")
    _write_gz(
        models_dir / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(
        models_dir / "zh.tzf.gz", _make_tzf_bytes(b"TZF7", ["zh-Hans", "zh-Hant"])
    )

    spec = match_audio("TinyASR", download_hub="modelscope")

    # Conflicting default_language disabled by `languages` must fail fast at load time
    # and clean up any native handles opened during load.
    conflict_lib = _FakeLibrary(api_version=11)
    monkeypatch.setattr(tinyasr, "load_tinyasr_library", lambda **kwargs: conflict_lib)
    conflicting = TinyASRModel(
        "tinyasr-conflict",
        str(tmp_path),
        spec,
        languages=["en"],
        default_language="zh",
        unpacked_cache_dir=str(tmp_path / "unpacked"),
    )
    with pytest.raises(ValueError, match="conflicts with configured languages"):
        conflicting.load()
    assert conflicting._lib is None
    assert all(h.closed for h in conflict_lib.lid_handles)

    # An alias (`zh-CN` / `Chinese`) resolving to an allowed canonical language succeeds.
    alias_lib = _FakeLibrary(api_version=11)
    monkeypatch.setattr(tinyasr, "load_tinyasr_library", lambda **kwargs: alias_lib)
    aliased = TinyASRModel(
        "tinyasr-alias",
        str(tmp_path),
        spec,
        languages=["zh"],
        default_language="zh-CN",
        unpacked_cache_dir=str(tmp_path / "unpacked"),
        realtime=True,
    )
    aliased.load()
    assert aliased._default_language == "zh-Hans"
    detected = aliased._detect_language(np.zeros(16000, dtype=np.float32))
    assert detected is not None and detected[0] == "zh-Hans"
    session = aliased.create_realtime_session(
        {
            "task": "audio.transcription",
            "input": {
                "audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
            },
            "parameters": {"language": "auto"},
        },
        _FakeRealtimeRuntime(),
    )
    assert session._language == "zh-Hans"
    aliased.stop()


def test_tinyasr_realtime_skips_late_switch_past_60s_and_preserves_tail_words(
    monkeypatch, tmp_path
):
    models_dir = tmp_path / "models"
    _write_gz(models_dir / "silero_vad.onnx.gz", b"vad")
    _write_gz(models_dir / "tinylid.bin.gz", b"lid")
    _write_gz(
        models_dir / "en-ru-uk.tzf.gz", _make_tzf_bytes(b"TZF7", ["en", "ru", "uk"])
    )
    _write_gz(
        models_dir / "zh.tzf.gz", _make_tzf_bytes(b"TZF7", ["zh-Hans", "zh-Hant"])
    )

    session_pushed: Dict[int, int] = {}

    class _TrackingSession(_FakeSession):
        def push(self, samples: np.ndarray) -> List[Dict[str, Any]]:
            before = self.pushed_samples
            self.pushed_samples += int(samples.size)
            session_pushed[id(self)] = self.pushed_samples
            if self.language == "zh-Hans":
                return [
                    {
                        "type": "commit",
                        "words": [
                            {"text": "中文切换", "start": 0.1, "end": 0.5, "join": True}
                        ],
                    }
                ]
            events: List[Dict[str, Any]] = []
            if before == 0:
                events.append(
                    {
                        "type": "commit",
                        "words": [{"text": "opening", "start": 0.2, "end": 0.6}],
                    }
                )
            if before <= 60 * 16000 < self.pushed_samples:
                events.append(
                    {
                        "type": "commit",
                        "words": [
                            {"text": "post-sixty-tail.", "start": 61.0, "end": 62.5}
                        ],
                    }
                )
            return events

        def finish(self) -> List[Dict[str, Any]]:
            return []

    class _TrackingPack(_FakePack):
        def open_session(self, language, beam=0, low_cpu=False, context=None):
            sess = _TrackingSession(language, self._events_fn)
            self.sessions.append(sess)
            return sess

    class _TrackingLibrary(_FakeLibrary):
        def load_pack(self, asr_path, vad_path, para_path=None, threads=1):
            self.loaded_packs.append((asr_path, vad_path, para_path, threads))
            pack = _TrackingPack(asr_path, self._transcribe_fn, self._events_fn)
            self.pack_handles.append(pack)
            return pack

    # Confidence 0.50 stays below interim thresholds (>=0.60) but above final (0.40).
    fake_lib = _TrackingLibrary(
        api_version=11,
        detect_fn=lambda samples, candidates: ("zh-Hans", 0.50),
    )
    monkeypatch.setattr(tinyasr, "load_tinyasr_library", lambda **kwargs: fake_lib)

    spec = match_audio("TinyASR", download_hub="modelscope")
    model = TinyASRModel(
        "tinyasr-long-rt",
        str(tmp_path),
        spec,
        unpacked_cache_dir=str(tmp_path / "unpacked"),
        realtime=True,
    )
    model.load()

    config = {
        "task": "audio.transcription",
        "input": {
            "audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
        },
        "parameters": {"language": "auto"},
    }

    async def _run_frames(frame_seconds: int, count: int):
        runtime = _FakeRealtimeRuntime(max_duration=120.0)
        session = model.create_realtime_session(config, runtime)
        chunk = np.zeros(frame_seconds * 16000, dtype="<i2").tobytes()
        for _ in range(count):
            await session.receive_input(chunk)
        await session.finish_input()
        emitted = [item async for item in session.iter_outputs()]
        obs = session.observations()
        await session.close("done")
        return emitted, obs

    # 13 frames x 5s = 65s (1,040,000 samples): must NOT reset and drop post-60s audio.
    outputs_65s, obs_65s = asyncio.run(_run_frames(frame_seconds=5, count=13))
    final_65s = outputs_65s[-1]
    assert final_65s["is_final"] is True
    assert final_65s["language"] == "en"
    assert obs_65s["processed_samples"] == 65 * 16000
    assert "opening" in final_65s["text"]
    assert "post-sixty-tail." in final_65s["text"]
    assert len(fake_lib.pack_handles) == 1
    assert len(fake_lib.pack_handles[0].sessions) == 1
    assert fake_lib.pack_handles[0].sessions[0].pushed_samples == 65 * 16000

    # Within <= 60s (6 frames x 5s = 30s), history covers all samples so final switch works.
    outputs_30s, obs_30s = asyncio.run(_run_frames(frame_seconds=5, count=6))
    final_30s = outputs_30s[-1]
    assert final_30s["is_final"] is True
    assert final_30s["language"] == "zh-Hans"
    assert obs_30s["processed_samples"] == 30 * 16000
    assert "中文切换" in final_30s["text"]
    zh_pack = next(p for p in fake_lib.pack_handles if p.pack_path.name == "zh.tzf")
    assert zh_pack.sessions[-1].pushed_samples == 30 * 16000

    model.stop()
