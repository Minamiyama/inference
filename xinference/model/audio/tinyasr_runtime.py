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

"""Runtime loader, catalog resolver, and ctypes C-API binding for TinyASR."""

from __future__ import annotations

import ctypes
import ctypes.util
import gzip
import hashlib
import json
import logging
import os
import platform
import shutil
import struct
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np

from ...constants import XINFERENCE_HOME
from ..utils import _hf_offline_mode_enabled

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_TINYASR_API_VERSION = 10
DEFAULT_ERR_BUF_SIZE = 512

TINYASR_CRATE_VERSION = "0.2.0"
TINYASR_CRATE_URL = (
    f"https://static.crates.io/crates/tinyasr/tinyasr-{TINYASR_CRATE_VERSION}.crate"
)
TINYASR_CRATE_SHA256 = (
    "7a0cfc01e26b2181615c656d724995c92ce12b193ab7099814110a23196ff119"
)

LIB_PATH_ENV_VARS = ("XINFERENCE_TINYASR_LIB_PATH", "TINYASR_LIB_PATH")
HELPERS = frozenset({"tinylid", "tinypar", "silero-vad"})
_HELPER_FILENAMES = {
    "silero-vad": ("silero_vad.onnx", "silero_vad.onnx.gz"),
    "tinylid": ("tinylid.bin", "tinylid.bin.gz"),
    "tinypar": ("tinypar.tpar", "tinypar.tpar.gz"),
}

_SENTENCE_END_CHARS = frozenset(".?!…។؟।။։。።፧")

# Official upstream manifest entries (mirrors TelegramMessenger/TinyASR/models.json)
# used as a structured fallback when a mirror (such as ModelScope) omits models.json.
BUILTIN_MANIFEST_ENTRIES: Tuple[Dict[str, Any], ...] = (
    {"languages": ["tinylid"], "model": "models/tinylid.bin.gz", "version": 10},
    {"languages": ["tinypar"], "model": "models/tinypar.tpar.gz", "version": 10},
    {"languages": ["silero-vad"], "model": "models/silero_vad.onnx.gz", "version": 10},
    {
        "languages": ["en-US", "en-CA", "en-GB", "en-AU"],
        "model": "models/en.tzf.gz",
        "version": 11,
    },
    {"languages": ["en", "ru", "uk"], "model": "models/en-ru-uk.tzf.gz", "version": 10},
    {
        "languages": ["es", "it", "pt"],
        "model": "models/en-es-it-pt.tzf.gz",
        "version": 10,
    },
    {"languages": ["fr", "de"], "model": "models/fr-de.tzf.gz", "version": 10},
    {"languages": ["pl", "cs", "sk"], "model": "models/pl-cs-sk.tzf.gz", "version": 10},
    {
        "languages": ["nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"],
        "model": "models/nl-sv-no-da-is-af.tzf.gz",
        "version": 10,
    },
    {"languages": ["ro", "sq"], "model": "models/ro-sq.tzf.gz", "version": 10},
    {"languages": ["hu", "fi", "et"], "model": "models/hu-fi-et.tzf.gz", "version": 10},
    {"languages": ["el"], "model": "models/el.tzf.gz", "version": 10},
    {
        "languages": ["bg", "sr", "sr-Latn", "hr", "bs", "sl", "mk"],
        "model": "models/bg-sr-hr-bs-sl-mk.tzf.gz",
        "version": 10,
    },
    {"languages": ["be"], "model": "models/be.tzf.gz", "version": 10},
    {"languages": ["lt", "lv"], "model": "models/lt-lv.tzf.gz", "version": 10},
    {
        "languages": ["hi", "hi-Deva", "mr", "mr-Deva", "ur"],
        "model": "models/hi-mr-ur.tzf.gz",
        "version": 10,
    },
    {"languages": ["bn"], "model": "models/bn.tzf.gz", "version": 10},
    {
        "languages": ["gu", "pa", "si", "or", "as"],
        "model": "models/gu-bn-pa-si-or-as.tzf.gz",
        "version": 10,
    },
    {
        "languages": ["ta", "te", "kn", "ml"],
        "model": "models/ta-te-kn-ml.tzf.gz",
        "version": 10,
    },
    {"languages": ["zh-Hans", "zh-Hant"], "model": "models/zh.tzf.gz", "version": 10},
    {
        "languages": ["ja", "ja-Hira", "ja-Kana"],
        "model": "models/ja.tzf.gz",
        "version": 10,
    },
    {"languages": ["yue"], "model": "models/yue.tzf.gz", "version": 10},
    {"languages": ["ko"], "model": "models/ko.tzf.gz", "version": 10},
    {
        "languages": [
            "ar",
            "ar-EG",
            "ar-Levantine",
            "ar-Gulf",
            "ar-IQ",
            "ar-MA",
            "ar-DZ",
            "ar-TN",
            "ar-LY",
            "ar-SD",
            "ar-YE",
            "ar-MR",
        ],
        "model": "models/ar.tzf.gz",
        "version": 10,
    },
    {"languages": ["fa"], "model": "models/fa.tzf.gz", "version": 10},
    {"languages": ["am"], "model": "models/am.tzf.gz", "version": 10},
    {
        "languages": ["ku-Kurmanji", "ku-Sorani"],
        "model": "models/ku.tzf.gz",
        "version": 10,
    },
    {"languages": ["he"], "model": "models/he.tzf.gz", "version": 10},
    {"languages": ["id", "ms"], "model": "models/id-ms.tzf.gz", "version": 10},
    {"languages": ["vi"], "model": "models/vi.tzf.gz", "version": 10},
    {"languages": ["th", "lo"], "model": "models/th-lo.tzf.gz", "version": 10},
    {"languages": ["my"], "model": "models/my.tzf.gz", "version": 10},
    {"languages": ["km"], "model": "models/en-km.tzf.gz", "version": 10},
    {"languages": ["tr", "az"], "model": "models/tr-az.tzf.gz", "version": 10},
    {
        "languages": ["uz-Latn", "uz-Latin-Russian", "uz-Cyrl"],
        "model": "models/uz.tzf.gz",
        "version": 10,
    },
    {"languages": ["kk", "ky"], "model": "models/kk-ky.tzf.gz", "version": 10},
    {"languages": ["tg"], "model": "models/tg.tzf.gz", "version": 10},
    {"languages": ["tk"], "model": "models/tk.tzf.gz", "version": 10},
    {"languages": ["mn"], "model": "models/mn.tzf.gz", "version": 10},
    {"languages": ["tt", "ba"], "model": "models/tt-ba.tzf.gz", "version": 10},
    {"languages": ["ka", "hy"], "model": "models/ka-hy.tzf.gz", "version": 10},
)

# Common BCP-47 / OpenAI / Whisper-style language aliases mapped to TinyASR codes.
LANGUAGE_ALIASES: Dict[str, str] = {
    "zh-cn": "zh-hans",
    "zh-sg": "zh-hans",
    "zh-tw": "zh-hant",
    "zh-hk": "zh-hant",
    "zh-mo": "zh-hant",
    "cmn": "zh-hans",
    "mandarin": "zh-hans",
    "chinese": "zh-hans",
    "cantonese": "yue",
    "english": "en",
    "russian": "ru",
    "ukrainian": "uk",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "french": "fr",
    "german": "de",
    "polish": "pl",
    "czech": "cs",
    "slovak": "sk",
    "dutch": "nl",
    "swedish": "sv",
    "norwegian": "no-bokmål",
    "nb": "no-bokmål",
    "nn": "no-nynorsk",
    "no-bokmal": "no-bokmål",
    "danish": "da",
    "icelandic": "is",
    "afrikaans": "af",
    "romanian": "ro",
    "albanian": "sq",
    "hungarian": "hu",
    "finnish": "fi",
    "estonian": "et",
    "greek": "el",
    "bulgarian": "bg",
    "serbian": "sr",
    "croatian": "hr",
    "bosnian": "bs",
    "slovenian": "sl",
    "macedonian": "mk",
    "belarusian": "be",
    "lithuanian": "lt",
    "latvian": "lv",
    "hindi": "hi",
    "marathi": "mr",
    "urdu": "ur",
    "bengali": "bn",
    "gujarati": "gu",
    "punjabi": "pa",
    "sinhala": "si",
    "odia": "or",
    "assamese": "as",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "malayalam": "ml",
    "japanese": "ja",
    "korean": "ko",
    "arabic": "ar",
    "persian": "fa",
    "farsi": "fa",
    "amharic": "am",
    "kurdish": "ku-kurmanji",
    "hebrew": "he",
    "iw": "he",
    "indonesian": "id",
    "malay": "ms",
    "vietnamese": "vi",
    "thai": "th",
    "lao": "lo",
    "burmese": "my",
    "khmer": "km",
    "turkish": "tr",
    "azerbaijani": "az",
    "uzbek": "uz-latn",
    "kazakh": "kk",
    "kyrgyz": "ky",
    "tajik": "tg",
    "turkmen": "tk",
    "mongolian": "mn",
    "tatar": "tt",
    "bashkir": "ba",
    "georgian": "ka",
    "armenian": "hy",
}

_TZF_MAGIC_MIN_VERSION = {
    b"TZF1": 2,
    b"TZF2": 2,
    b"TZF3": 3,
    b"TZF4": 4,
    b"TZF5": 5,
    b"TZF6": 6,
    b"TZF7": 7,
    b"TZF8": 11,
}


def normalize_lang_code(code: str) -> str:
    return code.strip().replace("_", "-").casefold()


def base_key(code: str) -> str:
    normalized = normalize_lang_code(code)
    return normalized if normalized in HELPERS else normalized.split("-", 1)[0]


def shared_library_filename(system_name: Optional[str] = None) -> str:
    system = (system_name or platform.system()).lower()
    if system == "darwin":
        return "libtinyasr.dylib"
    if system == "windows":
        return "tinyasr.dll"
    return "libtinyasr.so"


def _platform_tag() -> str:
    system = platform.system().lower() or "unknown"
    machine = platform.machine().lower() or "unknown"
    return f"{system}-{machine}"


def _native_runtime_dirs() -> List[Path]:
    root = Path(XINFERENCE_HOME) / "native" / "tinyasr"
    return [
        root / _platform_tag(),
        root,
        root / "target" / "release",
    ]


def find_tinyasr_library(
    library_path: Optional[str] = None,
    model_path: Optional[str] = None,
) -> Optional[Path]:
    """Locate a compiled libtinyasr shared library."""
    if library_path is not None:
        explicit = Path(library_path).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(
                f"Configured TinyASR library_path does not exist: {explicit}"
            )
        return explicit

    for env_var in LIB_PATH_ENV_VARS:
        env_val = os.environ.get(env_var)
        if env_val:
            candidate = Path(env_val).expanduser()
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Environment variable {env_var} points to a missing file: {candidate}"
                )
            return candidate

    lib_name = shared_library_filename()
    search_dirs: List[Path] = list(_native_runtime_dirs())
    if model_path:
        base = Path(model_path)
        search_dirs.extend([base, base / "lib", base / "native"])

    for directory in search_dirs:
        candidate = directory / lib_name
        if candidate.is_file():
            return candidate

    found = ctypes.util.find_library("tinyasr")
    if found:
        found_path = Path(found)
        if found_path.is_file():
            return found_path

    return None


def _find_cargo_executable() -> Optional[str]:
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    fallback = (
        Path.home()
        / ".cargo"
        / "bin"
        / ("cargo.exe" if platform.system().lower() == "windows" else "cargo")
    )
    return str(fallback) if fallback.is_file() else None


def _safe_extract_tar(archive: tarfile.TarFile, destination: Path) -> None:
    dest_resolved = destination.resolve()
    for member in archive.getmembers():
        if member.issym() or member.islnk() or member.isdev():
            raise RuntimeError(
                f"Refusing to extract special tar entry from TinyASR archive: {member.name}"
            )
        target = (dest_resolved / member.name).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing to extract path outside destination: {member.name}"
            ) from exc
    archive.extractall(dest_resolved)


def _missing_library_instructions() -> str:
    lib_name = shared_library_filename()
    target_path = (
        Path(XINFERENCE_HOME) / "native" / "tinyasr" / _platform_tag() / lib_name
    )
    return (
        f"TinyASR requires the native shared library '{lib_name}' built from "
        "https://github.com/dkaraush/tinyasr with the `c-api` feature (Rust >= 1.85). "
        "Build it with:\n"
        "  git clone https://github.com/dkaraush/tinyasr.git && cd tinyasr && "
        "cargo rustc --release --lib --crate-type cdylib --features c-api\n"
        f"Then copy target/release/{lib_name} to {target_path} or set "
        "XINFERENCE_TINYASR_LIB_PATH (or pass library_path=...) when launching TinyASR."
    )


def build_tinyasr_library(target_dir: Optional[Path] = None) -> Path:
    """Download the SHA-256-verified tinyasr crate and compile libtinyasr as a cdylib."""
    import requests
    from filelock import FileLock

    cargo = _find_cargo_executable()
    if cargo is None:
        raise RuntimeError(
            "Rust toolchain ('cargo') was not found to auto-build TinyASR. "
            + _missing_library_instructions()
        )

    lib_name = shared_library_filename()
    dest_dir = target_dir or (
        Path(XINFERENCE_HOME) / "native" / "tinyasr" / _platform_tag()
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_lib = dest_dir / lib_name
    archive_path = (
        Path(XINFERENCE_HOME)
        / "native"
        / "tinyasr"
        / f"tinyasr-{TINYASR_CRATE_VERSION}.crate"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(dest_lib) + ".lock"):
        if dest_lib.is_file():
            return dest_lib

        if not (
            archive_path.is_file()
            and hashlib.sha256(archive_path.read_bytes()).hexdigest()
            == TINYASR_CRATE_SHA256
        ):
            if _hf_offline_mode_enabled():
                raise RuntimeError(
                    f"Offline mode is enabled and verified TinyASR crate archive is "
                    f"missing at {archive_path}. " + _missing_library_instructions()
                )
            with tempfile.TemporaryDirectory(dir=archive_path.parent) as staging:
                staged = Path(staging) / archive_path.name
                logger.info(
                    "Downloading verified tinyasr %s source crate from %s",
                    TINYASR_CRATE_VERSION,
                    TINYASR_CRATE_URL,
                )
                with requests.get(
                    TINYASR_CRATE_URL, stream=True, timeout=(10, 60)
                ) as response:
                    response.raise_for_status()
                    with staged.open("wb") as f:
                        for chunk in response.iter_content(256 * 1024):
                            if chunk:
                                f.write(chunk)
                digest = hashlib.sha256(staged.read_bytes()).hexdigest()
                if digest != TINYASR_CRATE_SHA256:
                    raise RuntimeError(
                        f"TinyASR crate SHA-256 mismatch: expected "
                        f"{TINYASR_CRATE_SHA256}, got {digest}"
                    )
                staged.replace(archive_path)

        with tempfile.TemporaryDirectory(dir=dest_dir) as build_root:
            src_root = Path(build_root)
            with tarfile.open(archive_path, "r:gz") as tar:
                _safe_extract_tar(tar, src_root)
            crate_dir = src_root / f"tinyasr-{TINYASR_CRATE_VERSION}"
            if not (crate_dir / "Cargo.toml").is_file():
                raise RuntimeError(
                    f"Extracted TinyASR crate is missing Cargo.toml in {crate_dir}"
                )
            env = dict(os.environ)
            if platform.machine().lower().startswith("armv7"):
                existing_flags = env.get("RUSTFLAGS", "").strip()
                if "+neon" not in existing_flags:
                    env["RUSTFLAGS"] = (
                        f"{existing_flags} -C target-feature=+neon".strip()
                    )
            logger.info("Building TinyASR native library (%s) with %s", lib_name, cargo)
            result = subprocess.run(
                [
                    cargo,
                    "rustc",
                    "--release",
                    "--offline",
                    "--lib",
                    "--crate-type",
                    "cdylib",
                    "--features",
                    "c-api",
                ],
                cwd=crate_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                tail = (result.stderr or result.stdout or "").strip()[-2000:]
                raise RuntimeError(
                    f"Failed to compile TinyASR native library (exit {result.returncode}): "
                    f"{tail}"
                )
            built = crate_dir / "target" / "release" / lib_name
            if not built.is_file():
                raise RuntimeError(
                    f"TinyASR build succeeded but {built} was not produced."
                )
            tmp_out = dest_dir / f".{lib_name}.{os.getpid()}.tmp"
            shutil.copy2(built, tmp_out)
            os.replace(tmp_out, dest_lib)

    return dest_lib


class _BinaryReader(Protocol):
    def read(self, n: int = -1, /) -> bytes: ...


def _read_exact(stream: _BinaryReader, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("Unexpected EOF while reading TZF header")
    return data


def _read_tzf_str(stream: _BinaryReader) -> str:
    (length,) = struct.unpack("<H", _read_exact(stream, 2))
    return _read_exact(stream, length).decode("utf-8")


def _stem_languages_from_filename(path: Path) -> List[str]:
    name = path.name
    if name.endswith(".tzf.gz"):
        stem = name[: -len(".tzf.gz")]
    elif name.endswith(".tzf"):
        stem = name[: -len(".tzf")]
    else:
        return []
    return [part for part in stem.split("-") if part]


def inspect_tzf_header(path: Path) -> Optional[Tuple[int, List[str]]]:
    """Read minimal version and language codes from a .tzf or .tzf.gz header.

    Streams only the small metadata prefix (~1 KiB) without decompressing weights.
    """
    opener = gzip.open if path.name.endswith(".gz") else open
    try:
        with opener(path, "rb") as raw:
            magic = _read_exact(raw, 4)
            min_version = _TZF_MAGIC_MIN_VERSION.get(magic)
            if min_version is None:
                return None

            (cfg_count,) = struct.unpack("<I", _read_exact(raw, 4))
            if cfg_count > 4096:
                return None
            cfg: Dict[str, int] = {}
            for _ in range(cfg_count):
                key = _read_tzf_str(raw)
                (val,) = struct.unpack("<i", _read_exact(raw, 4))
                cfg[key] = val

            text: Dict[str, str] = {}
            if min_version >= 3:
                (text_count,) = struct.unpack("<I", _read_exact(raw, 4))
                if text_count > 4096:
                    return None
                for _ in range(text_count):
                    key = _read_tzf_str(raw)
                    text[key] = _read_tzf_str(raw)

            if min_version == 7 and (
                text.get("arch") == "zapformer" or cfg.get("arch") == 1
            ):
                min_version = 9

            n_langs = cfg.get("n_langs", 0)
            languages: List[str] = []
            if min_version >= 3 and 1 <= n_langs <= 256:
                for idx in range(n_langs):
                    code = text.get(f"lang.{idx}")
                    if code:
                        languages.append(code)
            if not languages:
                languages = _stem_languages_from_filename(path)
            return min_version, languages
    except Exception:
        logger.debug("Failed to inspect TZF header for %s", path, exc_info=True)
        fallback = _stem_languages_from_filename(path)
        return (10, fallback) if fallback else None


def resolve_manifest_entries(
    entries: Sequence[Dict[str, Any]], lib_version: int
) -> Dict[str, Dict[str, Any]]:
    """Implement the official INTEGRATION.md per-base-language version rule."""
    winners: Dict[str, Tuple[int, int, List[str], Dict[str, Any]]] = {}
    for entry in entries:
        version = int(entry.get("version", 0))
        if version > lib_version:
            continue
        by_base: Dict[str, List[str]] = {}
        for code in entry.get("languages", []):
            if not isinstance(code, str) or not code.strip():
                continue
            by_base.setdefault(base_key(code), []).append(code)
        for base, codes in by_base.items():
            rank = (version, len(codes))
            current = winners.get(base)
            if current is None or rank > (current[0], current[1]):
                winners[base] = (version, len(codes), codes, entry)
    return {code: entry for _, _, codes, entry in winners.values() for code in codes}


def _extract_model_filename(model_ref: str) -> str:
    parsed = urlparse(model_ref)
    target = parsed.path if parsed.scheme else model_ref
    return Path(target).name


def _find_local_asset(root: Path, filename: str) -> Optional[Path]:
    """Locate a runtime asset in `models/` or `root/`, preferring uncompressed."""
    candidates: List[str] = []
    if filename.endswith(".gz"):
        candidates.append(filename[:-3])
        candidates.append(filename)
    else:
        candidates.append(filename)
        candidates.append(filename + ".gz")

    for subdir in (root / "models", root):
        for name in candidates:
            path = subdir / name
            if path.is_file() and path.stat().st_size > 0:
                return path
    return None


@dataclass(frozen=True)
class TinyASRCatalog:
    model_path: Path
    lib_version: int
    vad_path: Path
    lid_path: Optional[Path]
    para_path: Optional[Path]
    # Ordered list of canonical language codes exposed by resolved packs
    canonical_languages: Tuple[str, ...]
    # normalized code -> (canonical code, local pack path)
    lang_to_pack: Dict[str, Tuple[str, Path]]
    # base key -> default canonical code (first variant listed)
    base_to_default: Dict[str, str]
    # base key -> tuple of all canonical codes for that base
    base_to_variants: Dict[str, Tuple[str, ...]]

    def resolve_language(self, language: str) -> Optional[Tuple[str, Path]]:
        """Map a user-supplied code/alias to `(canonical_code, pack_path)`."""
        norm = normalize_lang_code(language)
        if not norm:
            return None
        if norm in self.lang_to_pack:
            return self.lang_to_pack[norm]
        aliased = LANGUAGE_ALIASES.get(norm)
        if aliased:
            if aliased in self.lang_to_pack:
                return self.lang_to_pack[aliased]
            aliased_base = base_key(aliased)
            default_code = self.base_to_default.get(aliased_base)
            if default_code is not None:
                return self.lang_to_pack[normalize_lang_code(default_code)]
        base = base_key(norm)
        default_code = self.base_to_default.get(base)
        if default_code is not None:
            return self.lang_to_pack[normalize_lang_code(default_code)]
        return None

    def build_lid_candidates(
        self, allowed_codes: Optional[Sequence[str]] = None
    ) -> str:
        """Build comma-separated tinylid candidates (one per base language).

        Per INTEGRATION.md, pass plain `ku` when Kurdish variants exist so
        tinylid distinguishes `ku-Sorani` and `ku-Kurmanji` acoustically.
        """
        if allowed_codes is None:
            bases = list(self.base_to_default.keys())
            preferred = dict(self.base_to_default)
        else:
            bases = []
            preferred = {}
            for code in allowed_codes:
                resolved = self.resolve_language(code)
                if resolved is None:
                    continue
                canonical, _ = resolved
                base = base_key(canonical)
                if base not in preferred:
                    bases.append(base)
                    preferred[base] = canonical

        candidates: List[str] = []
        for base in bases:
            if base == "ku":
                variants = self.base_to_variants.get("ku", ())
                if len(variants) > 1 and (
                    allowed_codes is None
                    or sum(
                        1
                        for c in allowed_codes
                        if (r := self.resolve_language(c)) is not None
                        and base_key(r[0]) == "ku"
                    )
                    != 1
                ):
                    candidates.append("ku")
                    continue
            candidates.append(preferred[base])
        return ",".join(candidates)


def _load_manifest_json(root: Path) -> Optional[List[Dict[str, Any]]]:
    for candidate in (root / "models.json", root / "models" / "models.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [e for e in data if isinstance(e, dict)]
            except Exception:
                logger.warning(
                    "Failed to parse TinyASR manifest %s; falling back to local scan",
                    candidate,
                    exc_info=True,
                )
    return None


def _discover_local_tzf_files(root: Path) -> List[Path]:
    by_stem: Dict[str, Path] = {}
    for directory in (root / "models", root):
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.stat().st_size == 0:
                continue
            name = entry.name
            if name.endswith(".tzf"):
                stem = name[: -len(".tzf")]
                by_stem[stem] = entry  # Uncompressed preferred
            elif name.endswith(".tzf.gz"):
                stem = name[: -len(".tzf.gz")]
                by_stem.setdefault(stem, entry)
    return list(by_stem.values())


def resolve_local_catalog(model_path: str, lib_version: int) -> TinyASRCatalog:
    """Resolve available speech packs and helpers from a local TinyASR snapshot.

    Supports both HuggingFace snapshots (with `models.json`) and mirrors such as
    ModelScope where `models.json` or newer language packs may be absent, as well
    as custom directories containing `.tzf` / `.tzf.gz` files.
    """
    root = Path(model_path)
    if not root.is_dir():
        raise FileNotFoundError(f"TinyASR model directory does not exist: {root}")

    manifest_entries = _load_manifest_json(root)
    source_entries: List[Dict[str, Any]] = []
    if manifest_entries is not None:
        source_entries.extend(manifest_entries)
    # Append built-in entries as fallback for mirrors missing models.json or entries.
    source_entries.extend(BUILTIN_MANIFEST_ENTRIES)

    local_entries: List[Dict[str, Any]] = []
    covered_paths: set[Path] = set()
    seen_entry_keys: set[Tuple[Path, Tuple[str, ...], int]] = set()

    for entry in source_entries:
        model_ref = entry.get("model")
        languages = entry.get("languages")
        if not isinstance(model_ref, str) or not isinstance(languages, list):
            continue
        filename = _extract_model_filename(model_ref)
        local_file = _find_local_asset(root, filename)
        if local_file is None:
            continue
        version = int(entry.get("version", 10))
        resolved_file = local_file.resolve()
        dedup_key = (resolved_file, tuple(str(x) for x in languages), version)
        if dedup_key in seen_entry_keys:
            continue
        seen_entry_keys.add(dedup_key)
        local_entries.append(
            {
                "languages": [str(x) for x in languages],
                "model": str(local_file),
                "version": version,
                "_path": local_file,
            }
        )
        covered_paths.add(resolved_file)

    # Scan any additional local .tzf / .tzf.gz files not in the manifest/builtin list.
    for tzf_file in _discover_local_tzf_files(root):
        if tzf_file.resolve() in covered_paths:
            continue
        inspected = inspect_tzf_header(tzf_file)
        if inspected is None:
            continue
        min_ver, langs = inspected
        if not langs:
            continue
        local_entries.append(
            {
                "languages": langs,
                "model": str(tzf_file),
                "version": min_ver,
                "_path": tzf_file,
            }
        )
        covered_paths.add(tzf_file.resolve())

    resolved = resolve_manifest_entries(local_entries, lib_version)

    # Resolve helper models (from manifest resolution first, then direct local scan).
    helpers: Dict[str, Optional[Path]] = {}
    for helper_key, filenames in _HELPER_FILENAMES.items():
        helper_entry = resolved.get(helper_key)
        if helper_entry is not None:
            helpers[helper_key] = helper_entry["_path"]
        else:
            found = None
            for fname in filenames:
                found = _find_local_asset(root, fname)
                if found is not None:
                    break
            helpers[helper_key] = found

    vad_path = helpers["silero-vad"]
    if vad_path is None:
        raise FileNotFoundError(
            f"Missing required Silero VAD file (silero_vad.onnx or silero_vad.onnx.gz) "
            f"in TinyASR snapshot: {root}"
        )

    lang_to_pack: Dict[str, Tuple[str, Path]] = {}
    base_to_default: Dict[str, str] = {}
    base_to_variants_list: Dict[str, List[str]] = {}
    canonical_languages: List[str] = []

    for code, entry in resolved.items():
        base = base_key(code)
        if base in HELPERS:
            continue
        norm = normalize_lang_code(code)
        pack_path: Path = entry["_path"]
        if norm not in lang_to_pack:
            lang_to_pack[norm] = (code, pack_path)
            canonical_languages.append(code)
        base_to_default.setdefault(base, code)
        variants = base_to_variants_list.setdefault(base, [])
        if code not in variants:
            variants.append(code)

    if not lang_to_pack:
        raise FileNotFoundError(
            f"No compatible TinyASR language model (*.tzf or *.tzf.gz) found in {root} "
            f"for libtinyasr API version {lib_version}."
        )

    return TinyASRCatalog(
        model_path=root,
        lib_version=lib_version,
        vad_path=vad_path,
        lid_path=helpers["tinylid"],
        para_path=helpers["tinypar"],
        canonical_languages=tuple(canonical_languages),
        lang_to_pack=lang_to_pack,
        base_to_default=base_to_default,
        base_to_variants={k: tuple(v) for k, v in base_to_variants_list.items()},
    )


def ensure_unpacked(src: Path, unpacked_dir: Path) -> Path:
    """Atomically decompress a .gz model file into `unpacked_dir` if needed."""
    if not src.name.endswith(".gz"):
        return src

    from filelock import FileLock

    unpacked_dir.mkdir(parents=True, exist_ok=True)
    target = unpacked_dir / src.name[:-3]
    meta_path = unpacked_dir / f".{target.name}.meta"
    stat = src.stat()
    stamp = f"{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"

    if target.is_file() and meta_path.is_file():
        try:
            if meta_path.read_text(encoding="utf-8").strip() == stamp:
                return target
        except OSError:
            pass

    with FileLock(str(target) + ".lock"):
        if target.is_file() and meta_path.is_file():
            try:
                if meta_path.read_text(encoding="utf-8").strip() == stamp:
                    return target
            except OSError:
                pass
        tmp_path = unpacked_dir / f".{target.name}.{os.getpid()}.tmp"
        try:
            with gzip.open(src, "rb") as gz_in, tmp_path.open("wb") as raw_out:
                shutil.copyfileobj(gz_in, raw_out, length=1024 * 1024)
            os.replace(tmp_path, target)
            meta_path.write_text(stamp, encoding="utf-8")
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
    return target


def read_model_bytes(src: Path) -> bytes:
    if src.name.endswith(".gz"):
        with gzip.open(src, "rb") as f:
            return f.read()
    return src.read_bytes()


def format_words_to_text(words: Sequence[Dict[str, Any]]) -> str:
    """Join TinyASR word tokens into text per upstream join and newline rules."""
    parts: List[str] = []
    for word in words:
        text = word.get("text", "")
        if not text:
            continue
        if text in ("\n", "\n\n"):
            parts.append(text)
            continue
        if parts and not parts[-1].endswith("\n") and not word.get("join"):
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def words_to_segments(
    words: Sequence[Dict[str, Any]],
    full_text: str,
    pause_threshold_s: float = 1.2,
) -> List[Dict[str, Any]]:
    """Group TinyASR word tokens into OpenAI-style verbose_json segments."""
    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []

    def _flush() -> None:
        nonlocal current
        if current:
            groups.append(current)
            current = []

    for word in words:
        text = word.get("text", "")
        if not text:
            continue
        if text in ("\n", "\n\n"):
            _flush()
            continue
        if (
            current
            and float(word.get("start", 0.0)) - float(current[-1].get("end", 0.0))
            >= pause_threshold_s
        ):
            _flush()
        current.append(word)
        stripped = text.rstrip()
        if stripped and stripped[-1] in _SENTENCE_END_CHARS:
            _flush()
    _flush()

    segments: List[Dict[str, Any]] = []
    cursor = 0
    for idx, group in enumerate(groups):
        seg_text = format_words_to_text(group).strip()
        if not seg_text:
            continue
        seek = full_text.find(seg_text, cursor)
        if seek < 0:
            seek = cursor
        else:
            cursor = seek + len(seg_text)
        start = float(group[0].get("start", 0.0))
        end = max(start, float(group[-1].get("end", start)))
        segments.append(
            {
                "id": idx,
                "seek": seek,
                "start": round(start, 3),
                "end": round(end, 3),
                "text": seg_text,
            }
        )
    return segments


def _as_contiguous_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr


def _decode_err(buf: ctypes.Array) -> str:
    return buf.value.decode("utf-8", errors="replace").strip()


class TinyASRLiveSessionHandle:
    """Wrapper around `tinyasr_session *` for incremental streaming ASR."""

    def __init__(self, lib: TinyASRLibrary, ptr: int) -> None:
        self._lib = lib
        self._ptr: Optional[int] = ptr

    @property
    def language(self) -> str:
        if not self._ptr:
            return ""
        raw = self._lib._cdll.tinyasr_session_lang(self._ptr)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def set_context(
        self,
        title: Optional[str] = None,
        description: Optional[str] = None,
        caption: Optional[str] = None,
        score: float = 0.0,
    ) -> None:
        if not self._ptr:
            return
        self._lib._cdll.tinyasr_session_set_context(
            self._ptr,
            title.encode("utf-8") if title else None,
            description.encode("utf-8") if description else None,
            caption.encode("utf-8") if caption else None,
            ctypes.c_float(float(score)),
        )

    def push(self, samples: np.ndarray) -> List[Dict[str, Any]]:
        if not self._ptr:
            return []
        arr = _as_contiguous_float32(samples)
        ptr = (
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if arr.size > 0
            else ctypes.POINTER(ctypes.c_float)()
        )
        raw = self._lib._cdll.tinyasr_session_push(self._ptr, ptr, int(arr.size))
        if not raw:
            return []
        return json.loads(raw.decode("utf-8"))

    def finish(self) -> List[Dict[str, Any]]:
        if not self._ptr:
            return []
        raw = self._lib._cdll.tinyasr_session_finish(self._ptr)
        if not raw:
            return []
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        ptr, self._ptr = self._ptr, None
        if ptr:
            self._lib._cdll.tinyasr_session_free(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class TinyASRPackHandle:
    """Wrapper around `tinyasr_models *` for one loaded `.tzf` language pack."""

    def __init__(self, lib: TinyASRLibrary, ptr: int, pack_path: Path) -> None:
        self._lib = lib
        self._ptr: Optional[int] = ptr
        self.pack_path = pack_path

    @property
    def chunk_ms(self) -> int:
        if not self._ptr:
            return 0
        return int(self._lib._cdll.tinyasr_chunk_ms(self._ptr))

    @property
    def languages(self) -> List[str]:
        if not self._ptr:
            return []
        count = int(self._lib._cdll.tinyasr_lang_count(self._ptr))
        result: List[str] = []
        for idx in range(count):
            raw = self._lib._cdll.tinyasr_lang(self._ptr, idx)
            if raw:
                result.append(raw.decode("utf-8", errors="replace"))
        return result

    def set_threads(self, threads: int) -> None:
        if self._ptr:
            self._lib._cdll.tinyasr_set_threads(self._ptr, max(1, int(threads)))

    def open_session(
        self,
        language: str,
        beam: int = 0,
        low_cpu: bool = False,
        context: Optional[
            Tuple[Optional[str], Optional[str], Optional[str], float]
        ] = None,
    ) -> TinyASRLiveSessionHandle:
        if not self._ptr:
            raise RuntimeError("TinyASR model pack has been freed.")
        err = ctypes.create_string_buffer(DEFAULT_ERR_BUF_SIZE)
        sess_ptr = self._lib._cdll.tinyasr_session_new(
            self._ptr,
            language.encode("utf-8"),
            None,
            int(beam),
            1 if low_cpu else 0,
            err,
            DEFAULT_ERR_BUF_SIZE,
        )
        if not sess_ptr:
            reason = (
                _decode_err(err) or f"Failed to start session for language {language!r}"
            )
            raise RuntimeError(reason)
        session = TinyASRLiveSessionHandle(self._lib, sess_ptr)
        if context is not None:
            session.set_context(*context)
        return session

    def transcribe_file(
        self,
        samples: np.ndarray,
        language: str,
        beam: int = 0,
        context: Optional[
            Tuple[Optional[str], Optional[str], Optional[str], float]
        ] = None,
        chunk_samples: int = SAMPLE_RATE * 10,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if not self._ptr:
            raise RuntimeError("TinyASR model pack has been freed.")
        err = ctypes.create_string_buffer(DEFAULT_ERR_BUF_SIZE)
        file_ptr = self._lib._cdll.tinyasr_file_new(
            self._ptr,
            language.encode("utf-8"),
            int(beam),
            err,
            DEFAULT_ERR_BUF_SIZE,
        )
        if not file_ptr:
            reason = _decode_err(err) or (
                f"Failed to create TinyASR file transcription for language {language!r}"
            )
            raise RuntimeError(reason)

        try:
            if context is not None:
                title, description, caption, score = context
                self._lib._cdll.tinyasr_file_set_context(
                    file_ptr,
                    title.encode("utf-8") if title else None,
                    description.encode("utf-8") if description else None,
                    caption.encode("utf-8") if caption else None,
                    ctypes.c_float(float(score)),
                )

            raw_lang = self._lib._cdll.tinyasr_file_lang(file_ptr)
            resolved_lang = (
                raw_lang.decode("utf-8", errors="replace") if raw_lang else language
            )

            arr = _as_contiguous_float32(samples)
            words: List[Dict[str, Any]] = []
            step = max(1600, int(chunk_samples))
            for offset in range(0, arr.size, step):
                chunk = np.ascontiguousarray(
                    arr[offset : offset + step], dtype=np.float32
                )
                ptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib._cdll.tinyasr_file_push(file_ptr, ptr, int(chunk.size))
                while True:
                    piece = self._lib._cdll.tinyasr_file_next(file_ptr)
                    if not piece:
                        break
                    words.extend(json.loads(piece.decode("utf-8")))

            self._lib._cdll.tinyasr_file_finish(file_ptr)
            while True:
                piece = self._lib._cdll.tinyasr_file_next(file_ptr)
                if not piece:
                    break
                words.extend(json.loads(piece.decode("utf-8")))
            return resolved_lang, words
        finally:
            self._lib._cdll.tinyasr_file_free(file_ptr)

    def close(self) -> None:
        ptr, self._ptr = self._ptr, None
        if ptr:
            self._lib._cdll.tinyasr_free(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class TinyLIDHandle:
    """Wrapper around `TinylidModel *` for spoken language identification."""

    def __init__(self, lib: TinyASRLibrary, ptr: int) -> None:
        self._lib = lib
        self._ptr: Optional[int] = ptr

    @property
    def languages(self) -> List[str]:
        if not self._ptr:
            return []
        count = int(self._lib._cdll.tinylid_num_languages(self._ptr))
        result: List[str] = []
        for idx in range(count):
            raw = self._lib._cdll.tinylid_language(self._ptr, idx)
            if raw:
                result.append(raw.decode("utf-8", errors="replace"))
        return result

    def set_threads(self, threads: int) -> None:
        if self._ptr:
            self._lib._cdll.tinylid_set_threads(self._ptr, max(1, int(threads)))

    def set_vad(self, vad_bytes: bytes) -> None:
        if not self._ptr:
            return
        rc = int(self._lib._cdll.tinylid_set_vad(self._ptr, vad_bytes, len(vad_bytes)))
        if rc != 0:
            raise RuntimeError("Failed to attach Silero VAD to tinylid model.")

    def detect(
        self,
        samples: np.ndarray,
        candidates: Optional[str] = None,
    ) -> Optional[Tuple[str, float]]:
        if not self._ptr:
            raise RuntimeError("TinyLID model has been freed.")
        arr = _as_contiguous_float32(samples)
        if arr.size == 0:
            return None
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lang_buf = ctypes.create_string_buffer(64)
        prob = ctypes.c_float(0.0)
        cand_bytes = candidates.encode("utf-8") if candidates else None
        rc = int(
            self._lib._cdll.tinylid_detect(
                self._ptr,
                ptr,
                int(arr.size),
                cand_bytes,
                lang_buf,
                64,
                ctypes.byref(prob),
            )
        )
        if rc == 1:
            return lang_buf.value.decode("utf-8", errors="replace"), float(prob.value)
        if rc == 0:
            return None
        raise RuntimeError(f"tinylid_detect failed with error code {rc}.")

    def close(self) -> None:
        ptr, self._ptr = self._ptr, None
        if ptr:
            self._lib._cdll.tinylid_free(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class TinyASRLibrary:
    """Typed ctypes interface to `libtinyasr` (`tinyasr.h` + `tinylid.h`)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cdll = ctypes.CDLL(str(path))
        self._bind_symbols()
        self.api_version = int(self._cdll.tinyasr_version())
        if self.api_version < MIN_TINYASR_API_VERSION:
            raise RuntimeError(
                f"TinyASR library at {path} reports API version {self.api_version}, "
                f"but Xinference requires version >= {MIN_TINYASR_API_VERSION}."
            )

    def _bind_symbols(self) -> None:
        c = self._cdll
        c_float_p = ctypes.POINTER(ctypes.c_float)

        c.tinyasr_version.argtypes = []
        c.tinyasr_version.restype = ctypes.c_uint32

        c.tinyasr_load.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        c.tinyasr_load.restype = ctypes.c_void_p

        self._has_load_file = hasattr(c, "tinyasr_load_file")
        if self._has_load_file:
            c.tinyasr_load_file.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            c.tinyasr_load_file.restype = ctypes.c_void_p

        c.tinyasr_set_para.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        c.tinyasr_set_para.restype = ctypes.c_int

        self._has_set_para_file = hasattr(c, "tinyasr_set_para_file")
        if self._has_set_para_file:
            c.tinyasr_set_para_file.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            c.tinyasr_set_para_file.restype = ctypes.c_int

        c.tinyasr_free.argtypes = [ctypes.c_void_p]
        c.tinyasr_free.restype = None

        c.tinyasr_chunk_ms.argtypes = [ctypes.c_void_p]
        c.tinyasr_chunk_ms.restype = ctypes.c_uint32

        c.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        c.tinyasr_lang_count.restype = ctypes.c_uint32

        c.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        c.tinyasr_lang.restype = ctypes.c_char_p

        c.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        c.tinyasr_set_threads.restype = None

        c.tinyasr_session_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        c.tinyasr_session_new.restype = ctypes.c_void_p

        c.tinyasr_session_push.argtypes = [ctypes.c_void_p, c_float_p, ctypes.c_size_t]
        c.tinyasr_session_push.restype = ctypes.c_char_p

        c.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        c.tinyasr_session_finish.restype = ctypes.c_char_p

        c.tinyasr_session_lang.argtypes = [ctypes.c_void_p]
        c.tinyasr_session_lang.restype = ctypes.c_char_p

        c.tinyasr_session_set_context.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        c.tinyasr_session_set_context.restype = None

        c.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        c.tinyasr_session_free.restype = None

        c.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        c.tinyasr_file_new.restype = ctypes.c_void_p

        c.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        c.tinyasr_file_set_context.restype = None

        c.tinyasr_file_push.argtypes = [ctypes.c_void_p, c_float_p, ctypes.c_size_t]
        c.tinyasr_file_push.restype = None

        c.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        c.tinyasr_file_finish.restype = None

        c.tinyasr_file_lang.argtypes = [ctypes.c_void_p]
        c.tinyasr_file_lang.restype = ctypes.c_char_p

        c.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        c.tinyasr_file_next.restype = ctypes.c_char_p

        c.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        c.tinyasr_file_free.restype = None

        # tinylid symbols (in the same library when built with c-api)
        self._has_lid = hasattr(c, "tinylid_load")
        if self._has_lid:
            c.tinylid_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            c.tinylid_load.restype = ctypes.c_void_p

            c.tinylid_free.argtypes = [ctypes.c_void_p]
            c.tinylid_free.restype = None

            c.tinylid_num_languages.argtypes = [ctypes.c_void_p]
            c.tinylid_num_languages.restype = ctypes.c_uint32

            c.tinylid_language.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            c.tinylid_language.restype = ctypes.c_char_p

            c.tinylid_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            c.tinylid_set_threads.restype = None

            c.tinylid_set_vad.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            c.tinylid_set_vad.restype = ctypes.c_int32

            c.tinylid_detect.argtypes = [
                ctypes.c_void_p,
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                c_float_p,
            ]
            c.tinylid_detect.restype = ctypes.c_int32

    def load_pack(
        self,
        asr_path: Path,
        vad_path: Path,
        para_path: Optional[Path] = None,
        threads: int = 1,
    ) -> TinyASRPackHandle:
        err = ctypes.create_string_buffer(DEFAULT_ERR_BUF_SIZE)
        if self._has_load_file:
            ptr = self._cdll.tinyasr_load_file(
                str(asr_path).encode("utf-8"),
                str(vad_path).encode("utf-8"),
                err,
                DEFAULT_ERR_BUF_SIZE,
            )
        else:
            asr_bytes = asr_path.read_bytes()
            vad_bytes = vad_path.read_bytes()
            ptr = self._cdll.tinyasr_load(
                asr_bytes,
                len(asr_bytes),
                vad_bytes,
                len(vad_bytes),
                err,
                DEFAULT_ERR_BUF_SIZE,
            )
        if not ptr:
            reason = _decode_err(err) or f"Failed to load TinyASR pack {asr_path}"
            raise RuntimeError(reason)

        pack = TinyASRPackHandle(self, ptr, asr_path)
        try:
            if para_path is not None:
                para_err = ctypes.create_string_buffer(DEFAULT_ERR_BUF_SIZE)
                if self._has_set_para_file:
                    ok = int(
                        self._cdll.tinyasr_set_para_file(
                            ptr,
                            str(para_path).encode("utf-8"),
                            para_err,
                            DEFAULT_ERR_BUF_SIZE,
                        )
                    )
                else:
                    para_bytes = para_path.read_bytes()
                    ok = int(
                        self._cdll.tinyasr_set_para(
                            ptr,
                            para_bytes,
                            len(para_bytes),
                            para_err,
                            DEFAULT_ERR_BUF_SIZE,
                        )
                    )
                if ok != 1:
                    logger.warning(
                        "Failed to enable tinypar (%s): %s",
                        para_path,
                        _decode_err(para_err),
                    )
            if threads > 1:
                pack.set_threads(threads)
        except BaseException:
            pack.close()
            raise
        return pack

    def load_lid(
        self,
        lid_bytes: bytes,
        vad_bytes: Optional[bytes] = None,
        threads: int = 1,
    ) -> Optional[TinyLIDHandle]:
        if not self._has_lid:
            return None
        ptr = self._cdll.tinylid_load(lid_bytes, len(lid_bytes))
        if not ptr:
            raise RuntimeError("Failed to load tinylid language identification model.")
        handle = TinyLIDHandle(self, ptr)
        try:
            if vad_bytes is not None:
                handle.set_vad(vad_bytes)
            if threads > 1:
                handle.set_threads(threads)
        except BaseException:
            handle.close()
            raise
        return handle


def load_tinyasr_library(
    library_path: Optional[str] = None,
    model_path: Optional[str] = None,
    auto_build: bool = True,
) -> TinyASRLibrary:
    """Locate (or build when enabled) and load `libtinyasr`."""
    resolved = find_tinyasr_library(library_path=library_path, model_path=model_path)
    if resolved is None:
        if auto_build and _find_cargo_executable() is not None:
            resolved = build_tinyasr_library()
        else:
            raise RuntimeError(_missing_library_instructions())
    return TinyASRLibrary(resolved)
