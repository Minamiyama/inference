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

import pickle
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from PIL import Image

from xinference.thirdparty.navidc_ocr import MODEL_ARCHITECTURE

from .....core.exceptions import InvalidModelRequestError
from ... import load_model_family_from_json
from ...core import create_image_model_instance
from .. import register_builtin_ocr_engines
from ..ocr_family import generate_engine_config_by_model_name
from ..sglang import SGLangUzhiOCRLumaModel
from ..uzhi_ocr import (
    LUMA_TASK_PROMPTS,
    PRISM_TASK_PROMPTS,
    UZHI_OCR_LUMA_MODEL_NAMES,
    UZHI_OCR_PRISM_MODEL_NAMES,
    UzhiOCRLumaModel,
    UzhiOCRPrismModel,
)
from ..vllm import VLLMUzhiOCRLumaModel, VLLMUzhiOCRPrismModel

LUMA_ENGINES = {
    "transformers": UzhiOCRLumaModel,
    "vllm": VLLMUzhiOCRLumaModel,
    "sglang": SGLangUzhiOCRLumaModel,
}

PRISM_ENGINES = {
    "transformers": UzhiOCRPrismModel,
    "vllm": VLLMUzhiOCRPrismModel,
}

EXPECTED_MODEL_SOURCES = {
    "Uzhi-OCR-Luma-3.1": {
        "huggingface": ("Uzhi-AI/Uzhi-OCR-Luma-3.1", "main"),
        "modelscope": ("Uzhi-AI/Uzhi-OCR-Luma-3.1", "master"),
    },
    "Uzhi-OCR-Luma-3.2": {
        "huggingface": ("Uzhi-AI/Uzhi-OCR-Luma-3.2", "main"),
    },
    "Uzhi-OCR-Luma-3.2.3": {
        "huggingface": ("Uzhi-AI/Uzhi-OCR-Luma-3.2.3", "main"),
    },
    "Uzhi-OCR-Luma-3.3": {
        "huggingface": ("Uzhi-AI/Uzhi-OCR-Luma-3.3", "main"),
    },
    "Uzhi-OCR-Prism-3.2": {
        "huggingface": ("Uzhi-AI/Uzhi-OCR-Prism-3.2", "main"),
        "modelscope": ("Uzhi-AI/Uzhi-OCR-Prism-3.2", "master"),
    },
}


@pytest.mark.parametrize("model_name", sorted(EXPECTED_MODEL_SOURCES))
def test_metadata_and_factory(model_name):
    families = {}
    path = Path(__file__).parents[2] / "models" / f"{model_name}.json"
    load_model_family_from_json(str(path), families)
    variants = families[model_name]

    expected_sources = EXPECTED_MODEL_SOURCES[model_name]
    assert {
        f.model_hub: (f.model_id, f.model_revision) for f in variants
    } == expected_sources

    register_builtin_ocr_engines()
    engines = {}
    for family in variants:
        assert family.model_family == "ocr"
        assert family.model_ability == ["ocr"]
        assert family.model_format == "pytorch"
        assert family.virtualenv is not None
        assert (
            'transformers>=5.13.1,<6 ; #engine# == "transformers"'
            in family.virtualenv.packages
        )
        assert 'vllm>=0.23,<0.24 ; #engine# == "vllm"' in family.virtualenv.packages
        if model_name in UZHI_OCR_PRISM_MODEL_NAMES:
            assert (
                'transformers==4.57.1 ; #engine# == "vllm"'
                in family.virtualenv.packages
            )
        generate_engine_config_by_model_name(family, engines)

    expected_engines = (
        LUMA_ENGINES if model_name in UZHI_OCR_LUMA_MODEL_NAMES else PRISM_ENGINES
    )
    assert set(engines[model_name]) == set(expected_engines)

    for hub in expected_sources:
        for engine, cls in expected_engines.items():
            assert engines[model_name][engine][0]["ocr_class"] is cls
            model = create_image_model_instance(
                f"{model_name.lower()}-test",
                model_name,
                download_hub=hub,
                model_engine=engine,
                model_path="/models/uzhi",
                enable_virtual_env=False,
            )
            try:
                assert isinstance(model, cls)
                assert model.model_family.model_hub == hub
                assert model.model_ability == ["ocr"]
            finally:
                if engine != "transformers":
                    model.stop()


def test_negative_matching():
    for cls in LUMA_ENGINES.values():
        assert not cls.match(
            SimpleNamespace(model_name="OvisOCR3", model_format="pytorch")
        )
        assert not cls.match(
            SimpleNamespace(model_name="Uzhi-OCR-Prism-3.2", model_format="pytorch")
        )
        assert not cls.match(
            SimpleNamespace(model_name="Uzhi-OCR-Luma-3.1", model_format="ggufv2")
        )
    for cls in PRISM_ENGINES.values():
        assert not cls.match(
            SimpleNamespace(model_name="TeleOCR", model_format="pytorch")
        )
        assert not cls.match(
            SimpleNamespace(model_name="Uzhi-OCR-Luma-3.1", model_format="pytorch")
        )
        assert not cls.match(
            SimpleNamespace(model_name="Uzhi-OCR-Prism-3.2", model_format="ggufv2")
        )


@pytest.mark.parametrize(
    "cls",
    [
        UzhiOCRLumaModel,
        VLLMUzhiOCRLumaModel,
        SGLangUzhiOCRLumaModel,
        UzhiOCRPrismModel,
        VLLMUzhiOCRPrismModel,
    ],
)
def test_rejects_invalid_image_before_loading(cls, monkeypatch):
    model = cls("uzhi-test")
    monkeypatch.setattr(model, "load", lambda: pytest.fail("Unexpected model load"))
    try:
        with pytest.raises(ValueError, match="Input must be a PIL Image"):
            model.ocr("invalid")
    finally:
        if cls not in (UzhiOCRLumaModel, UzhiOCRPrismModel):
            model.stop()


@pytest.mark.parametrize(
    "prompt",
    [
        None,
        "",
        "OCR",
        "<image>\nFree OCR.",
        "<image>\nFree OCR. Extract all text content from the image.",
        "<image>\nConvert this document to clean markdown format. Extract the text content.",
    ],
)
def test_luma_default_prompt_normalization(prompt):
    assert UzhiOCRLumaModel._normalize_prompt(prompt) == UzhiOCRLumaModel.DEFAULT_PROMPT


def test_luma_grounding_prompt_and_task_resolution(tmp_path):
    assert (
        UzhiOCRLumaModel._normalize_prompt(
            "<image>\n<|grounding|>Convert the document to markdown with structure annotations."
        )
        == LUMA_TASK_PROMPTS["document_structured"]
    )

    # Built-in fallback (e.g., Uzhi-OCR-Luma-3.3 has no prompts/ directory).
    model_no_dir = UzhiOCRLumaModel("luma-test", str(tmp_path))
    kwargs = {"task": "plain_ocr"}
    assert model_no_dir._resolve_prompt(None, kwargs) == LUMA_TASK_PROMPTS["plain_ocr"]
    assert "task" not in kwargs

    # Local prompts/<task>.txt takes precedence when present.
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "plain_ocr.txt").write_text("Custom disk plain OCR prompt\n")
    (prompts_dir / "custom_task.txt").write_text("Disk-only task prompt\n")
    assert (
        model_no_dir._resolve_prompt(None, {"task": "plain_ocr.txt"})
        == "Custom disk plain OCR prompt"
    )
    assert (
        model_no_dir._resolve_prompt(None, {"task": "custom_task"})
        == "Disk-only task prompt"
    )

    # Explicit prompt overrides task.
    kwargs_override = {"task": "plain_ocr"}
    assert (
        model_no_dir._resolve_prompt("Explicit prompt", kwargs_override)
        == "Explicit prompt"
    )
    assert "task" not in kwargs_override

    for bad_task in ("unknown_task", "../escape", 123):
        with pytest.raises(InvalidModelRequestError):
            model_no_dir._resolve_prompt(None, {"task": bad_task})

    with pytest.raises(InvalidModelRequestError):
        model_no_dir._resolve_prompt(123, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", LUMA_ENGINES.values())
@pytest.mark.parametrize("with_disk_prompt", [False, True])
@pytest.mark.parametrize("task_value", ["crosspage_table", "CROSSPAGE_TABLE.txt"])
def test_luma_rejects_crosspage_table_before_loading(
    tmp_path, monkeypatch, cls, with_disk_prompt, task_value
):
    assert "crosspage_table" not in LUMA_TASK_PROMPTS
    if with_disk_prompt:
        prompts_dir = tmp_path / "prompts"
        prompts_dir.mkdir(exist_ok=True)
        (prompts_dir / "crosspage_table.txt").write_text("Cross-page prompt\n")

    model = cls("luma-test", str(tmp_path))
    monkeypatch.setattr(model, "load", lambda: pytest.fail("Unexpected model load"))
    try:
        with pytest.raises(InvalidModelRequestError, match="multi-page"):
            model.ocr(Image.new("RGB", (8, 8)), task=task_value)
    finally:
        if cls is not UzhiOCRLumaModel:
            model.stop()


def test_prism_task_resolution():
    model = UzhiOCRPrismModel("prism-test")
    assert model._resolve_prompt(None, {}) == UzhiOCRPrismModel.DEFAULT_PROMPT
    for task, expected in PRISM_TASK_PROMPTS.items():
        kwargs = {"task": task}
        assert model._resolve_prompt(None, kwargs) == expected
        assert "task" not in kwargs
    assert model._resolve_prompt("Custom prompt", {"task": "table"}) == "Custom prompt"
    for bad_task in ("unknown_task", "../secret", 42):
        with pytest.raises(InvalidModelRequestError):
            model._resolve_prompt(None, {"task": bad_task})


@pytest.mark.parametrize(
    "cls", [VLLMUzhiOCRLumaModel, SGLangUzhiOCRLumaModel, VLLMUzhiOCRPrismModel]
)
def test_offline_models_can_be_serialized_before_loading(cls):
    model = pickle.loads(pickle.dumps(cls("uzhi-test")))
    model.stop()


class FakeInputs(dict):
    def to(self, *args, **kwargs):
        self.to_args = (args, kwargs)
        return self


class FakeLumaProcessor:
    raw = '  first\n\n<img src="images/bbox_1_2_3_4.jpg" />\n\nlast  '

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        if kwargs.get("tokenize"):
            self.inputs = FakeInputs(input_ids=torch.tensor([[1, 2]]))
            return self.inputs
        return "rendered prompt"

    def batch_decode(self, tokens, **kwargs):
        assert tokens.tolist() == [[3, 4]]
        assert kwargs["skip_special_tokens"] is True
        return [self.raw]


def test_luma_transformers_load_and_infer(monkeypatch):
    processor = FakeLumaProcessor()
    calls = {}

    class FakeModel:
        device = torch.device("cpu")

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            assert torch.is_inference_mode_enabled()
            calls["generate"] = kwargs
            return torch.tensor([[1, 2, 3, 4]])

    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda path, **kw: (
            calls.setdefault("processor", (path, kw)),
            processor,
        )[1]
    )
    transformers.AutoModelForImageTextToText = SimpleNamespace(
        from_pretrained=lambda path, **kw: (
            calls.setdefault("model", (path, kw)),
            FakeModel(),
        )[1]
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    model = UzhiOCRLumaModel(
        "luma-test",
        "/models/luma-3.1",
        device="cpu",
        model_spec=SimpleNamespace(
            model_name="Uzhi-OCR-Luma-3.1", model_ability=["ocr"], is_builtin=True
        ),
    )
    image = Image.new("RGBA", (8, 8))
    # Default document_markdown strips bbox img tags when filter_imgtags=True.
    assert model.ocr(image, max_tokens=64) == "first\n\nlast"
    assert (
        processor.messages[0]["content"][1]["text"] == UzhiOCRLumaModel.DEFAULT_PROMPT
    )
    assert processor.template_kwargs["enable_thinking"] is False
    assert calls["generate"]["max_new_tokens"] == 64
    assert "task" not in calls["generate"]

    # Non-markdown task preserves raw output untouched.
    assert model.ocr(image, task="plain_ocr", max_tokens=32) == processor.raw
    assert processor.messages[0]["content"][1]["text"] == LUMA_TASK_PROMPTS["plain_ocr"]
    assert "task" not in calls["generate"]


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_luma_offline_engine_load_infer_and_stop(monkeypatch, engine):
    from .. import vllm as vllm_ocr

    processor = FakeLumaProcessor()
    calls = {}

    class FakeEngine:
        def get_tokenizer(self):
            return processor

        def generate(self, *args, **kwargs):
            calls["generate_thread"] = threading.get_ident()
            calls["args"], calls["kwargs"] = args, kwargs
            if engine == "vllm":
                return [SimpleNamespace(outputs=[SimpleNamespace(text=processor.raw)])]
            return {"text": processor.raw}

        def shutdown(self):
            calls["stop_thread"] = threading.get_ident()

    def load_engine(*args, **kwargs):
        calls["load_thread"] = threading.get_ident()
        calls["load_args"], calls["load_kwargs"] = args, kwargs
        return FakeEngine()

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    vllm = ModuleType("vllm")
    vllm.SamplingParams = FakeSamplingParams
    sglang = ModuleType("sglang")
    sglang.Engine = load_engine
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *a, **k: processor
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(vllm_ocr, "_load_vllm_model", load_engine)

    model = LUMA_ENGINES[engine](
        "luma-test",
        "/models/luma-3.3",
        model_spec=SimpleNamespace(
            model_name="Uzhi-OCR-Luma-3.3", model_ability=["ocr"], is_builtin=True
        ),
    )
    try:
        assert (
            model.ocr(
                Image.new("RGBA", (8, 8)),
                task="document_layout",
                max_tokens=48,
            )
            == processor.raw
        )
        assert processor.messages[0]["content"][1]["text"] == (
            LUMA_TASK_PROMPTS["document_layout"]
        )
        if engine == "vllm":
            assert calls["load_args"][1] == {
                "gpu_memory_utilization": 0.8,
                "gdn_prefill_backend": "triton",
                "limit_mm_per_prompt": {"image": 1, "video": 0},
                "max_model_len": 32768,
            }
            assert calls["args"][1].kwargs == {"max_tokens": 48, "temperature": 0.0}
        else:
            assert calls["kwargs"]["sampling_params"] == {
                "max_new_tokens": 48,
                "temperature": 0.0,
            }
        assert calls["generate_thread"] == calls["load_thread"]
        assert model.ocr(Image.new("RGB", (8, 8))) == "first\n\nlast"
    finally:
        model.stop()
    assert calls["stop_thread"] == calls["load_thread"]


def test_prism_transformers_load_and_infer(monkeypatch):
    calls = {}

    class FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            calls["messages"] = messages
            return "rendered prism prompt"

        def __call__(self, **kwargs):
            calls["proc_kwargs"] = kwargs
            return FakeInputs(input_ids=torch.tensor([[11, 12]]))

        def batch_decode(self, tokens, **kwargs):
            assert tokens.tolist() == [[21, 22]]
            return ["  <fcel>A<nl>  "]

    class FakeModel:
        device = torch.device("cpu")
        dtype = torch.float32

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return torch.tensor([[11, 12, 21, 22]])

    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda path, **kw: (
            calls.setdefault("processor", (path, kw)),
            FakeProcessor(),
        )[1]
    )
    transformers.AutoModel = SimpleNamespace(
        from_pretrained=lambda path, **kw: (
            calls.setdefault("model", (path, kw)),
            FakeModel(),
        )[1]
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    model = UzhiOCRPrismModel(
        "prism-test",
        "/models/prism-3.2",
        device="cpu",
        model_spec=SimpleNamespace(
            model_name=UZHI_OCR_PRISM_MODEL_NAMES[0],
            model_ability=["ocr"],
            is_builtin=True,
        ),
    )
    out = model.ocr(
        Image.new("RGBA", (8, 8)),
        task="table",
        max_tokens=256,
        filter_imgtags=True,
    )
    assert out == "<fcel>A<nl>"
    assert calls["model"][1]["dtype"] is torch.float32
    assert calls["model"][1]["trust_remote_code"] is True
    assert calls["model"][1]["key_mapping"] == UzhiOCRPrismModel.CHECKPOINT_KEY_MAPPING
    assert calls["messages"][1]["content"][1]["text"] == PRISM_TASK_PROMPTS["table"]
    assert calls["generate"]["max_new_tokens"] == 256
    assert "task" not in calls["generate"]
    assert "filter_imgtags" not in calls["generate"]


def test_prism_vllm_load_and_infer(monkeypatch):
    from .. import vllm as vllm_ocr

    calls = {}

    class FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            calls["messages"] = messages
            return "rendered prism vllm prompt"

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeVLLMModel:
        def generate(self, inputs, sampling_params):
            calls["generate_thread"] = threading.get_ident()
            calls["inputs"] = inputs
            calls["sampling"] = sampling_params.kwargs
            return [SimpleNamespace(outputs=[SimpleNamespace(text="  prism vllm  ")])]

        def shutdown(self):
            calls["stop_thread"] = threading.get_ident()

    def fake_load(path, model_kwargs):
        calls["load_thread"] = threading.get_ident()
        calls["load"] = (path, model_kwargs)
        return FakeVLLMModel()

    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda path, **kw: FakeProcessor()
    )
    vllm = ModuleType("vllm")
    vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(vllm_ocr, "_load_vllm_model", fake_load)

    model = VLLMUzhiOCRPrismModel(
        "prism-vllm-test",
        "/models/prism-3.2",
        model_spec=SimpleNamespace(
            model_name="Uzhi-OCR-Prism-3.2", model_ability=["ocr"], is_builtin=True
        ),
    )
    try:
        out = model.ocr(
            Image.new("RGBA", (8, 8)),
            task="layout",
            max_tokens=128,
            filter_imgtags=False,
        )
        assert out == "prism vllm"
        assert calls["load"][1]["hf_overrides"] == {
            "architectures": [MODEL_ARCHITECTURE]
        }
        assert (
            calls["messages"][1]["content"][1]["text"] == PRISM_TASK_PROMPTS["layout"]
        )
        assert calls["sampling"] == {"max_tokens": 128, "temperature": 0.0}
        assert calls["generate_thread"] == calls["load_thread"]
    finally:
        model.stop()
    assert calls["stop_thread"] == calls["load_thread"]
