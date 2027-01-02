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

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import PIL.Image
import torch

from ....core.exceptions import InvalidModelRequestError
from ....device_utils import get_available_device
from ...utils import allow_trust_remote_code
from .navidc_ocr import NaviDCOCRModel
from .ovisocr3 import OvisOCR3Model

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2

UZHI_OCR_LUMA_MODEL_NAMES = (
    "Uzhi-OCR-Luma-3.1",
    "Uzhi-OCR-Luma-3.2",
    "Uzhi-OCR-Luma-3.2.3",
    "Uzhi-OCR-Luma-3.3",
)
UZHI_OCR_PRISM_MODEL_NAMES = ("Uzhi-OCR-Prism-3.2",)

_SAFE_TASK_RE = re.compile(r"^[a-z0-9_]+$")

_LUMA_CATEGORIES = (
    '["abstract", "algorithm", "aside_text", "chart", "content", '
    '"display_formula", "doc_title", "figure_title", "footer", "footer_image", '
    '"footnote", "formula_number", "header", "header_image", "image", '
    '"inline_formula", "number", "paragraph_title", "reference_content", '
    '"seal", "table", "text", "vertical_text", "vision_footnote"]'
)

LUMA_TASK_PROMPTS: Dict[str, str] = {
    "document_markdown": OvisOCR3Model.DEFAULT_PROMPT,
    "document_structured": (
        "Analyze the document structure and extract text content. Return a single JSON "
        "array in natural reading order.\n\n"
        "Each element follows this schema:\n"
        '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string", '
        '"content": "string"}`\n\n'
        "Rules:\n"
        "1. The bbox coordinates are integers scaled to [0, 1000).\n"
        "2. The category is exactly one of:\n"
        f"{_LUMA_CATEGORIES}.\n"
        "3. The content formatting depends on category:\n"
        '- For "footer_image", "header_image", "image", or "chart": write as an '
        'HTML image tag <img src="images/bbox_{x_min}_{y_min}_{x_max}_{y_max}.jpg" />.\n'
        '- For "display_formula" or "inline_formula": write in LaTeX.\n'
        '- For "table": write as a standard HTML `<table>...</table>`.\n'
        "- Otherwise: write in Markdown.\n"
        "4. Output must be strictly valid JSON. Properly escape quotes and special "
        "characters inside content."
    ),
    "document_layout": (
        "Analyze the document structure and return a single JSON array in natural "
        "reading order.\n\n"
        "Each element follows this schema:\n"
        '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string"}`\n\n'
        "Rules:\n"
        "1. The bbox coordinates are integers scaled to [0, 1000).\n"
        "2. The category is exactly one of:\n"
        f"{_LUMA_CATEGORIES}."
    ),
    "plain_ocr": (
        "Read all the text in the image. Directly output the content.\n\n"
        "Rules:\n"
        "1. Preserve the original text exactly without translation, paraphrasing, "
        "correction, or completion.\n"
        "2. Follow the natural human reading order.\n"
        "3. Output plain text only. Use spaces and line breaks only to preserve text "
        "separation and reading order.\n"
        "4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, "
        "explanations, or code fences."
    ),
    "formula_recognition": (
        "Recognize and transcribe every mathematical expression in the image as LaTeX. "
        "Directly output the formula content.\n\n"
        "Rules:\n"
        "1. Preserve every visible symbol, operator, delimiter, superscript, subscript, "
        "accent, matrix row, alignment, and line break without translation, paraphrasing, "
        "correction, completion, or omission.\n"
        "2. Wrap each standalone or display expression as `$$ ... $$`.\n"
        "3. If multiple standalone expressions are visible, output one `$$ ... $$` block "
        "per expression in natural reading order, separated by a single line break.\n"
        "4. Use one decoded backslash for a LaTeX command and two decoded backslashes "
        "for a LaTeX row break. JSON serialization may escape these backslashes on disk, "
        "but the decoded target must retain valid LaTeX semantics.\n"
        "5. Output formula content only. Do not output prose, explanations, translations, "
        "Markdown code fences, HTML, document-level table markup, or JSON."
    ),
    "chart_parsing": (
        "Parse all key information in the chart and output one valid JSON object using "
        "exactly this top-level schema:\n"
        '{"title":"","source":"","x_title":"","y_title":"","values":{}}\n\n'
        "Rules:\n"
        "1. Preserve visible title, source, axis titles, series or category labels, "
        "x-axis labels, and values without explanation or inference.\n"
        '2. Use the literal string "None" when the chart has no visible value for '
        "title, source, or an axis title. For a dual-axis chart, `y_title` may be an "
        "array of two strings in visual order; otherwise it must be one string.\n"
        "3. `values` must be a non-empty object. Preserve the chart hierarchy and "
        "encode every scalar data value as a JSON string. An empty series name may be "
        'represented by the key "" when the chart has no visible series label.\n'
        "4. Output JSON only. Do not output Python syntax, Markdown fences, comments, "
        "prose, or extra keys."
    ),
    "figure_captioning": (
        "Analyze the document structure and extract text content. Return a single JSON "
        "array in natural reading order.\n\n"
        "Each element follows this schema:\n"
        '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string", '
        '"content": "string"}`\n\n'
        "Rules:\n"
        "1. The bbox coordinates are integers scaled to [0, 1000).\n"
        "2. The category is exactly one of:\n"
        f"{_LUMA_CATEGORIES}.\n"
        "3. The content formatting depends on category:\n"
        '- For "footer_image", "header_image", "image", or "chart":\n'
        "  - Always provide a concise English caption of no more than 100 words inside "
        "`<caption>...</caption>`, preserving visible labels in their original language "
        "when needed.\n"
        "  - For a flowchart, a valid Mermaid representation may follow the caption "
        "inside `<mermaid>...</mermaid>`.\n"
        '- For "display_formula" or "inline_formula": write in LaTeX.\n'
        '- For "table": write as a standard HTML `<table>...</table>`.\n'
        "- Otherwise: write in Markdown.\n"
        "4. Output must be strictly valid JSON. Properly escape quotes and special "
        "characters inside content."
    ),
    "kie_open": (
        "Extract all key-value pairs from the image and return them as a JSON object. "
        "Keep the values exactly as shown, use empty strings for empty values, and use "
        "arrays for repeated values. Output JSON only."
    ),
    "word_spotting": (
        "Locate and transcribe every readable word or text token in the image. Return a "
        "single JSON array in natural reading order.\n\n"
        "Each element follows this schema:\n"
        '`{"bbox": [x_min, y_min, x_max, y_max], "text": "string"}`\n\n'
        "Rules:\n"
        "1. Use word-level annotations. Each element must represent exactly one visible "
        "word or text token. Do not merge multiple words into a text line, paragraph, "
        "label, or table cell.\n"
        "2. The bbox coordinates are integers scaled to [0, 1000).\n"
        "3. Each bbox must tightly enclose its corresponding visible word or text token "
        "and must not include adjacent words or unrelated text regions.\n"
        "4. Preserve the original text exactly without translation, paraphrasing, "
        "correction, or completion.\n"
        "5. Do not add leading or trailing whitespace to text.\n"
        "6. Include every readable word or text token and exclude non-text visual "
        "content.\n"
        "7. Output strictly valid JSON only. Do not output Markdown, explanations, or "
        "code fences. Properly escape quotes, backslashes, and other special characters "
        "inside text."
    ),
    "crosspage_table": (
        "Find and reconstruct every table whose content continues across two or more "
        "consecutive input pages.\n\n"
        "Return only one JSON array. Each cross-page table is one object with exactly "
        "these fields: source_pages and html. source_pages contains the input-local "
        "1-based pages of that table. html contains one complete HTML "
        "<table>...</table>.\n\n"
        'If no cross-page table exists, return [{"source_pages":[],"html":"No '
        'cross-page table exists between these pages."}]. Preserve figures inside '
        'cross-page tables as <img src="page_N/images/bbox_left_top_right_bottom.jpg" '
        "/>; page_N is 1-based. Return no explanation or code fence."
    ),
}

PRISM_TASK_PROMPTS: Dict[str, str] = {
    "text": NaviDCOCRModel.DEFAULT_PROMPT,
    "layout": NaviDCOCRModel.DEFAULT_LAYOUT_PROMPT,
    "layout_seg": "Multi-point Layout Segmentation Analysis.",
    "table": "This is the image of a table. Please output the table in OTSL format.",
    "formula": (
        "Please write out the expression of the formula in the image using LaTeX format."
    ),
    "code": "The image contains a code snippet, please output the parsing result.",
    "seal": "Seal Recognition:",
    "chart": (
        "This is the image of a chart or diagram. Please output a JSON object with keys "
        "chart_type, title, axes, data_table_markdown, and summary."
    ),
    "diagram": (
        "This is an enterprise architecture diagram or flowchart. Please output a JSON "
        "object with keys chart_type, title, mermaid, and summary. Put clean, valid "
        "Mermaid syntax (starting with flowchart TD/LR, graph TD/LR, or sequenceDiagram) "
        "in mermaid. If the image is NOT a diagram or flowchart (e.g. a photo or logo), "
        'output {"chart_type": "non_chart", "title": "", "mermaid": "", "summary": ""}.'
    ),
}


def _normalize_task_name(task: Any) -> Optional[str]:
    if task is None:
        return None
    if not isinstance(task, str):
        raise InvalidModelRequestError("`task` must be a string or null")
    cleaned = task.strip().lower()
    if cleaned.endswith(".txt"):
        cleaned = cleaned[:-4]
    if not cleaned:
        return None
    if not _SAFE_TASK_RE.fullmatch(cleaned):
        raise InvalidModelRequestError(f"Unsupported OCR task: {task!r}")
    return cleaned


class UzhiOCRLumaModel(OvisOCR3Model):
    """Uzhi-OCR-Luma 0.85B Qwen3.5 document parsing OCR models (3.1/3.2/3.2.3/3.3)."""

    MODEL_NAMES = UZHI_OCR_LUMA_MODEL_NAMES
    TASK_PROMPTS = LUMA_TASK_PROMPTS
    NON_GENERATION_KWARGS = OvisOCR3Model.NON_GENERATION_KWARGS + ("task",)
    _WEB_UI_MARKDOWN_PREFIX = "Convert this document to clean markdown format."
    _WEB_UI_GROUNDING_PREFIX = "<|grounding|>"

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name in cls.MODEL_NAMES
            and getattr(model_family, "model_format", None) == "pytorch"
        )

    @classmethod
    def _normalize_prompt(cls, prompt: Optional[str]) -> str:
        if prompt is not None and not isinstance(prompt, str):
            raise InvalidModelRequestError("`prompt` must be a string or null")
        if prompt and prompt.startswith("<image>"):
            prompt = prompt[len("<image>") :].lstrip()
        if not prompt or prompt in (
            "OCR",
            "Free OCR.",
            "Free OCR. Extract all text content from the image.",
        ):
            return cls.DEFAULT_PROMPT
        if prompt.startswith(cls._WEB_UI_MARKDOWN_PREFIX):
            return cls.DEFAULT_PROMPT
        if prompt.startswith(cls._WEB_UI_GROUNDING_PREFIX):
            return cls.TASK_PROMPTS["document_structured"]
        return prompt

    def _load_task_prompt(self, task: str) -> str:
        if self._model_path:
            prompt_file = Path(self._model_path) / "prompts" / f"{task}.txt"
            if prompt_file.is_file():
                text = prompt_file.read_text(encoding="utf-8").strip()
                if text:
                    return text
        if task in self.TASK_PROMPTS:
            return self.TASK_PROMPTS[task]
        supported = ", ".join(sorted(self.TASK_PROMPTS))
        raise InvalidModelRequestError(
            f"Unsupported Uzhi-OCR-Luma task {task!r}; supported tasks: {supported}."
        )

    def _resolve_prompt(self, prompt: Optional[str], kwargs: dict) -> str:
        task = _normalize_task_name(kwargs.pop("task", None))
        if prompt is not None and not isinstance(prompt, str):
            raise InvalidModelRequestError("`prompt` must be a string or null")
        if prompt and prompt.strip():
            return self._normalize_prompt(prompt)
        if task is not None:
            return self._load_task_prompt(task)
        return self.DEFAULT_PROMPT

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        filter_imgtags: bool = True,
        **kwargs: Any,
    ) -> str:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        resolved_prompt = self._resolve_prompt(prompt, kwargs)
        return super().ocr(
            image,
            prompt=resolved_prompt,
            filter_imgtags=filter_imgtags,
            **kwargs,
        )


class UzhiOCRPrismModel(NaviDCOCRModel):
    """Uzhi-OCR-Prism-3.2 1.2B (1.42B params) unified two-stage OCR model."""

    MODEL_NAMES = UZHI_OCR_PRISM_MODEL_NAMES
    TASK_PROMPTS = PRISM_TASK_PROMPTS
    CHECKPOINT_KEY_MAPPING = {
        r"^visual\.": "model.visual.",
        r"^model\.(?!language_model\.|visual\.)": "model.language_model.",
    }
    NON_GENERATION_KWARGS = NaviDCOCRModel.NON_GENERATION_KWARGS + (
        "task",
        "filter_imgtags",
    )

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name in cls.MODEL_NAMES
            and getattr(model_family, "model_format", None) == "pytorch"
        )

    def _resolve_prompt(self, prompt: Optional[str], kwargs: dict) -> str:
        task = _normalize_task_name(kwargs.pop("task", None))
        if prompt is not None and not isinstance(prompt, str):
            raise InvalidModelRequestError("`prompt` must be a string or null")
        if prompt and prompt.strip():
            return self._normalize_prompt(prompt)
        if task is not None:
            if task in self.TASK_PROMPTS:
                return self.TASK_PROMPTS[task]
            supported = ", ".join(sorted(self.TASK_PROMPTS))
            raise InvalidModelRequestError(
                f"Unsupported Uzhi-OCR-Prism task {task!r}; supported tasks: {supported}."
            )
        return self.DEFAULT_PROMPT

    def load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        device = torch.device(self._device or get_available_device())
        model_kwargs = self._kwargs.copy()
        model_kwargs.pop("cpu_offload", None)
        use_fast = model_kwargs.pop("use_fast", True)
        trust_remote_code = allow_trust_remote_code(self.model_family)
        model_kwargs.setdefault("trust_remote_code", trust_remote_code)
        if "torch_dtype" not in model_kwargs:
            model_kwargs.setdefault(
                "dtype", torch.float32 if device.type == "cpu" else torch.bfloat16
            )
        # Transformers 5.x requires an explicit key_mapping for checkpoints whose
        # weights are stored under top-level `visual.` and `model.` prefixes.
        model_kwargs.setdefault("key_mapping", self.CHECKPOINT_KEY_MAPPING)

        self._processor = AutoProcessor.from_pretrained(
            self._model_path,
            trust_remote_code=trust_remote_code,
            use_fast=use_fast,
        )
        model = AutoModel.from_pretrained(self._model_path, **model_kwargs)
        if "device_map" not in model_kwargs:
            model = model.to(device)
        self._model = model.eval()

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        resolved_prompt = self._resolve_prompt(prompt, kwargs)
        max_tokens = kwargs.pop("max_tokens", None)
        if max_tokens is not None:
            kwargs.setdefault("max_new_tokens", max_tokens)
        return super().ocr(image, prompt=resolved_prompt, **kwargs)
