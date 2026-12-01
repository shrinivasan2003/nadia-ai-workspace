"""OCR for scanned PDF pages using a local Ollama vision model.

Pages are rendered with PDFium (pypdfium2), downscaled to a sensible size and sent to the vision
model one page at a time. Only pages without a usable text layer are OCR'd.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import ollama
import pypdfium2 as pdfium

MIN_TEXT_CHARS = 25        # a page with less selectable text than this is treated as scanned
RENDER_LONG_SIDE = 1600    # px; enough for small print, keeps vision-model input fast
MAX_OCR_PAGES = 300

OCR_PROMPT = (
    "Transcribe all text in this scanned page exactly as written, in reading order. "
    "Keep each table row on its own line with columns separated by ' | '. "
    "Do not summarise, translate or add commentary. Output only the transcription."
)


def pages_needing_ocr(page_texts: List[str]) -> List[int]:
    return [i for i, t in enumerate(page_texts) if len((t or "").strip()) < MIN_TEXT_CHARS][:MAX_OCR_PAGES]


def render_page_jpeg(pdf_bytes: bytes, index: int) -> bytes:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        page = pdf[index]
        width, height = page.get_size()  # PDF points
        scale = min(RENDER_LONG_SIDE / max(width, height, 1), 4.0)
        image = page.render(scale=scale).to_pil().convert("RGB")
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=85)
        page.close()
        return buf.getvalue()
    finally:
        pdf.close()


def transcribe(model: str, image: bytes, caps: List[str], keep_alive: Any, num_ctx: int) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": OCR_PROMPT, "images": [image]}],
        "options": {"temperature": 0, "num_ctx": num_ctx},
        "keep_alive": keep_alive,
    }
    if "thinking" in caps:
        kwargs["think"] = False
    resp = ollama.chat(**kwargs)
    text = (getattr(getattr(resp, "message", None), "content", None) or "").strip()
    # Some OCR models wrap output in a markdown fence; strip it.
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return {
        "text": text.strip(),
        "tokens": getattr(resp, "eval_count", None),
        "seconds": (getattr(resp, "total_duration", 0) or 0) / 1e9,
    }


def pick_ocr_model(catalog: List[Dict[str, Any]], setting: str, loaded: Optional[set] = None) -> Optional[str]:
    vision = [m for m in catalog if "vision" in m["capabilities"]]
    if setting == "off" or not vision:
        return None
    names = [m["name"] for m in vision]
    if setting and setting != "auto":
        return setting if setting in names else None
    loaded = loaded or set()
    # Prefer a vision model that's already in memory (no extra RAM / load time), then the smallest
    # dedicated OCR model, then the smallest general vision model.
    ranked = sorted(vision, key=lambda m: (m["name"] not in loaded, "ocr" not in m["name"].lower(),
                                           m.get("size_gb") or 99))
    return ranked[0]["name"]
