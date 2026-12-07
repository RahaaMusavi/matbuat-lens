import base64
import os
import re
from pathlib import Path
from typing import List
import cv2
import fitz  # PyMuPDF
import numpy as np
from paddleocr import PaddleOCR
from src.agents import get_candidate_models, is_refusal_text
from src.schemas import OCRLine


class PersianOCREngine:
    def __init__(self) -> None:
        self.ocr = PaddleOCR(
            lang="fa",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
            text_det_limit_side_len=1280,
            text_det_limit_type="max",
            text_det_thresh=0.15,
            text_det_box_thresh=0.22,
            text_det_unclip_ratio=1.8,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )
        self.vision_client, self.vision_models = get_candidate_models(role="vision")

    @staticmethod
    def _preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _compute_crop_metrics(img: np.ndarray, bbox: List[List[float]]) -> tuple[float, float]:
        pts = np.array(bbox, dtype=np.int32)
        x_min, y_min = np.maximum(pts.min(axis=0), 0)
        x_max, y_max = pts.max(axis=0)
        crop = img[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            return 0.0, 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        ink_density = float((gray < 140).mean())
        return round(blur_score, 2), round(ink_density, 4)

    @staticmethod
    def _encode_crop_b64(crop: np.ndarray, max_side: int = 1024) -> str | None:
        if crop.size == 0:
            return None
        h, w = crop.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            crop = cv2.resize(
                crop,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _call_vision_with_fallback(self, zone_name: str, b64: str) -> str:
        """Try ranked Vision models with anti-repetition penalties."""
        if not self.vision_client or not self.vision_models:
            return ""

        provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
        extra = (
            {
                "options": {
                    "num_ctx": 8192,
                    "repeat_penalty": 1.25,
                    "repeat_last_n": 128,
                }
            }
            if provider == "ollama"
            else None
        )

        system_prompt = (
            "You are an academic Persian paleography OCR engine digitizing public-domain 1913 Qajar "
            "lithographed newspapers (Čāp-e Sangī) for scholarly research. "
            "STRICT RULES:\n"
            "1. Transcribe ONLY Persian words whose ink strokes are visibly legible in this strip.\n"
            "2. NEVER repeat the same word or phrase over and over.\n"
            "3. Preserve authentic Qajar spelling verbatim (e.g., طهران, بصدای, میکردند, شاگردان).\n"
            "4. Mark genuinely illegible words or lines simply as [uncertain].\n"
            "5. Output one line per visual text row top-to-bottom (max 12 lines), with no commentary or markdown."
        )
        user_content = [
            {
                "type": "text",
                "text": (
                    f"Digitize the visible Persian Nastaliq lines in this {zone_name} strip "
                    f"top-to-bottom. Do not repeat lines; use [uncertain] where ink is illegible:"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
            },
        ]

        for model_name in self.vision_models:
            try:
                kwargs = dict(
                    model=model_name,
                    temperature=0.0,
                    frequency_penalty=0.6,
                    presence_penalty=0.3,
                    max_tokens=300,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                )
                if extra:
                    kwargs["extra_body"] = extra
                resp = self.vision_client.chat.completions.create(**kwargs)
                content = (resp.choices[0].message.content or "").strip()
                persian_chars = sum(1 for ch in content if "\u0600" <= ch <= "\u06ff")
                if not content or is_refusal_text(content) or persian_chars < 4:
                    print(
                        f"[Matbu'atLens] Vision model '{model_name}' refused or returned non-Persian text; trying next..."
                    )
                    continue
                print(f"[Matbu'atLens] Transcribed {zone_name} using '{model_name}'.")
                return content
            except Exception as exc:
                print(
                    f"[Matbu'atLens] Vision model '{model_name}' unavailable ({exc}); trying next..."
                )
                continue

        return ""

    def _transcribe_lithograph_columns(self, clean_img: np.ndarray) -> List[OCRLine]:
        """Segment multi-column lithographs into Masthead + 3 horizontal strips per column."""
        if not self.vision_client:
            return []

        h, w = clean_img.shape[:2]
        split_y = int(h * 0.28)
        mid_x = int(w * 0.50)
        col_h = h - split_y
        band_1 = split_y + int(col_h * 0.34)
        band_2 = split_y + int(col_h * 0.67)

        zones = [
            ("Masthead", clean_img[0:split_y, 0:w], [0, 0, w, split_y]),
            ("Right Column (Top)", clean_img[split_y:band_1, mid_x:w], [mid_x, split_y, w, band_1]),
            ("Right Column (Middle)", clean_img[band_1:band_2, mid_x:w], [mid_x, band_1, w, band_2]),
            ("Right Column (Bottom)", clean_img[band_2:h, mid_x:w], [mid_x, band_2, w, h]),
            ("Left Column (Top)", clean_img[split_y:band_1, 0:mid_x], [0, split_y, mid_x, band_1]),
            ("Left Column (Middle)", clean_img[band_1:band_2, 0:mid_x], [0, band_1, mid_x, band_2]),
            ("Left Column (Bottom)", clean_img[band_2:h, 0:mid_x], [0, band_2, mid_x, h]),
        ]

        lines: List[OCRLine] = []
        idx = 1

        for zone_name, zone_img, (x0, y0, x1, y1) in zones:
            b64 = self._encode_crop_b64(zone_img, max_side=1024)
            if not b64:
                continue

            raw_block = self._call_vision_with_fallback(zone_name, b64)
            if not raw_block:
                continue

            # Deduplicate consecutive repeated lines and catch intra-line n-gram loops
            zone_lines: List[str] = []
            for raw_ln in raw_block.splitlines():
                ln = raw_ln.strip()
                if not ln or is_refusal_text(ln) or "<best partial reading>" in ln:
                    continue
                words = ln.split()
                if len(words) >= 12 and len(set(words)) <= max(4, len(words) // 4):
                    ln = "[uncertain]"
                if zone_lines and ln == zone_lines[-1]:
                    continue
                zone_lines.append(ln)
                if len(zone_lines) >= 14:
                    break

            step_y = (y1 - y0) / max(len(zone_lines), 1)

            for row_i, text in enumerate(zone_lines):
                ly0 = int(y0 + row_i * step_y)
                ly1 = int(min(y0 + (row_i + 1) * step_y + 12, h))
                bbox = [
                    [float(x0), float(ly0)],
                    [float(x1), float(ly0)],
                    [float(x1), float(ly1)],
                    [float(x0), float(ly1)],
                ]
                blur_score, ink_density = self._compute_crop_metrics(clean_img, bbox)
                lines.append(
                    OCRLine(
                        line_id=f"line_{idx:03d}",
                        bbox=bbox,
                        raw_text=text,
                        ocr_confidence=0.68,
                        blur_score=blur_score,
                        ink_density=ink_density,
                        crop_b64=None,
                    )
                )
                idx += 1

        return lines

    def extract_lines(self, image_path: str | Path) -> List[OCRLine]:
        path = Path(image_path)
        if path.suffix.lower() == ".pdf":
            with fitz.open(str(path)) as doc:
                pix = doc[0].get_pixmap(dpi=250, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"Could not read image: {path}")

        clean_img = self._preprocess_for_ocr(img)
        raw_result = self.ocr.ocr(clean_img)

        extracted_items = []
        if raw_result:
            first = raw_result[0]
            if isinstance(first, dict):
                for poly, text, conf in zip(
                    first.get("dt_polys", []),
                    first.get("rec_texts", []),
                    first.get("rec_scores", []),
                ):
                    pts = poly.tolist() if hasattr(poly, "tolist") else poly
                    extracted_items.append((pts, str(text).strip(), float(conf)))
            elif isinstance(first, list):
                for block in first:
                    pts, (text, conf) = block
                    extracted_items.append((pts, str(text).strip(), float(conf)))

        all_texts = [txt for _, txt, _ in extracted_items]
        avg_conf = (
            sum(it[2] for it in extracted_items) / len(extracted_items)
            if extracted_items
            else 0.0
        )
        garbled_count = sum(
            1 for t in all_texts if re.search(r"(.)\1\1", t) or len(t.strip()) <= 2
        )
        garbled_ratio = garbled_count / max(len(all_texts), 1)

        if (avg_conf < 0.78 or garbled_ratio > 0.25) and self.vision_client:
            litho_lines = self._transcribe_lithograph_columns(clean_img)
            if litho_lines:
                return litho_lines

        extracted_items.sort(key=lambda it: it[0][0][1])
        lines: List[OCRLine] = []
        for idx, (bbox, text, conf) in enumerate(extracted_items, start=1):
            if not text:
                continue
            blur_score, ink_density = self._compute_crop_metrics(img, bbox)
            pts = np.array(bbox, dtype=np.int32)
            x_min, y_min = np.maximum(pts.min(axis=0) - 8, 0)
            x_max = min(int(pts[:, 0].max()) + 8, clean_img.shape[1])
            y_max = min(int(pts[:, 1].max()) + 8, clean_img.shape[0])
            crop_b64 = self._encode_crop_b64(clean_img[y_min:y_max, x_min:x_max], max_side=512)
            lines.append(
                OCRLine(
                    line_id=f"line_{idx:03d}",
                    bbox=bbox,
                    raw_text=text,
                    ocr_confidence=round(conf, 4),
                    blur_score=blur_score,
                    ink_density=ink_density,
                    crop_b64=crop_b64,
                )
            )
        return lines