from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from jiwer import cer, wer
from src.agents import ConsultationAgents, deterministic_modern_normalize
from src.ml_triage import OCRTriageModel
from src.rag_store import HistoricalPersianRAG
from src.schemas import CriticVerdict, OCRLine, ProcessedLineResult
import os
load_dotenv()


class MatbuatLensPipeline:
    def __init__(self, risk_threshold: float = 0.35, model: str | None = None) -> None:
        self.triage_model = OCRTriageModel(threshold=risk_threshold)
        self.rag = HistoricalPersianRAG()
        self.agents = ConsultationAgents(model=model)
        self._ocr_engine = None

    def _get_ocr_engine(self):
        if self._ocr_engine is None:
            from src.ocr_engine import PersianOCREngine

            self._ocr_engine = PersianOCREngine()
        return self._ocr_engine

    def _process_single_line(self, line: OCRLine) -> ProcessedLineResult:
        triage = self.triage_model.predict(line)
        if not triage.needs_agent_repair:
            norm_text, _ = deterministic_modern_normalize(line.raw_text)
            verdict = CriticVerdict(
                status="approved",
                final_diplomatic_text=line.raw_text,
                final_normalized_text=norm_text,
                uncertain_spans=[],
                critic_notes="Bypassed LLM agents: ML triage risk below threshold.",
            )
            return ProcessedLineResult(
                ocr=line,
                triage=triage,
                citations=[],
                verdict=verdict,
            )

        citations = self.rag.retrieve(line.raw_text, top_k=4)
        ml_summary = (
            f"risk={getattr(triage, 'risk_score', 0.5):.2f}, "
            f"reason={getattr(triage, 'reason', 'flagged by triage')}"
        )
        verdict = self.agents.consult(line, ml_summary, citations)
        verdict = self.agents.consult(line, ml_summary, citations)
        return ProcessedLineResult(
            ocr=line,
            triage=triage,
            citations=citations,
            verdict=verdict,
        )

    def process_lines(self, lines: List[OCRLine]) -> List[ProcessedLineResult]:
        if not lines:
            return []
        with ThreadPoolExecutor(max_workers = 1 if os.getenv("LLM_PROVIDER", "").lower() == "ollama" else 6) as executor:
            return list(executor.map(self._process_single_line, lines))

    def process_image(self, image_path: str | Path) -> List[ProcessedLineResult]:
        ocr_engine = self._get_ocr_engine()
        lines = ocr_engine.extract_lines(image_path)
        return self.process_lines(lines)

    @staticmethod
    def evaluate_against_gold(
        raw_texts: List[str],
        repaired_texts: List[str],
        gold_texts: List[str],
    ) -> dict:
        raw_joined = "\n".join(raw_texts)
        rep_joined = "\n".join(repaired_texts)
        gold_joined = "\n".join(gold_texts)

        raw_cer = cer(gold_joined, raw_joined)
        rep_cer = cer(gold_joined, rep_joined)
        raw_wer = wer(gold_joined, raw_joined)
        rep_wer = wer(gold_joined, rep_joined)

        return {
            "raw_cer": round(raw_cer, 4),
            "repaired_cer": round(rep_cer, 4),
            "cer_reduction_pct": round(((raw_cer - rep_cer) / max(raw_cer, 1e-6)) * 100, 1),
            "raw_wer": round(raw_wer, 4),
            "repaired_wer": round(rep_wer, 4),
            "wer_reduction_pct": round(((raw_wer - rep_wer) / max(raw_wer, 1e-6)) * 100, 1),
        }