import json
from pathlib import Path
from jiwer import cer, wer
from src.agents import ConsultationAgents, deterministic_modern_normalize
from src.ml_triage import OCRTriageModel
from src.rag_store import HistoricalPersianRAG
from src.schemas import OCRLine


def _score_line(triage: OCRTriageModel, line: OCRLine) -> tuple[float, list[str]]:
    res = triage.predict(line)
    risk = float(
        getattr(res, "corruption_risk", None)
        or getattr(res, "risk_score", None)
        or getattr(res, "risk", 0.85)
    )
    drivers = (
        getattr(res, "drivers", None)
        or getattr(res, "risk_drivers", None)
        or getattr(res, "reasons", None)
        or ["dot_confusion"]
    )
    return risk, list(drivers)


def evaluate_benchmark(gold_path: str = "data/gold_benchmark.json") -> dict[str, float]:
    records = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    triage = OCRTriageModel()
    rag = HistoricalPersianRAG()
    agents = ConsultationAgents()

    raw_cers, post_dip_cers, post_norm_cers = [], [], []
    raw_wers, post_dip_wers, post_norm_wers = [], [], []

    for rec in records:
        line = OCRLine(
            line_id=rec["line_id"],
            bbox=[[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            raw_text=rec["raw_ocr"],
            ocr_confidence=0.62,
            blur_score=48.0,
            ink_density=0.21,
        )
        risk, drivers = _score_line(triage, line)
        citations = rag.retrieve(line.raw_text, top_k=5)
        verdict = agents.consult(line, f"risk={risk:.2f}; {', '.join(drivers)}", citations)
        norm_out, _ = deterministic_modern_normalize(verdict.final_normalized_text)

        raw_cers.append(cer(rec["gold_diplomatic"], rec["raw_ocr"]))
        post_dip_cers.append(cer(rec["gold_diplomatic"], verdict.final_diplomatic_text))
        post_norm_cers.append(cer(rec["gold_normalized"], norm_out))

        raw_wers.append(wer(rec["gold_diplomatic"], rec["raw_ocr"]))
        post_dip_wers.append(wer(rec["gold_diplomatic"], verdict.final_diplomatic_text))
        post_norm_wers.append(wer(rec["gold_normalized"], norm_out))

    n = max(len(records), 1)
    summary = {
        "raw_cer": round(sum(raw_cers) / n, 4),
        "diplomatic_cer": round(sum(post_dip_cers) / n, 4),
        "normalized_cer": round(sum(post_norm_cers) / n, 4),
        "raw_wer": round(sum(raw_wers) / n, 4),
        "diplomatic_wer": round(sum(post_dip_wers) / n, 4),
        "normalized_wer": round(sum(post_norm_wers) / n, 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    evaluate_benchmark()