import pytest
from src.agents import ConsultationAgents, deterministic_modern_normalize, is_refusal_text
from src.ml_triage import OCRTriageModel
from src.rag_store import HistoricalPersianRAG
from src.schemas import OCRLine


def test_refusal_markers_english_and_persian():
    assert is_refusal_text("I'm sorry, I cannot transcribe this image.")
    assert is_refusal_text("متأسفانه نمی‌توانم اطلاعات دقیقی ارائه دهم.")
    assert not is_refusal_text("مجله شکوفه منطبعه در طهران")


def test_deterministic_modern_normalize_zwnj_and_digits():
    raw = "شاگردان در اطاق می کردند و مطالعه میکردند نمره ١٤ سالها"
    norm, zwnj = deterministic_modern_normalize(raw)
    assert "اتاق" in norm
    assert "می‌کردند" in norm
    assert "۱۴" in norm
    assert "سال‌ها" in norm
    assert zwnj >= 3


def test_offline_consultation_and_citation_grounding(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    line = OCRLine(
        line_id="test_001",
        bbox=[[0.0, 0.0], [120.0, 0.0], [120.0, 24.0], [0.0, 24.0]],
        raw_text="محلس سورای ملی در طهران",
        ocr_confidence=0.58,
        blur_score=40.0,
        ink_density=0.22,
    )
    triage = OCRTriageModel()
    rag = HistoricalPersianRAG()
    agents = ConsultationAgents()

    res = triage.predict(line)
    risk = float(
        getattr(res, "corruption_risk", None)
        or getattr(res, "risk_score", None)
        or getattr(res, "risk", 0.85)
    )
    drivers = list(
        getattr(res, "drivers", None)
        or getattr(res, "risk_drivers", None)
        or getattr(res, "reasons", None)
        or ["dot_confusion"]
    )

    citations = rag.retrieve(line.raw_text, top_k=5)
    verdict = agents.consult(line, f"risk={risk:.2f}", citations)

    assert "مجلس" in verdict.final_diplomatic_text
    assert "طهران" in verdict.final_diplomatic_text
    assert "تهران" in verdict.final_normalized_text
    assert verdict.status in {"approved", "flagged_uncertain"}