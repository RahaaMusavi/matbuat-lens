from src.pipeline import MatbuatLensPipeline
from src.schemas import OCRLine


def run_benchmark() -> None:
    pipe = MatbuatLensPipeline()

    test_cases = [
        OCRLine(
            line_id="line_001",
            bbox=[[0, 0], [400, 0], [400, 40], [0, 40]],
            raw_text="روزنامه رسمی در دارالخلافه منتشر می شود",
            ocr_confidence=0.96,
            blur_score=220.0,
            ink_density=0.18,
        ),
        OCRLine(
            line_id="line_002",
            bbox=[[0, 50], [400, 50], [400, 90], [0, 90]],
            raw_text="محلس سورای ملی در طهراں تسکیل 8ردید",
            ocr_confidence=0.68,
            blur_score=42.0,
            ink_density=0.39,
        ),
    ]

    gold_diplomatic = [
        "روزنامه رسمی در دارالخلافه منتشر می شود",
        "مجلس شورای ملی در طهران تشکیل گردید",
    ]

    results = pipe.process_lines(test_cases)

    # 1. Verify ML triage routed clean line to fast path and noisy line to agents
    assert results[0].triage.needs_agent_repair is False
    assert results[1].triage.needs_agent_repair is True

    # 2. Verify Diplomatic edition keeps historical 'طهران' while Normalized maps to 'تهران'
    assert "طهران" in results[1].verdict.final_diplomatic_text
    assert "تهران" in results[1].verdict.final_normalized_text

    # 3. Verify ZWNJ inserted in normalized edition
    assert "می\u200cشود" in results[0].verdict.final_normalized_text

    metrics = pipe.evaluate_against_gold(
        [r.ocr.raw_text for r in results],
        [r.verdict.final_diplomatic_text for r in results],
        gold_diplomatic,
    )
    print("All assertions passed! Benchmark metrics:", metrics)


if __name__ == "__main__":
    run_benchmark()