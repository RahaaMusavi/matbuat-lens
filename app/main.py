from pathlib import Path
from typing import List
import gradio as gr
from fastapi import FastAPI, File, UploadFile
from src.pipeline import MatbuatLensPipeline
from src.schemas import OCRLine, ProcessedLineResult

app = FastAPI(title="Matbu'atLens API", version="0.1.0")
pipeline = MatbuatLensPipeline()


def format_results_table(results: List[ProcessedLineResult]) -> list[list]:
    rows = []
    for r in results:
        cites = ", ".join(c.source_id for c in r.citations) if r.citations else "Fast-path (no LLM)"
        rows.append([
            r.ocr.line_id,
            f"{r.triage.corruption_risk:.2f} ({'Agent' if r.triage.needs_agent_repair else 'Clean'})",
            r.ocr.raw_text,
            r.verdict.final_diplomatic_text,
            r.verdict.final_normalized_text,
            cites,
            r.verdict.status,
        ])
    return rows


def run_image_pipeline(image_path: str):
    if not image_path:
        return [], "Please upload a scanned Persian page image or click the Demo button."
    results = pipeline.process_image(image_path)
    diplomatic_full = "\n".join(r.verdict.final_diplomatic_text for r in results)
    normalized_full = "\n".join(r.verdict.final_normalized_text for r in results)
    summary = (
        f"Processed {len(results)} lines | "
        f"Agent-repaired: {sum(1 for r in results if r.triage.needs_agent_repair)} | "
        f"Fast-path clean: {sum(1 for r in results if not r.triage.needs_agent_repair)}\n\n"
        f"--- Diplomatic Edition ---\n{diplomatic_full}\n\n"
        f"--- Normalized Modern Persian ---\n{normalized_full}"
    )
    return format_results_table(results), summary


def run_builtin_demo():
    demo_lines = [
        OCRLine(
            line_id="line_001",
            bbox=[[0, 0], [450, 0], [450, 40], [0, 40]],
            raw_text="روزنامه رسمی در دارالخلافه منتشر می شود",
            ocr_confidence=0.96,
            blur_score=220.0,
            ink_density=0.18,
        ),
        OCRLine(
            line_id="line_002",
            bbox=[[0, 50], [450, 50], [450, 90], [0, 90]],
            raw_text="محلس سورای ملی در طهراں تسکیل 8ردید",
            ocr_confidence=0.68,
            blur_score=42.0,
            ink_density=0.39,
        ),
    ]
    gold = [
        "روزنامه رسمی در دارالخلافه منتشر می شود",
        "مجلس شورای ملی در طهران تشکیل گردید",
    ]
    results = pipeline.process_lines(demo_lines)
    metrics = pipeline.evaluate_against_gold(
        [r.ocr.raw_text for r in results],
        [r.verdict.final_diplomatic_text for r in results],
        gold,
    )
    summary = (
        f"CER: {metrics['raw_cer']} -> {metrics['repaired_cer']} "
        f"(-{metrics['cer_reduction_pct']}%) | "
        f"WER: {metrics['raw_wer']} -> {metrics['repaired_wer']} "
        f"(-{metrics['wer_reduction_pct']}%)"
    )
    return format_results_table(results), summary


@app.post("/api/process-image", response_model=List[ProcessedLineResult])
async def api_process_image(file: UploadFile = File(...)):
    tmp_path = Path("data/samples") / file.filename
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_bytes(await file.read())
    return pipeline.process_image(tmp_path)


with gr.Blocks(title="Matbu'atLens — Historical Persian OCR & Archive Explorer") as demo:
    gr.Markdown(
        "# Matbu'atLens: Historical New Persian OCR Post-Correction\n"
        "Combines **Perso-Arabic OCR**, **LightGBM Corruption Triage**, **Hybrid BM25+Subword RAG**, "
        "and a **3-Agent Paleography, Orthography & Archival Critic Consultation**."
    )
    with gr.Row():
        file_input = gr.File(
            label="Upload Historical Persian Scan (PDF, PNG, JPG, TIFF)",
            file_types=[".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"],
            type="filepath",
        )
        summary_box = gr.Textbox(label="Edition Output & Evaluation Metrics", lines=10)

    with gr.Row():
        run_btn = gr.Button("Process Uploaded Scan", variant="primary")
        demo_btn = gr.Button("Run Built-in Historical Press Demo")

    table_out = gr.Dataframe(
        headers=["Line", "ML Risk", "Raw OCR", "Diplomatic Edition", "Normalized Modern", "RAG Citations", "Critic Status"],
        wrap=True,
    )

    run_btn.click(fn=run_image_pipeline, inputs=[file_input], outputs=[table_out, summary_box])
    demo_btn.click(fn=run_builtin_demo, inputs=[], outputs=[table_out, summary_box])

app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)