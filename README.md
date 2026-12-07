# Matbu'atLens: Historical New Persian OCR Post-Correction

**Matbu'atLens** is a modular computational philology pipeline for post-correcting OCR output from 19th- and early 20th-century Qajar lithographed newspapers (*Čāp-e Sangī*, e.g., *Shokūfeh*, 1913). It combines Perso-Arabic OCR, gradient-boosted corruption triage, hybrid retrieval-augmented generation (RAG), and a 3-agent scholarly consultation workflow.

## Pipeline Architecture

1. **Adaptive Page & Strip Ingestion (`src/ocr_engine.py`)**: Uses PyMuPDF, CLAHE contrast enhancement, and PaddleOCR (`PP-OCRv5` / `arabic_PP-OCRv5_mobile_rec`), automatically routing low-confidence or dense Nastaliq columns to multi-strip VLM transcription.
2. **LightGBM Corruption Triage (`src/ml_triage.py`)**: Scores each line's corruption risk from visual blur, ink density, OCR confidence, and character-level Perso-Arabic anomalies—sending clean lines through a zero-cost deterministic fast path and high-risk lines to LLM consultation.
3. **Hybrid BM25 + Subword RAG (`src/rag_store.py`)**: Retrieves Qajar orthographic rules (`RULE-*`) and historical lexical entries (`LEX-*`) to ground proposed repairs in verifiable philological guidelines.
4. **3-Agent Consultation & Multi-Provider Router (`src/agents.py`)**:
   - **Agent 1 (Paleography Specialist)**: Repairs Perso-Arabic dot-confusion errors while preserving authentic Qajar spellings (`طهران`, `اطاق`, `میکردند`) for the **Diplomatic Edition**.
   - **Agent 2 (Orthography Specialist)**: Applies modern Persian *rasm al-khatt* (ZWNJ insertion, `ك/ي` -> `ک/ی`, Eastern Arabic -> Persian numerals) for the **Normalized Modern Edition**.
   - **Agent 3 (Archival Critic)**: Audits proposals against raw OCR and retrieved citation IDs, flagging unreadable spans as `[uncertain]`.
   - **Multi-Backend Support**: Supports local inference via **Ollama** (`qwen2.5vl:3b` + `qwen2.5:3b`), cloud APIs via **OpenRouter / OpenAI** with automatic model fallback, and deterministic offline fallback.

## Illustrative Example (Qajar Press Line)

| Stage | Persian Text | Key Transformation |
| :--- | :--- | :--- |
| **Raw OCR** | `محلس سورای ملی در طهران انعقاد يافت` | Dot confusion (`محلس`, `سورای`) + Arabic `ي` |
| **Diplomatic Edition** | `مجلس شوراى ملی در طهران انعقاد یافت` | Dot confusion repaired; historical `طهران` preserved |
| **Normalized Modern** | `مجلس شورای ملی در تهران انعقاد یافت` | Historical `طهران` -> `تهران`; modern orthography applied |

## Benchmark Evaluation (`data/gold_benchmark.json`)

Evaluated via `python -m src.evaluate` using Character Error Rate (CER) and Word Error Rate (WER) on the bundled Qajar lithograph benchmark (deterministic baseline):

| Edition Stage | CER | WER | Relative Reduction vs. Raw OCR |
| :--- | :---: | :---: | :---: |
| **Raw OCR** | `0.0628` (6.28%) | `0.2571` (25.71%) | Baseline |
| **Diplomatic Edition** | `0.0300` (3.00%) | `0.1545` (15.45%) | **-52.2% CER** / **-39.9% WER** |
| **Normalized Modern Persian** | `0.0234` (2.34%) | `0.0982` (9.82%) | **-62.7% CER** / **-61.8% WER** |

*(Full-page archival evaluation and error analysis on historical Iranian periodicals are reserved for a forthcoming study.)*

## Quickstart

```powershell
# 1. Create and activate virtual environment
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

# 2. Configure local Ollama or OpenRouter in a local .env file (see .env.example)
# LLM_PROVIDER=ollama
# OLLAMA_VISION_MODEL=qwen2.5vl:3b
# OLLAMA_TEXT_MODEL=qwen2.5:3b

# 3. Launch Gradio UI at [http://127.0.0.1:8000](http://127.0.0.1:8000)
python -m app.main

# 4. Run offline unit tests and CER/WER benchmark evaluation
python -m pytest -v
python -m src.evaluate
```
## Acknowledgments

This project was developed in collaboration with **Dr. Mohammad Mehdi Moghimizadeh**, whose expertise in Qajar-era Persian periodicals, historical press orthography, and archival sources informed the philological design, gold-standard benchmark curation, and error taxonomy of **Matbu'atLens**.

Gemini AI was used as a development aid for code editing and debugging.
