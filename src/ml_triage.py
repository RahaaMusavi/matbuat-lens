from pathlib import Path
from typing import List
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from src.schemas import OCRLine, TriageResult

MODEL_PATH = Path("data/ml_training/triage_lgbm.joblib")

DOT_CONFUSIONS = {"ب", "پ", "ت", "ث", "ن", "ی", "ج", "چ", "ح", "خ", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف", "ق"}


def extract_line_features(line: OCRLine) -> dict:
    text = line.raw_text
    length = max(len(text), 1)
    tokens = text.split()
    dot_heavy_count = sum(1 for ch in text if ch in DOT_CONFUSIONS)
    zwnj_count = text.count("\u200c")
    non_persian_noise = sum(1 for ch in text if ch in "?!@#$%^&*_~|\\/<>0123456789")
    avg_token_len = sum(len(t) for t in tokens) / max(len(tokens), 1)

    return {
        "ocr_confidence": line.ocr_confidence,
        "blur_score": line.blur_score,
        "ink_density": line.ink_density,
        "char_len": length,
        "dot_heavy_ratio": round(dot_heavy_count / length, 4),
        "zwnj_ratio": round(zwnj_count / length, 4),
        "noise_char_ratio": round(non_persian_noise / length, 4),
        "avg_token_len": round(avg_token_len, 2),
    }


def generate_synthetic_training_data(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        corrupted = int(rng.random() < 0.45)
        if corrupted:
            conf = float(rng.uniform(0.45, 0.86))
            blur = float(rng.uniform(15.0, 95.0))
            ink = float(rng.choice([rng.uniform(0.03, 0.10), rng.uniform(0.32, 0.55)]))
            dot_ratio = float(rng.uniform(0.35, 0.65))
            zwnj_ratio = float(rng.uniform(0.0, 0.01))
            noise_ratio = float(rng.uniform(0.02, 0.15))
            avg_tok = float(rng.choice([rng.uniform(1.5, 3.0), rng.uniform(7.5, 12.0)]))
        else:
            conf = float(rng.uniform(0.87, 0.99))
            blur = float(rng.uniform(110.0, 350.0))
            ink = float(rng.uniform(0.12, 0.28))
            dot_ratio = float(rng.uniform(0.15, 0.40))
            zwnj_ratio = float(rng.uniform(0.01, 0.06))
            noise_ratio = float(rng.uniform(0.0, 0.02))
            avg_tok = float(rng.uniform(3.8, 6.5))

        rows.append({
            "ocr_confidence": round(conf, 4),
            "blur_score": round(blur, 2),
            "ink_density": round(ink, 4),
            "char_len": int(rng.integers(18, 95)),
            "dot_heavy_ratio": round(dot_ratio, 4),
            "zwnj_ratio": round(zwnj_ratio, 4),
            "noise_char_ratio": round(noise_ratio, 4),
            "avg_token_len": round(avg_tok, 2),
            "label": corrupted,
        })
    return pd.DataFrame(rows)


class OCRTriageModel:
    def __init__(self, threshold: float = 0.35) -> None:
        self.threshold = threshold
        self.model = self._load_or_train()

    def _load_or_train(self) -> LGBMClassifier:
        if MODEL_PATH.exists():
            return joblib.load(MODEL_PATH)

        df = generate_synthetic_training_data()
        X = df.drop(columns=["label"])
        y = df["label"]

        clf = LGBMClassifier(
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X, y)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, MODEL_PATH)
        return clf

    def predict(self, line: OCRLine) -> TriageResult:
        feats = extract_line_features(line)
        df = pd.DataFrame([feats])
        risk = float(self.model.predict_proba(df)[0][1])

        drivers: List[str] = []
        if feats["ocr_confidence"] < 0.85:
            drivers.append(f"Low OCR confidence ({feats['ocr_confidence']:.2f})")
        if feats["blur_score"] < 100.0:
            drivers.append(f"Low scan sharpness (blur={feats['blur_score']:.1f})")
        if feats["noise_char_ratio"] > 0.03:
            drivers.append("Unexpected symbol/digit noise in Persian text")
        if feats["avg_token_len"] > 7.5 or feats["avg_token_len"] < 2.8:
            drivers.append(f"Abnormal word segmentation (avg_len={feats['avg_token_len']:.1f})")
        if not drivers and risk >= self.threshold:
            drivers.append("Combined dot-density and ink-contrast anomaly")

        return TriageResult(
            line_id=line.line_id,
            corruption_risk=round(risk, 4),
            needs_agent_repair=risk >= self.threshold,
            risk_drivers=drivers,
        )
