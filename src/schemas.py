from typing import List, Literal
from pydantic import BaseModel, Field


class OCRLine(BaseModel):
    line_id: str
    bbox: List[List[float]]
    raw_text: str
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    blur_score: float = Field(description="Laplacian variance of line crop")
    ink_density: float = Field(description="Ratio of dark foreground pixels")
    crop_b64: str | None = None


class TriageResult(BaseModel):
    line_id: str
    corruption_risk: float = Field(ge=0.0, le=1.0)
    needs_agent_repair: bool
    risk_drivers: List[str]


class CitationEntry(BaseModel):
    source_id: str
    category: Literal["lexicon", "orthography_rule"]
    term_or_rule: str
    explanation: str


class PaleographyProposal(BaseModel):
    repaired_diplomatic_text: str
    suspected_dot_confusions: List[str] = Field(
        default_factory=list,
        description="e.g., b -> p in paytakht"
    )
    used_citation_ids: List[str] = Field(default_factory=list)
    reasoning: str


class OrthographyProposal(BaseModel):
    normalized_modern_text: str
    zwnj_insertions: int = Field(default=0)
    historical_variants_mapped: List[str] = Field(
        default_factory=list,
        description="e.g., old spelling -> modern spelling"
    )
    used_citation_ids: List[str] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    status: Literal["approved", "flagged_uncertain"]
    final_diplomatic_text: str
    final_normalized_text: str
    uncertain_spans: List[str] = Field(default_factory=list)
    critic_notes: str


class ProcessedLineResult(BaseModel):
    ocr: OCRLine
    triage: TriageResult
    citations: List[CitationEntry] = Field(default_factory=list)
    verdict: CriticVerdict
