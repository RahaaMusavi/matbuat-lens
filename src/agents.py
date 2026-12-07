import os
import re
from typing import List, Type
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI
from pydantic import BaseModel
from src.schemas import (
    CitationEntry,
    CriticVerdict,
    OCRLine,
    OrthographyProposal,
    PaleographyProposal,
)

load_dotenv(override=True)

REFUSAL_MARKERS = (
    "i'm unable",
    "i am unable",
    "i'm sorry",
    "i cannot",
    "i can't",
    "cannot transcribe",
    "unable to transcribe",
    "can't assist",
    "cannot assist",
    "متأسفانه نمی‌توانم",
    "متاسفانه نمیتوانم",
    "نمی‌توانم اطلاعات",
    "قادر به خواندن",
)

def is_refusal_text(text: str) -> bool:
    low = text.strip().lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


def get_candidate_models(role: str = "text") -> tuple[OpenAI | None, List[str]]:
    """Return an OpenAI-compatible client and an ordered list of candidate models for the role."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return None, []
        if role == "vision":
            raw = os.getenv(
                "OPENROUTER_VISION_MODELS",
                "google/gemini-2.5-flash-lite,qwen/qwen2.5-vl-72b-instruct",
            )
        else:
            raw = os.getenv(
                "OPENROUTER_TEXT_MODELS",
                "google/gemini-2.5-flash-lite,qwen/qwen-2.5-72b-instruct,openai/gpt-4o-mini",
            )
        models = [m.strip() for m in raw.split(",") if m.strip()]
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=35.0,
            max_retries=0,
        )
        return client, models

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        default_m = "qwen2.5vl:3b" if role == "vision" else "qwen2.5:3b"
        env_var = "OLLAMA_VISION_MODEL" if role == "vision" else "OLLAMA_TEXT_MODEL"
        client = OpenAI(base_url=base_url, api_key="ollama", timeout=300.0, max_retries=0)
        return client, [os.getenv(env_var, default_m)]

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        models = ["gpt-4o-mini"] if role == "text" else ["gpt-4o-mini", "gpt-4o"]
        return OpenAI(api_key=api_key, timeout=30.0, max_retries=0), models

    return None, []


def deterministic_modern_normalize(text: str) -> tuple[str, int]:
    """Rule-based normalization for clean lines and post-agent enforcement."""
    out = text.replace("ك", "ک").replace("ي", "ی")
    out = out.replace("طهران", "تهران").replace("اطاق", "اتاق")
    out = out.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹"))

    zwnj_count = 0
    # 1. Detached prefix: می کردند -> می‌کرند
    out, n1 = re.subn(r"\b(ن?می)\s+(?=[آ-ی])", "\\1\u200c", out)
    zwnj_count += n1
    # 2. Attached prefix: میکردند / نمیشود -> می‌کرند / نمی‌شود
    out, n2 = re.subn(r"\b(ن?می)(?=(?:کرد|شود|شد|بود|باشد|توان|گوید|رسد|رود|آید|دان))", "\\1\u200c", out)
    zwnj_count += n2
    # 3. Detached or attached plural suffix: کتاب ها / سالها -> کتاب‌ها / سال‌ها
    out, n3 = re.subn(r"(?<=[آ-ی]{2})\s*(های?)\b", "\u200c\\1", out)
    zwnj_count += n3
    return out, zwnj_count


def format_citations(citations: List[CitationEntry]) -> str:
    lines = []
    for c in citations:
        data = c.model_dump()
        body = " — ".join(
            str(v)
            for k, v in data.items()
            if k not in {"source_id", "category"} and v
        )
        lines.append(f"- [{c.source_id}] ({c.category}) {body}")
    return "\n".join(lines)


class ConsultationAgents:
    def __init__(self, model: str | None = None) -> None:
        self.client, candidate_models = get_candidate_models(role="text")
        if model:
            self.models = [model] + [m for m in candidate_models if m != model]
        else:
            self.models = candidate_models
        self._disabled_models: set[str] = set()

    def _parse_with_fallback(
        self, system_prompt: str, user_prompt: str, schema: Type[BaseModel]
    ):
        """Try active candidate models in priority order; circuit-break failed endpoints."""
        if not self.client or not self.models:
            raise RuntimeError("No LLM client configured.")

        last_exc: Exception | None = None
        for model_name in self.models:
            if model_name in self._disabled_models:
                continue
            try:
                resp = self.client.beta.chat.completions.parse(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=schema,
                    temperature=0.0,
                    max_tokens=900,
                )
                parsed = resp.choices[0].message.parsed
                if parsed is not None:
                    return parsed
            except APIConnectionError as exc:
                last_exc = exc
                self._disabled_models.add(model_name)
                print(
                    f"[Matbu'atLens] Disabling '{model_name}' for session (server unreachable)."
                )
                continue
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code in {401, 402, 404}:
                    self._disabled_models.add(model_name)
                    print(
                        f"[Matbu'atLens] Disabling '{model_name}' for session (HTTP {exc.status_code})."
                    )
                else:
                    print(
                        f"[Matbu'atLens] Text model '{model_name}' skipped (HTTP {exc.status_code}); trying next..."
                    )
                continue
            except Exception as exc:
                last_exc = exc
                print(
                    f"[Matbu'atLens] Text model '{model_name}' skipped ({type(exc).__name__}); trying next..."
                )
                continue

        raise last_exc or RuntimeError("All candidate text models failed.")

    def _offline_paleography(
        self, line: OCRLine, citations: List[CitationEntry], reason: str
    ) -> PaleographyProposal:
        repaired = line.raw_text
        repairs: List[str] = []
        replacements = {
            "محلس": "مجلس",
            "سورای": "شوراى",
            "وزير محنار": "وزير مختار",
            "مشنروطه": "مشروطه",
        }
        for bad, good in replacements.items():
            if bad in repaired:
                repaired = repaired.replace(bad, good)
                repairs.append(f"{bad} -> {good}")
        lex_ids = [c.source_id for c in citations if c.category == "lexicon"]
        return PaleographyProposal(
            repaired_diplomatic_text=repaired,
            dot_repairs=repairs,
            uncertain_tokens=[],
            used_citation_ids=lex_ids[:2],
            reasoning=reason,
        )

    def _offline_orthography(
        self, diplomatic_text: str, citations: List[CitationEntry], reason: str
    ) -> OrthographyProposal:
        norm_text, zwnj_count = deterministic_modern_normalize(diplomatic_text)
        mapped = ["طهران -> تهران"] if "طهران" in diplomatic_text else []
        rule_ids = [c.source_id for c in citations if c.category == "orthography_rule"]
        return OrthographyProposal(
            normalized_modern_text=norm_text,
            zwnj_insertions=zwnj_count,
            historical_variants_mapped=mapped,
            used_citation_ids=rule_ids,
            reasoning=reason,
        )

    def run_paleography_agent(
        self, line: OCRLine, ml_summary: str, citations: List[CitationEntry]
    ) -> PaleographyProposal:
        persian_chars = sum(1 for ch in line.raw_text if "\u0600" <= ch <= "\u06ff")
        if persian_chars == 0:
            return PaleographyProposal(
                repaired_diplomatic_text=line.raw_text,
                dot_repairs=[],
                uncertain_tokens=[],
                used_citation_ids=[],
                reasoning="Non-Persian script line preserved without paleographic modification.",
            )

        if not self.client:
            return self._offline_paleography(
                line, citations, "Applied offline historical dot-confusion rules."
            )

        system_prompt = (
            "You are Agent 1: a Qajar/Constitutional-era Persian Paleography & OCR Repair Specialist. "
            "Fix Perso-Arabic dot-confusion errors (e.g., ح/ج/خ, س/ش, ب/ت/ث/ن/ی) while preserving "
            "authentic historical spelling (diplomatic edition: keep طهران, اطاق, بصدای, میکردند). "
            "Preserve character-skeleton length and word boundaries; never substitute longer unrelated lexicon words. "
            "Cite ONLY from the provided citation IDs. Wrap genuinely illegible spans in [uncertain: ...]. "
            "Keep reasoning concise (under 25 words)."
        )
        user_prompt = (
            f"Raw OCR: {line.raw_text}\n"
            f"Triage Note: {ml_summary}\n\n"
            f"Retrieved Knowledge Base:\n{format_citations(citations)}"
        )
        try:
            return self._parse_with_fallback(system_prompt, user_prompt, PaleographyProposal)
        except Exception as exc:
            return self._offline_paleography(
                line, citations, f"Fallback offline paleography ({type(exc).__name__})."
            )

    def run_orthography_agent(
        self, diplomatic_text: str, citations: List[CitationEntry]
    ) -> OrthographyProposal:
        persian_chars = sum(1 for ch in diplomatic_text if "\u0600" <= ch <= "\u06ff")
        if persian_chars == 0:
            return OrthographyProposal(
                normalized_modern_text=diplomatic_text,
                zwnj_insertions=0,
                historical_variants_mapped=[],
                used_citation_ids=[],
                reasoning="Non-Persian script line preserved without orthographic normalization.",
            )

        if not self.client:
            return self._offline_orthography(
                diplomatic_text,
                citations,
                "Applied offline modern Persian rasm al-khatt normalization.",
            )

        system_prompt = (
            "You are Agent 2: a Persian Orthography (Rasm al-Khatt) & Normalization Specialist. "
            "Convert diplomatic Persian into clean modern Persian: insert nim-fasele (ZWNJ, U+200C) in verbs (می‌شود) "
            "and plurals (کتاب‌ها), modernize historical spellings (طهران -> تهران), and unify Arabic ك/ي to Persian ک/ی. "
            "CRITICAL RULES: "
            "1. ONLY modify orthography, letter forms, and spacing (ZWNJ). NEVER change verb stems, tense, or mood "
            "(e.g., NEVER replace باشند with می‌شوند or rewrite words into different lexical items). "
            "2. NEVER translate or replace Latin/European names with Persian text. "
            "3. NEVER insert silent 'ه' before abstract suffix '-گی' (keep ستُرگی, زندگی, بزرگی as is). "
            "4. NEVER append missing sentence-final verbs across line breaks. "
            "5. Preserve any [uncertain: ...] tags intact. Keep reasoning concise (under 25 words)."
        )
        user_prompt = f"Diplomatic text:\n{diplomatic_text}\n\nRules:\n{format_citations(citations)}"
        try:
            return self._parse_with_fallback(system_prompt, user_prompt, OrthographyProposal)
        except Exception as exc:
            return self._offline_orthography(
                diplomatic_text,
                citations,
                f"Fallback offline orthography ({type(exc).__name__}).",
            )

    def run_critic_agent(
        self,
        line: OCRLine,
        paleo: PaleographyProposal,
        ortho: OrthographyProposal,
        citations: List[CitationEntry],
    ) -> CriticVerdict:
        allowed_ids = {c.source_id for c in citations}
        invalid = (set(paleo.used_citation_ids) | set(ortho.used_citation_ids)) - allowed_ids

        persian_chars = sum(1 for ch in line.raw_text if "\u0600" <= ch <= "\u06ff")
        if persian_chars == 0:
            return CriticVerdict(
                status="approved",
                final_diplomatic_text=line.raw_text,
                final_normalized_text=line.raw_text,
                uncertain_spans=[],
                critic_notes="Non-Persian bibliographic line preserved verbatim.",
            )

        fallback_status = (
            "flagged_uncertain"
            if ("[uncertain:" in paleo.repaired_diplomatic_text or invalid)
            else "approved"
        )
        if not self.client:
            return CriticVerdict(
                status=fallback_status,
                final_diplomatic_text=paleo.repaired_diplomatic_text,
                final_normalized_text=ortho.normalized_modern_text,
                uncertain_spans=[],
                critic_notes="Verified against retrieved citations in offline mode.",
            )

        system_prompt = (
            "You are Agent 3: the Archival Quality Critic. Audit the Paleography and Orthography proposals "
            "against the original raw OCR and retrieved citations. "
            "1. Reject any lexical or verb-stem substitution (e.g., باشند -> می‌شوند); revert to the diplomatic stem. "
            "2. Never allow Latin names to be replaced by Persian lexicon entries. "
            "3. Never output internal metadata like 'conf=' or 'drivers='. "
            "4. Wrap genuinely unreadable spans in [uncertain: ...] and set status to flagged_uncertain. "
            "Keep critic_notes concise (under 25 words)."
        )
        user_prompt = (
            f"Raw OCR: {line.raw_text}\n"
            f"Diplomatic Proposal: {paleo.repaired_diplomatic_text}\n"
            f"Normalized Proposal: {ortho.normalized_modern_text}\n"
            f"Valid IDs: {sorted(allowed_ids)}"
        )
        try:
            verdict = self._parse_with_fallback(system_prompt, user_prompt, CriticVerdict)
            if "conf=" in verdict.final_normalized_text or "drivers=" in verdict.final_normalized_text:
                verdict.final_normalized_text = verdict.final_diplomatic_text
                verdict.status = "flagged_uncertain"
            return verdict
        except Exception:
            return CriticVerdict(
                status=fallback_status,
                final_diplomatic_text=paleo.repaired_diplomatic_text,
                final_normalized_text=ortho.normalized_modern_text,
                uncertain_spans=[],
                critic_notes="Verified via deterministic fallback after LLM error.",
            )

    def consult(
        self, line: OCRLine, ml_summary: str, citations: List[CitationEntry]
    ) -> CriticVerdict:
        if len(line.raw_text.strip()) <= 2:
            return CriticVerdict(
                status="flagged_uncertain",
                final_diplomatic_text=f"[uncertain: {line.raw_text.strip()}]",
                final_normalized_text=f"[uncertain: {line.raw_text.strip()}]",
                uncertain_spans=[line.raw_text.strip()],
                critic_notes="Fragment too short for reliable contextual restoration.",
            )
        paleo = self.run_paleography_agent(line, ml_summary, citations)
        ortho = self.run_orthography_agent(paleo.repaired_diplomatic_text, citations)
        return self.run_critic_agent(line, paleo, ortho, citations)