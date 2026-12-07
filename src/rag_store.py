import json
import re
from pathlib import Path
from typing import List
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.schemas import CitationEntry


def normalize_for_search(text: str) -> str:
    # Unify Arabic/Persian variants and strip diacritics/ZWNJ for resilient retrieval
    text = text.replace("\u0643", "\u06a9").replace("\u064a", "\u06cc").replace("\u0649", "\u06cc")
    text = text.replace("\u200c", " ")
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def char_and_word_tokens(text: str) -> List[str]:
    norm = normalize_for_search(text)
    words = norm.split()
    char_ngrams = [norm[i:i + 3] for i in range(max(len(norm) - 2, 1))]
    return words + char_ngrams


class HistoricalPersianRAG:
    def __init__(
        self,
        lexicon_path: str | Path = "data/lexicon/historical_persian.json",
        rules_path: str | Path = "data/rules/orthography_rules.json",
    ) -> None:
        self.entries: List[CitationEntry] = []
        for path in [Path(lexicon_path), Path(rules_path)]:
            if path.exists():
                raw_items = json.loads(path.read_text(encoding="utf-8"))
                self.entries.extend(CitationEntry(**item) for item in raw_items)

        corpus_texts = [
            f"{e.term_or_rule} {e.explanation}" for e in self.entries
        ]
        tokenized_corpus = [char_and_word_tokens(doc) for doc in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.tfidf_matrix = self.tfidf.fit_transform(
            [normalize_for_search(doc) for doc in corpus_texts]
        )

    def retrieve(self, query_text: str, top_k: int = 4) -> List[CitationEntry]:
        if not self.entries:
            return []

        norm_query = normalize_for_search(query_text)
        bm25_scores = np.array(self.bm25.get_scores(char_and_word_tokens(norm_query)), dtype=float)
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        query_vec = self.tfidf.transform([norm_query])
        dense_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Hybrid blend: 60% char+word BM25 (handles dot errors) + 40% subword cosine
        hybrid_scores = 0.6 * bm25_scores + 0.4 * dense_scores
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        results = [self.entries[i] for i in top_indices if hybrid_scores[i] > 0.12]
        # Always include RULE-006 (safe abstention) so the Critic has it grounded
        if not any(r.source_id == "RULE-006" for r in results):
            for entry in self.entries:
                if entry.source_id == "RULE-006":
                    results.append(entry)
                    break
        return results
