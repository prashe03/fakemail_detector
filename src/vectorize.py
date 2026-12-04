from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
import sys
from typing import Any, Literal

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
from scipy.sparse import csr_matrix, hstack

from src.features import FEATURE_NAMES, extract_structural_matrix
from src.load_emails import read_csv_rows

CLEANED_CSV = PROJECT_DIR / "dataset" / "cleaned_emails.csv"

ENGLISH_STOP_WORDS = frozenset({
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "an", "and", "another",
    "any", "anyone", "anything", "are", "around", "as", "at", "back", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can", "cannot", "could",
    "did", "do", "does", "doing", "done", "down", "during", "each", "either", "else", "enough",
    "etc", "even", "ever", "every", "few", "for", "from", "further", "get", "give", "go",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "however", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "keep", "least", "less", "let", "like", "made", "make", "many", "may", "me", "might",
    "more", "most", "much", "must", "my", "myself", "name", "neither", "never", "next", "no",
    "none", "nor", "not", "nothing", "now", "of", "off", "often", "on", "once", "one", "only",
    "onto", "or", "other", "others", "our", "ours", "ourselves", "out", "over", "own", "part",
    "per", "perhaps", "put", "quite", "rather", "really", "regarding", "same", "say", "see",
    "seem", "seemed", "seems", "several", "she", "should", "since", "so", "some", "someone",
    "something", "sometimes", "still", "such", "take", "than", "that", "the", "their", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "though", "three",
    "through", "thus", "to", "together", "too", "toward", "towards", "under", "until", "up",
    "upon", "us", "use", "used", "using", "very", "via", "was", "we", "well", "were", "what",
    "whatever", "when", "where", "whether", "which", "while", "who", "whom", "whose", "why",
    "will", "with", "within", "without", "would", "yet", "you", "your", "yours", "yourself",
    "yourselves",
})

WORD_TOKEN_RE = re.compile(r"[a-z_]{2,}")


class TfidfNgramVectorizer:
    """Sparse TF-IDF vectorizer supporting word and character_wb n-grams."""

    def __init__(
        self,
        analyzer: Literal["word", "char_wb"] = "word",
        ngram_range: tuple[int, int] = (1, 1),
        max_features: int = 8000,
        min_df: int = 2,
        sublinear_tf: bool = True,
        stop_words: frozenset[str] | None = ENGLISH_STOP_WORDS,
        prefix: str = "",
    ) -> None:
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words if analyzer == "word" else None
        self.prefix = prefix
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0, dtype=np.float64)
        self.terms_: list[str] = []

    def _extract_terms(self, text: str) -> list[str]:
        low = (text or "").lower()
        min_n, max_n = self.ngram_range

        if self.analyzer == "word":
            tokens = WORD_TOKEN_RE.findall(low)
            if self.stop_words:
                tokens = [t for t in tokens if t not in self.stop_words]
            if min_n == 1 and max_n == 1:
                return tokens
            terms: list[str] = []
            n_tok = len(tokens)
            for n in range(min_n, max_n + 1):
                if n == 1:
                    terms.extend(tokens)
                else:
                    for i in range(n_tok - n + 1):
                        terms.append(" ".join(tokens[i : i + n]))
            return terms

        # char_wb analyzer: character n-grams inside word boundaries
        tokens = WORD_TOKEN_RE.findall(low)
        terms = []
        for tok in tokens:
            padded = f" {tok} "
            plen = len(padded)
            for n in range(min_n, max_n + 1):
                if plen >= n:
                    for i in range(plen - n + 1):
                        terms.append(padded[i : i + n])
        return terms

    def fit(self, texts: list[str]) -> "TfidfNgramVectorizer":
        n_docs = len(texts)
        doc_freq: Counter[str] = Counter()
        total_tf: Counter[str] = Counter()

        for text in texts:
            terms = self._extract_terms(text)
            if not terms:
                continue
            total_tf.update(terms)
            doc_freq.update(set(terms))

        candidates = [
            (term, df)
            for term, df in doc_freq.items()
            if df >= self.min_df
        ]
        # Rank by total corpus frequency, breaking ties deterministically by term
        candidates.sort(key=lambda item: (-total_tf[item[0]], item[0]))
        if self.max_features and len(candidates) > self.max_features:
            candidates = candidates[: self.max_features]

        # Alphabetical vocab ordering for clean deterministic matrix layout
        selected = sorted(candidates, key=lambda item: item[0])
        self.terms_ = [term for term, _ in selected]
        self.vocabulary_ = {term: idx for idx, term in enumerate(self.terms_)}
        self.idf_ = np.asarray(
            [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in selected],
            dtype=np.float64,
        )
        return self

    def transform(self, texts: list[str]) -> csr_matrix:
        n_docs = len(texts)
        n_feats = len(self.terms_)
        if n_feats == 0:
            return csr_matrix((n_docs, 0), dtype=np.float64)

        data: list[float] = []
        indices: list[int] = []
        indptr: list[int] = [0]
        vocab = self.vocabulary_
        idf = self.idf_

        for text in texts:
            tf_counts: Counter[int] = Counter()
            for term in self._extract_terms(text):
                idx = vocab.get(term)
                if idx is not None:
                    tf_counts[idx] += 1

            if not tf_counts:
                indptr.append(len(data))
                continue

            row_vals = []
            row_cols = []
            norm_sq = 0.0
            for idx, raw_tf in sorted(tf_counts.items()):
                tf = (1.0 + math.log(raw_tf)) if self.sublinear_tf else float(raw_tf)
                val = tf * float(idf[idx])
                row_cols.append(idx)
                row_vals.append(val)
                norm_sq += val * val

            inv_norm = 1.0 / math.sqrt(norm_sq) if norm_sq > 0.0 else 1.0
            for col, val in zip(row_cols, row_vals):
                indices.append(col)
                data.append(val * inv_norm)
            indptr.append(len(data))

        return csr_matrix((data, indices, indptr), shape=(n_docs, n_feats), dtype=np.float64)

    def fit_transform(self, texts: list[str]) -> csr_matrix:
        return self.fit(texts).transform(texts)

    def get_feature_names_out(self) -> list[str]:
        return [f"{self.prefix}{t}" for t in self.terms_]


class FeatureScaler:
    """Dense numeric matrix scaler supporting standard (z-score) and minmax [0, 1] modes."""

    def __init__(self, mode: Literal["standard", "minmax"] = "standard") -> None:
        self.mode = mode
        self.offset_: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale_: np.ndarray = np.empty(0, dtype=np.float64)

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        if self.mode == "standard":
            self.offset_ = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            self.scale_ = np.where(std > 1e-12, std, 1.0)
        else:
            self.offset_ = np.min(X, axis=0)
            span = np.max(X, axis=0) - self.offset_
            self.scale_ = np.where(span > 1e-12, span, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        scaled = (X - self.offset_) / self.scale_
        if self.mode == "minmax":
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class EmailFeaturePipeline:
    """Combined sparse feature extractor (word TF-IDF + char TF-IDF + scaled structural signals)."""

    def __init__(
        self,
        scale_mode: Literal["standard", "minmax"] = "standard",
        word_max_features: int = 8000,
        char_max_features: int = 8000,
    ) -> None:
        self.word_vec = TfidfNgramVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=word_max_features,
            min_df=2,
            sublinear_tf=True,
            prefix="word_tfidf__",
        )
        self.char_vec = TfidfNgramVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=char_max_features,
            min_df=3,
            sublinear_tf=True,
            prefix="char_tfidf__",
        )
        self.scaler = FeatureScaler(mode=scale_mode)

    def fit(self, records: list[dict[str, Any]]) -> "EmailFeaturePipeline":
        texts = [str(r.get("clean_text") or "") for r in records]
        self.word_vec.fit(texts)
        self.char_vec.fit(texts)
        struct = extract_structural_matrix(records)
        self.scaler.fit(struct)
        return self

    def transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        texts = [str(r.get("clean_text") or "") for r in records]
        x_word = self.word_vec.transform(texts)
        x_char = self.char_vec.transform(texts)
        x_struct = csr_matrix(self.scaler.transform(extract_structural_matrix(records)))
        return hstack([x_word, x_char, x_struct], format="csr")

    def fit_transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        self.fit(records)
        return self.transform(records)

    def get_feature_names_out(self) -> list[str]:
        return (
            self.word_vec.get_feature_names_out()
            + self.char_vec.get_feature_names_out()
            + [f"structural__{name}" for name in FEATURE_NAMES]
        )


def build_feature_pipeline(
    scale_mode: Literal["standard", "minmax"] = "standard",
    word_max_features: int = 8000,
    char_max_features: int = 8000,
) -> EmailFeaturePipeline:
    """Factory function creating an EmailFeaturePipeline instance."""
    return EmailFeaturePipeline(
        scale_mode=scale_mode,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
    )


def main() -> None:
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(f"Missing {CLEANED_CSV}. Run src/preprocess.py first.")

    rows = read_csv_rows(CLEANED_CSV)
    pipeline = build_feature_pipeline()
    X = pipeline.fit_transform(rows)
    print("Feature pipeline conversion completed!")
    print("Number of emails:", X.shape[0])
    print("Total combined features:", X.shape[1])


if __name__ == "__main__":
    main()
