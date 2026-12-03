"""Навчальний розв'язок лабораторної роботи 2 (варіант 18)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
RESOURCE_DIR = ROOT / "resources"
OUTPUT_DIR = ROOT / "outputs" / "lab2"
FIGURE_DIR = ROOT / "figures" / "lab2"
RANDOM_STATE = 18

ABBREVIATIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "'re": " are",
    "'ve": " have", "'ll": " will", "'d": " would", "'m": " am",
    "it's": "it is", "that's": "that is", "what's": "what is",
    "i'm": "i am", "we're": "we are", "they're": "they are",
}
SPELLING_FIXES = {
    "teh": "the", "recieve": "receive", "adress": "address",
    "langauge": "language", "similiar": "similar", "wierd": "weird",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor"}
STEMMER = PorterStemmer()

def extract_texts(path: Path | None = None) -> list[str]:
    """Зчитати список текстів із JSON, приймаючи рядки або словники."""
    source = path or RESOURCE_DIR / "data.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = payload.get("texts", payload) if isinstance(payload, dict) else payload
    texts: list[str] = []
    for record in records:
        if isinstance(record, str):
            text = record
        elif isinstance(record, dict):
            text = next((str(value) for value in record.values() if isinstance(value, str)), "")
        else:
            text = str(record)
        if text.strip():
            texts.append(text.strip())
    if not texts:
        raise ValueError(f"Файл не містить текстів: {source}")
    return texts


def extract_own_texts(count: int = 18, seed: int = RANDOM_STATE) -> list[str]:
    """Взяти відгуки для власного експерименту: 18 записів, відтворювана вибірка."""
    frame = pd.read_csv(RESOURCE_DIR / "reviews.csv", usecols=["Review"])
    available = frame["Review"].dropna().astype(str)
    sample = available.sample(n=min(count, len(available)), random_state=seed)
    return sample.tolist()


def expand_abbreviations(text: str) -> str:
    result = text.lower()
    for short, expanded in ABBREVIATIONS.items():
        result = result.replace(short, expanded)
    return result


def correct_common_spelling(text: str) -> str:
    return re.sub(r"\b[\w']+\b", lambda match: SPELLING_FIXES.get(match.group(0), match.group(0)), text)


def process_text(text: str) -> str:
    """Нормалізувати англомовний текст, зберігаючи заперечення."""
    expanded = expand_abbreviations(text)
    corrected = correct_common_spelling(expanded)
    letters_only = re.sub(r"[^a-z\s]", " ", corrected)
    tokens = re.sub(r"\s+", " ", letters_only).strip().split()
    tokens = [STEMMER.stem(token) for token in tokens if token not in STOP_WORDS and len(token) > 1]
    return " ".join(tokens)


def _tfidf_similarity(texts: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    processed = [process_text(text) for text in texts]
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    vectors = vectorizer.fit_transform(processed)
    matrix = cosine_similarity(vectors)
    return pd.DataFrame(matrix), vectors.toarray()


def _plot_heatmap(matrix: pd.DataFrame, texts: list[str], output: Path, title: str) -> None:
    labels = []
    for index, text in enumerate(texts, start=1):
        words = re.findall(r"[A-Za-z]+", text.lower())[:5]
        labels.append(f"{index}. " + " ".join(words))
    size = max(7, min(13, 0.55 * len(texts) + 5))
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    sns.heatmap(matrix, annot=len(texts) <= 12, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, square=True, ax=ax,
                annot_kws={"fontsize": 8})
    ax.set(title=title, xlabel="Документ", ylabel="Документ")
    ax.tick_params(axis="x", labelrotation=65, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def _top_pairs(matrix: pd.DataFrame, texts: list[str], limit: int = 10) -> pd.DataFrame:
    values = matrix.to_numpy(copy=True)
    np.fill_diagonal(values, -1)
    pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            pairs.append({"doc_1": i + 1, "doc_2": j + 1, "similarity": float(matrix.iat[i, j]),
                          "preview_1": texts[i][:100], "preview_2": texts[j][:100]})
    return pd.DataFrame(pairs).sort_values("similarity", ascending=False).head(limit).reset_index(drop=True)


def run() -> dict[str, object]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    corpus_texts = extract_texts()
    own_texts = extract_own_texts()
    main_matrix, _ = _tfidf_similarity(corpus_texts)
    own_matrix, _ = _tfidf_similarity(own_texts)
    main_matrix.to_csv(OUTPUT_DIR / "corpus_cosine_similarity.csv", index=False)
    own_matrix.to_csv(OUTPUT_DIR / "own_cosine_similarity.csv", index=False)
    pd.DataFrame({"raw": corpus_texts, "processed": [process_text(t) for t in corpus_texts]}).to_csv(
        OUTPUT_DIR / "corpus_processed.csv", index=False
    )
    (RESOURCE_DIR / "own_texts.json").write_text(json.dumps({"texts": own_texts}, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_heatmap(main_matrix, corpus_texts, FIGURE_DIR / "corpus_tfidf_heatmap.png", "TF-IDF: схожість текстів з data.json")
    _plot_heatmap(own_matrix, own_texts, FIGURE_DIR / "own_tfidf_heatmap.png", "TF-IDF: тематичний корпус")
    pairs = _top_pairs(own_matrix, own_texts)
    pairs.to_csv(OUTPUT_DIR / "own_top_similar_pairs.csv", index=False)

    summary = {
        "variant_seed": RANDOM_STATE,
        "main_text_count": len(corpus_texts),
        "main_text_lengths": [len(text) for text in corpus_texts],
        "main_matrix_shape": list(main_matrix.shape),
        "main_matrix_diagonal_min": float(np.diag(main_matrix).min()),
        "own_text_count": len(own_texts),
        "own_matrix_shape": list(own_matrix.shape),
        "own_top_pairs": pairs.head(5).to_dict(orient="records"),
        "note": "Схожість вимірює збіг термінів, а не семантичну тотожність; порожній після очищення текст має нульовий вектор.",
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run()
