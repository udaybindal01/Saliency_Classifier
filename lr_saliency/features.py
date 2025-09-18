from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np
import pandas as pd

import nltk
from tqdm.auto import tqdm

try:
    from nltk.corpus import stopwords
except LookupError:
    nltk.download("stopwords")
    from nltk.corpus import stopwords

# Ensure punkt for sentence tokenization used later for surprisal consistency
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

EN_STOPWORDS = set(stopwords.words("english"))


def _tokenize_words(text: str) -> List[str]:
    return [w for w in nltk.word_tokenize(text) if any(c.isalpha() for c in w)]


def type_token_ratio(text: str, exclude_function_words: bool = False) -> float:
    tokens = _tokenize_words(text)
    if exclude_function_words:
        tokens = [t for t in tokens if t.lower() not in EN_STOPWORDS]
    if not tokens:
        return 0.0
    unique = set(t.lower() for t in tokens)
    return float(len(unique)) / float(len(tokens))


def add_ttr_features(df: pd.DataFrame, text_col: str = "scene_text") -> pd.DataFrame:
    df = df.copy()
    df["ttr"] = [
        type_token_ratio(x, exclude_function_words=False)
        for x in tqdm(df[text_col].tolist(), desc="TTR")
    ]
    # Drop ttr_no_func per pruning suggestion
    return df


def _sentence_tokenize(text: str) -> List[str]:
    try:
        return nltk.sent_tokenize(text)
    except Exception:
        return [text]


def add_length_structure_features(df: pd.DataFrame, text_col: str = "scene_text") -> pd.DataFrame:
    df = df.copy()
    texts = df[text_col].tolist()
    sent_counts: List[int] = []
    token_counts: List[int] = []
    avg_sent_len: List[float] = []
    var_sent_len: List[float] = []
    exclaim_rate: List[float] = []
    question_rate: List[float] = []
    uppercase_ratio: List[float] = []
    dialogue_ratio: List[float] = []
    for t in tqdm(texts, desc="Len/Struct"):
        sents = _sentence_tokenize(t or "")
        sents = [s for s in sents if s.strip()]
        sent_counts.append(len(sents))
        words = _tokenize_words(t or "")
        token_counts.append(len(words))
        slens = [len(_tokenize_words(s)) for s in sents] or [0]
        avg_sent_len.append(float(np.mean(slens)))
        var_sent_len.append(float(np.var(slens)))
        text_len = max(1, len(t))
        exclaim_rate.append(t.count("!") / text_len)
        question_rate.append(t.count("?") / text_len)
        upper = sum(1 for c in t if c.isupper())
        letters = sum(1 for c in t if c.isalpha())
        uppercase_ratio.append((upper / letters) if letters else 0.0)
        # simple dialogue heuristic: lines starting with uppercase word + colon, or quoted text
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        dialogue_lines = [ln for ln in lines if (":" in ln.split(" ")[0] if ln.split(" ") else False) or ("\"" in ln or "'" in ln)]
        dialogue_ratio.append((len(dialogue_lines) / len(lines)) if lines else 0.0)
    df["sentence_count"] = sent_counts
    df["token_count"] = token_counts
    df["avg_sentence_len"] = avg_sent_len
    df["var_sentence_len"] = var_sent_len
    df["exclaim_rate"] = exclaim_rate
    df["question_rate"] = question_rate
    df["uppercase_ratio"] = uppercase_ratio
    df["dialogue_ratio"] = dialogue_ratio
    return df


def add_position_overlap_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # position
    if "scene_index" in df.columns:
        by_movie = df.groupby("movie_id")["scene_index"].transform("max").replace(0, 1)
        df["scene_index_norm"] = df["scene_index"] / by_movie
    else:
        df["scene_index_norm"] = 0.0
    # lexical overlap with neighbors (Jaccard)
    def jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        return float(len(a & b)) / float(len(a | b))
    prev_overlap: List[float] = []
    next_overlap: List[float] = []
    for i in tqdm(range(len(df)), desc="Overlap"):
        cur = set(w.lower() for w in _tokenize_words(df.loc[i, "scene_text"]) if w)
        # find prev/next within same movie
        prev_set: set = set()
        next_set: set = set()
        if i > 0 and df.loc[i - 1, "movie_id"] == df.loc[i, "movie_id"]:
            prev_set = set(w.lower() for w in _tokenize_words(df.loc[i - 1, "scene_text"]))
        if i + 1 < len(df) and df.loc[i + 1, "movie_id"] == df.loc[i, "movie_id"]:
            next_set = set(w.lower() for w in _tokenize_words(df.loc[i + 1, "scene_text"]))
        prev_overlap.append(jaccard(cur, prev_set))
        next_overlap.append(jaccard(cur, next_set))
    df["overlap_prev"] = prev_overlap
    df["overlap_next"] = next_overlap
    return df


