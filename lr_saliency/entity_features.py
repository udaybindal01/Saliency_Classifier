from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    import spacy
except Exception:
    spacy = None  # type: ignore


PRONOUNS = {
    "he", "she", "they", "him", "her", "them",
    "his", "hers", "theirs", "himself", "herself", "themselves",
}


def _load_spacy_model():
    if spacy is None:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        try:
            return spacy.load("en_core_web_md")
        except Exception:
            return None


def add_entity_character_features(df: pd.DataFrame, text_col: str = "scene_text") -> pd.DataFrame:
    df = df.copy()
    nlp = _load_spacy_model()
    unique_person_count: List[float] = []
    top_char_rate: List[float] = []
    pronoun_ratio: List[float] = []
    name_repetition_rate: List[float] = []

    texts = df[text_col].tolist()
    if nlp is None:
        # Fallback: zeros when spaCy NER is unavailable
        for t in tqdm(texts, desc="Entity (fallback)"):
            words = t.split()
            wc = max(1, len(words))
            unique_person_count.append(0.0)
            top_char_rate.append(0.0)
            pronoun_ratio.append(float(sum(1 for w in words if w.lower() in PRONOUNS)) / wc)
            name_repetition_rate.append(0.0)
        df["unique_PERSON_count"] = unique_person_count
        df["top_character_mention_rate"] = top_char_rate
        df["pronoun_ratio"] = pronoun_ratio
        df["name_repetition_rate"] = name_repetition_rate
        return df

    for doc in tqdm(nlp.pipe(texts, batch_size=64, disable=[]), total=len(texts), desc="Entity/Character"):
        persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        total_mentions = len(persons)
        norm_names = [p.strip().lower() for p in persons if p.strip()]
        unique_names = set(norm_names)
        unique_person_count.append(float(len(unique_names)))
        if total_mentions > 0:
            # top character mention rate: max name freq / total mentions
            counts = {}
            for n in norm_names:
                counts[n] = counts.get(n, 0) + 1
            top = max(counts.values())
            top_char_rate.append(float(top) / float(total_mentions))
            name_repetition_rate.append(float(total_mentions - len(unique_names)) / float(total_mentions))
        else:
            top_char_rate.append(0.0)
            name_repetition_rate.append(0.0)

        # pronoun ratio: pronoun tokens / total tokens
        tokens = [t.text for t in doc if not t.is_space]
        wc = max(1, len(tokens))
        prons = sum(1 for t in tokens if t.lower() in PRONOUNS or (t.isalpha() and getattr(getattr(t, "pos_", None), "lower", lambda: "")() == "pron"))
        pronoun_ratio.append(float(prons) / float(wc))

    df["unique_PERSON_count"] = unique_person_count
    df["top_character_mention_rate"] = top_char_rate
    df["pronoun_ratio"] = pronoun_ratio
    df["name_repetition_rate"] = name_repetition_rate
    return df


