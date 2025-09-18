from __future__ import annotations

import pandas as pd
import textstat
from tqdm.auto import tqdm


def add_readability_features(df: pd.DataFrame, text_col: str = "scene_text") -> pd.DataFrame:
    df = df.copy()
    texts = df[text_col].tolist()
    df["flesch_reading_ease"] = [float(textstat.flesch_reading_ease(x)) for x in tqdm(texts, desc="Flesch RE")]
    df["flesch_kincaid_grade"] = [float(textstat.flesch_kincaid_grade(x)) for x in tqdm(texts, desc="FKGL")]
    df["gunning_fog"] = [float(textstat.gunning_fog(x)) for x in tqdm(texts, desc="Fog")] 
    df["smog_index"] = [float(textstat.smog_index(x)) for x in tqdm(texts, desc="SMOG")] 
    df["automated_readability_index"] = [float(textstat.automated_readability_index(x)) for x in tqdm(texts, desc="ARI")] 
    return df


