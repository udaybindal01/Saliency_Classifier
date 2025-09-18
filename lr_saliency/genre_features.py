from __future__ import annotations

from typing import List, Optional, Tuple, Dict

import os
import sys
import pandas as pd


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GC_DIR = os.path.join(_ROOT, "Genre_Classifier")
for p in (_ROOT, _GC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


from Genre_Classifier.linguistic_features import FeatureExtractor as GCFeatureExtractor  # type: ignore


_GC_EXTRACTORS: Dict[Tuple[str, ...], GCFeatureExtractor] = {}


def _get_gc_extractor(groups: Optional[List[str]] = None) -> GCFeatureExtractor:
    key: Tuple[str, ...] = tuple(sorted(groups)) if groups else ("__ALL__",)
    if key not in _GC_EXTRACTORS:
        _GC_EXTRACTORS[key] = GCFeatureExtractor(feature_groups=(groups or "all"))
    return _GC_EXTRACTORS[key]


def add_genre_classifier_features(df: pd.DataFrame, text_col: str = "scene_text", groups: Optional[List[str]] = None) -> pd.DataFrame:

    df = df.copy()
    extractor = _get_gc_extractor(groups)
    # Run the extractor on a mirror dataframe to leverage its batching/caching
    temp = pd.DataFrame({"text": df[text_col].astype(str).tolist()})
    feats = extractor.extract_features_from_dataframe(temp, text_column="text")
    # Prefix columns to avoid collisions
    feats = feats.add_prefix("gc_")
    # Align lengths; fill missing
    feats = feats.reindex(range(len(df))).fillna(0)
    # Concatenate side-by-side, index preserved
    df = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    return df


def list_genre_feature_columns(example_texts: List[str] | None = None, groups: Optional[List[str]] = None) -> List[str]:
    """Return the list of gc_* feature column names that would be added for given groups."""
    extractor = _get_gc_extractor(groups)
    if example_texts is None:
        example_texts = ["This is a sample text. It has two sentences."]
    temp = pd.DataFrame({"text": example_texts})
    feats = extractor.extract_features_from_dataframe(temp, text_column="text")
    return [f"gc_{c}" for c in feats.columns.tolist()]


