from __future__ import annotations

from typing import Dict, List

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

from nltk.tokenize import sent_tokenize


class SrlFeatureExtractor:
    def __init__(self, backend: str = "spacy") -> None:
        self.backend = backend
        self.predictor = None
        self.spacy_nlp = None
        if backend == "allennlp":
            try:
                from allennlp.predictors.predictor import Predictor  # type: ignore
                import allennlp_models.tagging  # type: ignore
                self.predictor = Predictor.from_path(
                    "https://storage.googleapis.com/allennlp-public-models/structured-prediction-srl-bert.2020.12.15.tar.gz"
                )
            except Exception:
                self.predictor = None
        elif backend == "spacy":
            try:
                import spacy as _sp
                try:
                    self.spacy_nlp = _sp.load("en_core_web_sm")
                except Exception:
                    self.spacy_nlp = _sp.load("en_core_web_md")
            except Exception:
                self.spacy_nlp = None

    def _parse_roles(self, description: str) -> Dict[str, List[str]]:
        roles: Dict[str, List[str]] = {"trigger": [], "subject": [], "object": [], "time": [], "location": []}
        segments = [seg.strip() for seg in description.strip().split("[") if "]" in seg]
        for seg in segments:
            inner = seg.split("]")[0]
            if ":" not in inner:
                continue
            label, text = inner.split(":", 1)
            label = label.strip()
            text = text.strip()
            if not text:
                continue
            if label == "V":
                roles["trigger"].append(text)
            elif label in {"ARG0"}:
                roles["subject"].append(text)
            elif label in {"ARG1", "ARG2"}:
                roles["object"].append(text)
            elif label.startswith("AM-TMP"):
                roles["time"].append(text)
            elif label.startswith("AM-LOC"):
                roles["location"].append(text)
        return roles

    def scene_features(self, text: str) -> Dict[str, float]:
        if self.backend == "allennlp":
            if self.predictor is None:
                return {k: 0.0 for k in [
                    "srl_predicates","srl_trigger_count","srl_subject_count","srl_object_count",
                    "srl_time_count","srl_location_count","srl_unique_triggers","srl_unique_subjects",
                    "srl_unique_objects","srl_unique_times","srl_unique_locations"
                ]}
            triggers: List[str] = []
            subjects: List[str] = []
            objects: List[str] = []
            times: List[str] = []
            locations: List[str] = []
            num_preds = 0
            for sent in sent_tokenize(text or ""):
                if not sent.strip():
                    continue
                try:
                    out = self.predictor.predict(sentence=sent)
                except Exception:
                    continue
                for v in out.get("verbs", []):
                    num_preds += 1
                    roles = self._parse_roles(v.get("description", ""))
                    triggers.extend(roles["trigger"])
                    subjects.extend(roles["subject"])
                    objects.extend(roles["object"])
                    times.extend(roles["time"])
                    locations.extend(roles["location"])
            return {
                "srl_predicates": float(num_preds),
                "srl_trigger_count": float(len(triggers)),
                "srl_subject_count": float(len(subjects)),
                "srl_object_count": float(len(objects)),
                "srl_time_count": float(len(times)),
                "srl_location_count": float(len(locations)),
                "srl_unique_triggers": float(len({t for t in triggers if t})),
                "srl_unique_subjects": float(len({t for t in subjects if t})),
                "srl_unique_objects": float(len({t for t in objects if t})),
                "srl_unique_times": float(len({t for t in times if t})),
                "srl_unique_locations": float(len({t for t in locations if t})),
            }

        # spaCy heuristic backend
        if self.backend == "spacy" and self.spacy_nlp is not None:
            triggers: List[str] = []
            subjects: List[str] = []
            objects: List[str] = []
            times: List[str] = []
            locations: List[str] = []
            num_preds = 0
            doc = self.spacy_nlp(text or "")
            for sent in doc.sents:
                # collect time/location entities in the sentence
                sent_ents = [e for e in sent.ents]
                times.extend([e.text for e in sent_ents if e.label_ in {"DATE","TIME"}])
                locations.extend([e.text for e in sent_ents if e.label_ in {"GPE","LOC","FAC"}])
                for token in sent:
                    if token.pos_ == "VERB":
                        num_preds += 1
                        triggers.append(token.lemma_ or token.text)
                        # subjects/objects via deps
                        subj = [c.text for c in token.children if c.dep_ in {"nsubj","nsubjpass"}]
                        dobj = [c.text for c in token.children if c.dep_ in {"dobj","obj","attr","oprd"}]
                        pobj = []
                        for c in token.children:
                            if c.dep_ == "prep":
                                pobj.extend([gc.text for gc in c.children if gc.dep_ == "pobj"])
                        subjects.extend(subj)
                        objects.extend(dobj + pobj)
            return {
                "srl_predicates": float(num_preds),
                "srl_trigger_count": float(len(triggers)),
                "srl_subject_count": float(len(subjects)),
                "srl_object_count": float(len(objects)),
                "srl_time_count": float(len(times)),
                "srl_location_count": float(len(locations)),
                "srl_unique_triggers": float(len({t for t in triggers if t})),
                "srl_unique_subjects": float(len({t for t in subjects if t})),
                "srl_unique_objects": float(len({t for t in objects if t})),
                "srl_unique_times": float(len({t for t in times if t})),
                "srl_unique_locations": float(len({t for t in locations if t})),
            }

        # Fallback: unavailable backend
        return {k: 0.0 for k in [
            "srl_predicates","srl_trigger_count","srl_subject_count","srl_object_count",
            "srl_time_count","srl_location_count","srl_unique_triggers","srl_unique_subjects",
            "srl_unique_objects","srl_unique_times","srl_unique_locations"
        ]}

        return {
            "srl_predicates": float(num_preds),
            "srl_trigger_count": float(len(triggers)),
            "srl_subject_count": float(len(subjects)),
            "srl_object_count": float(len(objects)),
            "srl_time_count": float(len(times)),
            "srl_location_count": float(len(locations)),
            "srl_unique_triggers": float(len({t for t in triggers if t})),
            "srl_unique_subjects": float(len({t for t in subjects if t})),
            "srl_unique_objects": float(len({t for t in objects if t})),
            "srl_unique_times": float(len({t for t in times if t})),
            "srl_unique_locations": float(len({t for t in locations if t})),
        }


def add_srl_features(df: pd.DataFrame, extractor: SrlFeatureExtractor) -> pd.DataFrame:
    df = df.copy()
    feats = {
        "srl_predicates": [],
        "srl_trigger_count": [],
        "srl_subject_count": [],
        "srl_object_count": [],
        "srl_time_count": [],
        "srl_location_count": [],
        "srl_unique_triggers": [],
        "srl_unique_subjects": [],
        "srl_unique_objects": [],
        "srl_unique_times": [],
        "srl_unique_locations": [],
    }
    label = "SRL (spaCy)" if extractor.backend == "spacy" else ("SRL (AllenNLP)" if extractor.backend == "allennlp" else "SRL")
    for text in tqdm(df["scene_text"].tolist(), desc=label):
        f = extractor.scene_features(text)
        for k in feats:
            feats[k].append(float(f.get(k, 0.0)))
    for k, vals in feats.items():
        df[k] = vals
    return df


