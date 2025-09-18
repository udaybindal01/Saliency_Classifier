from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import ClusterCentroids
from imblearn.pipeline import Pipeline as ImbPipeline
from tqdm.auto import tqdm

from .data import load_mensa_dataframe
from .cache import maybe_load_cache, save_cache
from .features import add_ttr_features, add_length_structure_features, add_position_overlap_features
from .entity_features import add_entity_character_features
from .readability import add_readability_features
from .genre_features import add_genre_classifier_features, list_genre_feature_columns
from .surprisal import SurprisalComputer
from .srl_features import SrlFeatureExtractor, add_srl_features
from .gpt_synthetic import generate_synthetic_scenes


@dataclass
class TrainConfig:
    split_train: str = "train"
    split_val: str = "validation"
    model_name: str = "gpt2"
    cache_path: Optional[str] = None
    oversample: bool = False
    undersample: bool = False
    random_state: int = 42
    report_features: bool = False
    single_feature_thresholds: bool = False
    print_surprisal: bool = False
    print_surprisal_every: int = 1
    use_allennlp_srl: bool = False
    use_gc: bool = True
    gc_groups: list[str] | None = None
    use_l1: bool = False
    C: float = 1.0
    # Probability thresholding
    tune_threshold: bool = False
    prob_threshold: float | None = None
    threshold_start: float = 0.2
    threshold_end: float = 0.6
    threshold_steps: int = 41
    # Undersampling method
    undersample_method: str = "random"  # "random" or "cluster"
    # GPT synthetic generation
    gpt_synth_n: int = 0
    gpt_synth_examples_file: str | None = None
    gpt_synth_model: str = "gpt-4o-mini"
    gpt_provider: str = "openai"  # or "gemini"
    gpt_target_tokens: int = 200
    gpt_dialogue_ratio_min: float = 0.5
    gpt_ttr_max: float = 0.7
    gpt_flesch_min: float = 75.0
    gpt_flesch_max: float = 90.0
    gpt_fkgl_min: float = 3.0
    gpt_fkgl_max: float = 6.0


def build_features(
    df: pd.DataFrame,
    surprisal: SurprisalComputer | None,
    print_surprisal: bool = False,
    print_surprisal_every: int = 1,
    use_gc: bool = True,
    gc_groups: list[str] | None = None,
) -> pd.DataFrame:
    df = add_ttr_features(df, text_col="scene_text")
    df = add_readability_features(df, text_col="scene_text")
    df = add_length_structure_features(df, text_col="scene_text")
    df = add_position_overlap_features(df)
    df = add_entity_character_features(df, text_col="scene_text")
    # Optionally add Genre_Classifier features (gc_* columns)
    if use_gc:
        df = add_genre_classifier_features(df, text_col="scene_text", groups=gc_groups)
    if surprisal is not None:
        # Compute surprisal features per row
        s_means = []
        s_stds = []
        s_cvs = []
        s_p75s = []
        s_maxs = []
        s_slopes = []
        texts = df["scene_text"].tolist()
        pbar = tqdm(total=len(texts), desc="Surprisal")
        for idx, text in enumerate(texts):
            feats = surprisal.scene_surprisal_features(text)
            s_means.append(feats["surprisal_mean"])
            s_stds.append(feats["surprisal_std"])
            s_cvs.append(feats["surprisal_cv"])
            s_p75s.append(feats.get("surprisal_p75", 0.0))
            s_maxs.append(feats.get("surprisal_max", 0.0))
            s_slopes.append(feats.get("surprisal_slope", 0.0))
            if print_surprisal and (idx % max(1, print_surprisal_every) == 0):
                # update the bar line itself with latest stats
                try:
                    pbar.set_postfix({
                        "mean": f"{feats['surprisal_mean']:.4f}",
                        "std": f"{feats['surprisal_std']:.4f}",
                        "cv": f"{feats['surprisal_cv']:.4f}",
                    })
                except Exception:
                    pass
            pbar.update(1)
        pbar.close()
        df["surprisal_mean"] = s_means
        df["surprisal_std"] = s_stds
        df["surprisal_cv"] = s_cvs
        df["surprisal_p75"] = s_p75s
        df["surprisal_max"] = s_maxs
        df["surprisal_slope"] = s_slopes
    else:
        df["surprisal_mean"] = 0.0
        df["surprisal_std"] = 0.0
        df["surprisal_cv"] = 0.0
        df["surprisal_p75"] = 0.0
        df["surprisal_max"] = 0.0
        df["surprisal_slope"] = 0.0
    return df


def train_and_eval(cfg: TrainConfig) -> None:
    # Try load cached features if provided
    train_df = maybe_load_cache(cfg.cache_path + f"_{cfg.split_train}.parquet") if cfg.cache_path else None
    val_df = maybe_load_cache(cfg.cache_path + f"_{cfg.split_val}.parquet") if cfg.cache_path else None
    if train_df is None:
        train_df = load_mensa_dataframe(cfg.split_train)
    if val_df is None:
        val_df = load_mensa_dataframe(cfg.split_val)

    # Synthetic augmentation removed per request; ignore cfg.gpt_synth_* options

    surprisal = SurprisalComputer(model_name=cfg.model_name) if cfg.model_name else None
    if (cfg.cache_path and maybe_load_cache(cfg.cache_path + f"_{cfg.split_train}.parquet") is None) or ("ttr" not in train_df.columns) or (cfg.gpt_synth_n and cfg.gpt_synth_n > 0):
        train_df = build_features(
            train_df,
            surprisal,
            print_surprisal=cfg.print_surprisal,
            print_surprisal_every=cfg.print_surprisal_every,
            use_gc=cfg.use_gc,
            gc_groups=cfg.gc_groups,
        )
        if cfg.use_allennlp_srl:

            srl_extractor = SrlFeatureExtractor(backend="spacy")
            train_df = add_srl_features(train_df, srl_extractor)
        if cfg.cache_path:
            save_cache(train_df, cfg.cache_path + f"_{cfg.split_train}.parquet")
    if (cfg.cache_path and maybe_load_cache(cfg.cache_path + f"_{cfg.split_val}.parquet") is None) or ("ttr" not in val_df.columns):
        val_df = build_features(val_df, surprisal, print_surprisal=False, print_surprisal_every=1, use_gc=cfg.use_gc, gc_groups=cfg.gc_groups)
        if cfg.use_allennlp_srl:
            srl_extractor = SrlFeatureExtractor(backend="spacy")
            val_df = add_srl_features(val_df, srl_extractor)
        if cfg.cache_path:
            save_cache(val_df, cfg.cache_path + f"_{cfg.split_val}.parquet")

    # Base feature columns
    feature_cols = [
        # core lexical/complexity
        "ttr",
        "flesch_reading_ease",
        "flesch_kincaid_grade",
        # surprisal aggregates
        "surprisal_mean",
        "surprisal_std",
        "surprisal_cv",
        "surprisal_p75",
        "surprisal_max",
        "surprisal_slope",
        # length/structure
        "sentence_count",
        "token_count",
        "avg_sentence_len",
        "var_sentence_len",
        "exclaim_rate",
        "question_rate",
        "uppercase_ratio",
        "dialogue_ratio",
        # position/context
        "scene_index_norm",
        "overlap_prev",
        "overlap_next",
        # entity/character
        "unique_PERSON_count",
        "top_character_mention_rate",
        "pronoun_ratio",
        "name_repetition_rate",
    ]
    # Dynamically append Genre_Classifier feature columns (gc_*) discovered at runtime
    if cfg.use_gc:
        try:
            gc_cols = list_genre_feature_columns(groups=cfg.gc_groups)
        except Exception:
            gc_cols = []
        feature_cols.extend(gc_cols)

    if cfg.use_allennlp_srl:
        feature_cols.extend([
            "srl_predicates",
            "srl_trigger_count",
            "srl_subject_count",
            "srl_object_count",
            "srl_time_count",
            "srl_location_count",
            "srl_unique_triggers",
            "srl_unique_subjects",
            "srl_unique_objects",
            "srl_unique_times",
            "srl_unique_locations",
        ])

    # Replace infinities with NaN so imputer can handle them
    train_df[feature_cols] = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    val_df[feature_cols] = val_df[feature_cols].replace([np.inf, -np.inf], np.nan)

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["label"].values.astype(np.int64)
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["label"].values.astype(np.int64)

    # Choose LR with optional L1
    lr_kwargs = dict(max_iter=200, class_weight=None, random_state=cfg.random_state)
    if cfg.use_l1:
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=cfg.C, **{k: v for k, v in lr_kwargs.items() if k not in {"max_iter", "class_weight", "random_state"}})
        lr.max_iter = 200; lr.class_weight = None; lr.random_state = cfg.random_state
    else:
        lr = LogisticRegression(**lr_kwargs)

    base_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", lr),
    ]

    if cfg.oversample and cfg.undersample:
        pipe: ImbPipeline = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("over", SMOTE(random_state=cfg.random_state)),
            ("under", ClusterCentroids(random_state=cfg.random_state) if cfg.undersample_method == "cluster" else RandomUnderSampler(random_state=cfg.random_state)),
            ("clf", lr),
        ])
    elif cfg.oversample:
        pipe = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("over", SMOTE(random_state=cfg.random_state)),
            ("clf", lr),
        ])
    elif cfg.undersample:
        pipe = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("under", ClusterCentroids(random_state=cfg.random_state) if cfg.undersample_method == "cluster" else RandomUnderSampler(random_state=cfg.random_state)),
            ("clf", lr),
        ])
    else:
        pipe = Pipeline(base_steps)

    pipe.fit(X_train, y_train)

    # Predict with optional probability threshold tuning
    tuned_threshold: float | None = None
    if cfg.prob_threshold is not None or cfg.tune_threshold:
        proba = pipe.predict_proba(X_val)[:, 1]
        if cfg.tune_threshold:
            starts = float(cfg.threshold_start)
            ends = float(cfg.threshold_end)
            steps = int(max(2, cfg.threshold_steps))
            grid = np.linspace(starts, ends, steps)
            best = (0.0, None)
            for thr in grid:
                pred = (proba >= thr).astype(int)
                f1 = f1_score(y_val, pred, average="binary")
                if f1 > best[0]:
                    best = (f1, float(thr))
            tuned_threshold = best[1] if best[1] is not None else 0.5
        used_thr = float(cfg.prob_threshold) if cfg.prob_threshold is not None else float(tuned_threshold)
        y_pred = (pipe.predict_proba(X_val)[:, 1] >= used_thr).astype(int)
    else:
        y_pred = pipe.predict(X_val)
    print("Validation report:")
    print(classification_report(y_val, y_pred, digits=3))
    print({
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "f1_macro": float(f1_score(y_val, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_val, y_pred, average="weighted")),
    })
    if tuned_threshold is not None:
        print({"used_probability_threshold": float(tuned_threshold)})

    # Optional: feature analysis
    if cfg.report_features:
        # Coefficients from the classifier (after scaling)
        clf = pipe.named_steps.get("clf") if hasattr(pipe, "named_steps") else None
        scaler = pipe.named_steps.get("scaler") if hasattr(pipe, "named_steps") else None
        if clf is not None and hasattr(clf, "coef_"):
            coefs = clf.coef_.ravel()
            coef_pairs = list(zip(feature_cols, coefs))
            coef_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
            print("Top coefficients (standardized features):")
            for name, val in coef_pairs[:20]:
                print(f"  {name}: {val:.4f}")

        # Class-wise descriptive stats on validation set (imputed raw features to avoid NaNs)
        stats_df = val_df.copy()
        stats_df[feature_cols] = stats_df[feature_cols].replace([np.inf, -np.inf], np.nan)
        medians = stats_df[feature_cols].median()
        stats_df[feature_cols] = stats_df[feature_cols].fillna(medians)
        val_stats = {}
        for feat in feature_cols:
            vals0 = stats_df.loc[stats_df["label"] == 0, feat].values
            vals1 = stats_df.loc[stats_df["label"] == 1, feat].values
            if len(vals0) and len(vals1):
                val_stats[feat] = {
                    "non_salient_mean": float(np.mean(vals0)),
                    "non_salient_std": float(np.std(vals0)),
                    "salient_mean": float(np.mean(vals1)),
                    "salient_std": float(np.std(vals1)),
                    "non_salient_median": float(np.median(vals0)),
                    "salient_median": float(np.median(vals1)),
                }
        print("Class-wise feature stats (validation):")
        for k, v in val_stats.items():
            print(f"  {k}: {v}")

    if cfg.single_feature_thresholds:
        print("Single-feature threshold search (validation):")
        for feat in feature_cols:
            # use imputed stats_df values to avoid NaNs in quantiles
            x = stats_df[feat].values.astype(np.float32)
            y = y_val
            # Candidate thresholds from quantiles to keep it fast and robust
            qs = np.linspace(0.05, 0.95, 37)
            cands = np.unique(np.quantile(x, qs))
            best = None
            for thr in cands:
                # Two directions: predict 1 if x > thr or if x < thr
                for direction in ("gt", "lt"):
                    if direction == "gt":
                        pred = (x > thr).astype(int)
                    else:
                        pred = (x < thr).astype(int)
                    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
                    score = (f1, p, r)
                    if best is None or f1 > best["f1"]:
                        best = {"thr": float(thr), "dir": direction, "f1": float(f1), "precision": float(p), "recall": float(r)}
            print(f"  {feat}: best_threshold={best['thr']:.6f} direction={best['dir']} f1={best['f1']:.3f} precision={best['precision']:.3f} recall={best['recall']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--undersample", action="store_true")
    parser.add_argument("--lm", type=str, default="gpt2", help="LM for surprisal; empty to disable")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=str, default="", help="Path prefix to cache features (no extension)")
    parser.add_argument("--report_features", action="store_true", help="Print LR coefficients and class-wise feature stats")
    parser.add_argument("--single_feature_thresholds", action="store_true", help="Search per-feature thresholds on validation")
    parser.add_argument("--print_surprisal", action="store_true", help="Print per-scene surprisal stats during feature computation")
    parser.add_argument("--print_surprisal_every", type=int, default=1, help="Print surprisal every N scenes (default: 1)")
    parser.add_argument("--use_allennlp_srl", action="store_true", help="Add AllenNLP SRL-derived features")
    parser.add_argument("--no_gc", action="store_true", help="Disable Genre_Classifier (gc_*) features")
    parser.add_argument("--gc_groups", type=str, default="", help="Comma-separated GC groups to enable (default: all). Examples: dialogue,pronouns,narrative,temporal,readability,punctuation,discourse")
    parser.add_argument("--l1", action="store_true", help="Use L1-regularized Logistic Regression (liblinear)")
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for Logistic Regression")
    # Threshold tuning options
    parser.add_argument("--tune_threshold", action="store_true", help="Sweep probability threshold on validation to maximize class-1 F1")
    parser.add_argument("--prob_threshold", type=float, default=None, help="Use a fixed probability threshold instead of 0.5")
    parser.add_argument("--threshold_start", type=float, default=0.2, help="Threshold sweep start")
    parser.add_argument("--threshold_end", type=float, default=0.6, help="Threshold sweep end")
    parser.add_argument("--threshold_steps", type=int, default=41, help="Number of threshold points in sweep")
    # Undersampling method
    parser.add_argument("--undersample_method", type=str, default="random", choices=["random", "cluster"], help="Undersampling backend: random or cluster (ClusterCentroids)")
    # GPT synthetic generation
    parser.add_argument("--gpt_synth_n", type=int, default=0, help="Number of GPT synthetic salient scenes to generate and add to training")
    parser.add_argument("--gpt_synth_examples_file", type=str, default="", help="Path to examples file (JSONL with scene_text or TXT with --- delimiter); fallback to train positives if empty")
    parser.add_argument("--gpt_synth_model", type=str, default="gpt-4o-mini", help="OpenAI model for synthetic scenes")
    parser.add_argument("--gpt_provider", type=str, default="openai", choices=["openai", "gemini"], help="LLM provider for synthetic scenes")
    parser.add_argument("--gpt_target_tokens", type=int, default=200)
    parser.add_argument("--gpt_dialogue_ratio_min", type=float, default=0.5)
    parser.add_argument("--gpt_ttr_max", type=float, default=0.7)
    parser.add_argument("--gpt_flesch_min", type=float, default=75.0)
    parser.add_argument("--gpt_flesch_max", type=float, default=90.0)
    parser.add_argument("--gpt_fkgl_min", type=float, default=3.0)
    parser.add_argument("--gpt_fkgl_max", type=float, default=6.0)
    args = parser.parse_args()

    cfg = TrainConfig(
        split_train=args.train_split,
        split_val=args.val_split,
        model_name=args.lm if args.lm else "",
        oversample=args.oversample,
        undersample=args.undersample,
        random_state=args.seed,
        cache_path=(args.cache or None),
        report_features=bool(args.report_features),
        single_feature_thresholds=bool(args.single_feature_thresholds),
        print_surprisal=bool(args.print_surprisal),
        print_surprisal_every=int(args.print_surprisal_every),
        use_allennlp_srl=bool(args.use_allennlp_srl),
        use_gc=not bool(args.no_gc),
        gc_groups=[g.strip() for g in args.gc_groups.split(",") if g.strip()] or None,
        use_l1=bool(args.l1),
        C=float(args.C),
        tune_threshold=bool(args.tune_threshold),
        prob_threshold=(float(args.prob_threshold) if args.prob_threshold is not None else None),
        threshold_start=float(args.threshold_start),
        threshold_end=float(args.threshold_end),
        threshold_steps=int(args.threshold_steps),
        undersample_method=str(args.undersample_method),
        gpt_synth_n=int(args.gpt_synth_n),
        gpt_synth_examples_file=(args.gpt_synth_examples_file or None),
        gpt_synth_model=str(args.gpt_synth_model),
        gpt_provider=str(args.gpt_provider),
        gpt_target_tokens=int(args.gpt_target_tokens),
        gpt_dialogue_ratio_min=float(args.gpt_dialogue_ratio_min),
        gpt_ttr_max=float(args.gpt_ttr_max),
        gpt_flesch_min=float(args.gpt_flesch_min),
        gpt_flesch_max=float(args.gpt_flesch_max),
        gpt_fkgl_min=float(args.gpt_fkgl_min),
        gpt_fkgl_max=float(args.gpt_fkgl_max),
    )
    train_and_eval(cfg)


if __name__ == "__main__":
    main()


