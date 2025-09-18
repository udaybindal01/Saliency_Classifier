from __future__ import annotations

import os
from typing import List, Dict, Any
import time
import re

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import nltk
from .features import type_token_ratio
from .readability import add_readability_features

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


SYSTEM_PROMPT = (
    "You are a screenwriter. Output ONLY screenplay scene text. Use concise, high-tension prose,"
    " with realistic dialogue. Do not include analysis or explanations."
)


FEW_SHOT_HEADER = """Below are a few short salient examples (anonymized). Learn the format, pacing, and tone.
"""


def build_prompt(examples: List[str], constraints: Dict[str, Any]) -> List[Dict[str, str]]:
    shots = []
    for ex in examples:
        shots.append({"role": "user", "content": "Example salient scene:"})
        shots.append({"role": "assistant", "content": ex.strip()})
    instr = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_HEADER},
        *shots,
        {"role": "user", "content": (
            "Write ONE new salient screenplay scene. Constraints: "
            f"tokens≈{constraints.get('target_tokens', 200)}, "
            f"dialogue_ratio≥{constraints.get('dialogue_ratio_min', 0.5)}, "
            f"TTR≤{constraints.get('ttr_max', 0.7)}, "
            f"FRE∈[{constraints.get('flesch_min', 75)},{constraints.get('flesch_max', 90)}], "
            f"FKGL∈[{constraints.get('fkgl_min', 3)},{constraints.get('fkgl_max', 6)}], "
            "sustain tension; keep core names consistent; use screenplay formatting."
        )},
    ]
    return instr


def filter_scene(text: str, constraints: Dict[str, Any]) -> bool:
    # Compute quick checks: TTR + readability
    df = pd.DataFrame({"scene_text": [text]})
    df = add_readability_features(df, text_col="scene_text")
    ttr = type_token_ratio(text, exclude_function_words=False)
    fre = float(df.loc[0, "flesch_reading_ease"])
    fkgl = float(df.loc[0, "flesch_kincaid_grade"])
    if ttr > constraints.get("ttr_max", 0.7):
        return False
    if not (constraints.get("flesch_min", 75) <= fre <= constraints.get("flesch_max", 90)):
        return False
    if not (constraints.get("fkgl_min", 3) <= fkgl <= constraints.get("fkgl_max", 6)):
        return False
    return True


def generate_synthetic_scenes(
    examples: List[str],
    n: int,
    provider: str = "openai",  # "openai" or "gemini"
    model: str = "gpt-4o-mini",
    openai_api_key: str | None = None,
    gemini_api_key: str | None = None,
    constraints: Dict[str, Any] | None = None,
    max_attempts_per_scene: int = 4,
) -> List[str]:
    provider = (provider or "openai").lower()
    client = None
    if provider == "openai":
        from openai import OpenAI
        key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set. Provide openai_api_key or export env var.")
        client = OpenAI(api_key=key)
    elif provider == "gemini":
        import google.generativeai as genai
        key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set. Provide gemini_api_key or export env var.")
        try:
            genai.configure(api_key=key)
            client = genai.GenerativeModel(model)
        except Exception:
            client = None  # will use REST fallback
    else:
        raise ValueError("provider must be 'openai' or 'gemini'")

    constraints = constraints or {}
    out: List[str] = []
    for _ in tqdm(range(n), desc="GPT Synthetic"):
        accepted = None
        for _ in range(max_attempts_per_scene):
            msgs = build_prompt(examples, constraints)
            if provider == "openai":
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=msgs,
                        temperature=0.9,
                        max_tokens=constraints.get("max_tokens", 400),
                    )
                    text = (resp.choices[0].message.content or "").strip()
                except Exception as e:
                    # Rate limit/backoff handling
                    s = str(e)
                    m = re.search(r"Retry-After: (\d+)", s)
                    wait = int(m.group(1)) if m else min(60, 10)
                    time.sleep(wait)
                    continue
            else:  # gemini
                # Gemini accepts a single prompt string; join messages
                prompt = "\n\n".join([
                    (m.get("content") if isinstance(m, dict) else str(m)) for m in msgs
                ])
                try:
                    if client is not None:
                        resp = client.generate_content(prompt)
                        text = (getattr(resp, "text", None) or "").strip()
                    else:
                        import requests
                        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                        headers = {"Content-Type": "application/json", "X-goog-api-key": key}
                        payload = {"contents": [{"parts": [{"text": prompt}]}]}
                        r = requests.post(url, headers=headers, json=payload, timeout=60)
                        if r.status_code == 429:
                            # Backoff per response
                            try:
                                data = r.json()
                                # best-effort find retry seconds
                                m = re.search(r"seconds\s*:\s*(\d+)", str(data))
                                wait = int(m.group(1)) if m else 10
                            except Exception:
                                wait = 10
                            time.sleep(min(wait, 60))
                            continue
                        r.raise_for_status()
                        data = r.json()
                        # Extract text: responses[0].candidates[0].content.parts[*].text
                        text_parts = []
                        for resp in (data.get("candidates") or []):
                            for part in ((resp.get("content") or {}).get("parts") or []):
                                if "text" in part:
                                    text_parts.append(part["text"]) 
                        text = "\n".join(text_parts).strip()
                except Exception as e:
                    s = str(e)
                    # Try to honor suggested retry_delay seconds from error text
                    m = re.search(r"retry_delay\s*\{\s*seconds:\s*(\d+)", s)
                    wait = int(m.group(1)) if m else min(60, 10)
                    time.sleep(wait)
                    continue
            # light cleanup: remove triple fences if any
            if text.startswith("```"):
                text = text.strip("`\n ")
            if filter_scene(text, constraints):
                accepted = text
                break
            # small delay between attempts to reduce rate spikes
            time.sleep(float(constraints.get("sleep_s", 0)))
        if accepted is not None:
            out.append(accepted)
    return out


