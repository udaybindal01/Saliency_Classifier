Logistic Regression baseline for MENSA scene saliency
=====================================================

This lightweight codebase trains a Logistic Regression classifier on MENSA scene-level data using interpretable linguistic features:

- Type-Token Ratio (TTR)
- TTR without function words (stopwords)
- Readability metrics: Flesch Reading Ease, FKGL, Gunning Fog, SMOG, ARI
- Surprisal statistics from a causal LM: mean, std, coefficient of variation across sentences

Installation
------------

Create an environment and install requirements specific to this baseline:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r lr_saliency/requirements.txt
python -c "import nltk; import ssl; ssl._create_default_https_context = ssl._create_unverified_context; import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

Usage
-----

Train and evaluate on MENSA validation split:

```bash
python -m lr_saliency.train --oversample --lm gpt2 --train_split train --val_split validation
```

Flags:

- `--oversample`: apply SMOTE to the training set
- `--undersample`: apply random undersampling
- `--lm`: causal LM name for surprisal (e.g., `gpt2`, `gpt2-medium`). Empty to disable surprisal features
- `--train_split`, `--val_split`: MENSA splits from Hugging Face

Surprisal with GPT-2
--------------------

This project uses a causal LM to compute sentence-level negative log-likelihoods as a proxy for surprisal. To use GPT-2 for surprisal features:

- CLI examples:

```bash
# Use GPT-2 (small)
python -m lr_saliency.train --lm gpt2 --train_split train --val_split validation

# Use a larger GPT-2 variant
python -m lr_saliency.train --lm gpt2-medium --train_split train --val_split validation

# Disable surprisal features entirely
python -m lr_saliency.train --lm "" --train_split train --val_split validation
```

- Python API (compute surprisal directly):

```python
from lr_saliency.surprisal import SurprisalComputer

sc = SurprisalComputer(model_name="gpt2")  # picks GPU if available

# Negative log-likelihood for a single text
print(sc.text_nll("This is a sample sentence."))

# Scene-level aggregate surprisal features (mean, std, cv, p75, max, slope)
features = sc.scene_surprisal_features("First sentence. Second sentence with a twist.")
print(features)
```

- Direct import (transformers):

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

# ensure pad token to avoid shape issues
if tokenizer.pad_token is None and getattr(tokenizer, "eos_token", None) is not None:
    tokenizer.pad_token = tokenizer.eos_token

model.to(device).eval()

def text_nll(text: str, max_length: int = 512) -> float:
    cleaned = (text or "").strip() or "."
    enc = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    with torch.no_grad():
        loss = model(input_ids, attention_mask=attn, labels=input_ids).loss
    return float(loss.item())

print(text_nll("This is a sample sentence."))
```

Notes:
- Requires `transformers` (already in `lr_saliency/requirements.txt`).
- Automatically uses GPU if available; otherwise falls back to CPU.
- Input is truncated to 512 tokens by default for stability.

Notes
-----

- MENSA is loaded from `rohitsaxena/MENSA` via the `datasets` library.
- Surprisal features compute sentence-level negative log-likelihoods as a proxy for surprisal.
- If GPU is available, it will be used automatically for surprisal computation.

Synthetic salient scenes with GPT-4o (optional)
----------------------------------------------


```



