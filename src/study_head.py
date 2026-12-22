# %% [markdown]
# # Carbon 0 v10 — evaluation (no retraining)
# Everything about the trained Carbon 0 in one run: its sleep setting, how it talks, and the study against a backprop twin.
# Two questions:
# 1. **Does Carbon 0 learn more than colours?** The same life test (teach in chat, sleep, wipe the chat, ask) on
#    four kinds of facts: colours, names, likes, events.
# 2. **Is a backprop model of the same size any better?** A character-level Transformer twin (~24M parameters,
#    same alphabet, same childhood and school text, trained with AdamW) lives the same life: each night it
#    fine-tunes on what you said, with the same replay of general text. Three ways of sleeping are tried, each
#    with its best learning rate from a sweep, so the twin gets a fair chance.
#
# Inputs: the Carbon 0 dataset notebook and the Carbon 0 v9 training notebook (for `carbon0_base.pt`).
# GPU: T4 is enough (~3–4 h).

# %% [markdown]
# ## 1. Settings

# %%
import os, json, time, math, random, glob, re, copy
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_grad_enabled(False)          # Carbon never uses autograd; the twin switches it on only while it trains
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

QUICK = os.environ.get("CARBON_QUICK") == "1"     # tiny CPU check of the whole notebook
OUT = Path(os.environ.get("CARBON_OUT", "/kaggle/working/study"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

hits = glob.glob("/kaggle/input/**/childhood.txt", recursive=True) + glob.glob(os.environ.get("CARBON_DATA", "/nonexistent") + "/childhood.txt")
assert hits, "Add the Carbon 0 dataset notebook as an input."
DATA = Path(hits[0]).parent
ALPHABET = (DATA / "alphabet.txt").read_text()
INDEX = {c: i for i, c in enumerate(ALPHABET)}

bases = glob.glob("/kaggle/input/**/carbon0_base.pt", recursive=True) + glob.glob(os.environ.get("CARBON_BASE", "/nonexistent"))
assert bases, "Add the Carbon 0 v9 training notebook as an input (its output holds carbon0_base.pt)."
BASE = Path(sorted(bases)[-1])
CL_FILE = BASE.parent / "continual_learning.json"
print("data:", DATA, "| base:", BASE)

# the settings the training run chose for life (top 2 layers + interleaved replay for v9)
CHOSEN = dict(user_layers=2, interleave=0.5)
if CL_FILE.exists():
    res = json.loads(CL_FILE.read_text())
    passing = [k for k, r in res.items() if all(r["pass"].values())]
    print("training run's continual-learning results:", {k: ("PASS" if k in passing else "fail") for k in res})
    if passing and "all layers" in passing[0]:
        CHOSEN = dict(user_layers=0, interleave=0.5)
print("Carbon life settings:", CHOSEN)
