"""What one night of learning costs on a CPU: Carbon 0 against a Transformer of the same size.

Usage (one model per process, so one model's freed memory cannot hide another's use):
    python night_cost.py carbon ../../huggingface/carbon0_device.pt
    python night_cost.py all        # Transformer, every layer fine-tuned
    python night_cost.py top2       # Transformer, only its top two layers
    python night_cost.py top2-micro # the same updates as top2, one window at a time (gradients added up)

Three numbers for the night, all above what was in use just before it:
  tensor_peak_mb   the most memory held at once in tensors, read from PyTorch's own allocation record
  process_peak_mb  how much the whole process grew, sampled every 2 ms
  night_s          time for the full night
and talk_peak_mb, the tensor memory one spoken turn needs, for comparison.

The Transformer has the size, batch, steps and optimiser of the evaluation notebook. Its weights are random here:
what a night costs does not depend on their values. It says nothing about how well it learns.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

THREADS = 4
MB = 2**20
FACTS = ["a vimbrot is blue.", "my cousin is called zyra.", "i love snoorble.", "on friday i went to vosk."]
SYMBOLS, WIDTH, LAYERS, HEADS, CONTEXT = 49, 576, 6, 8, 256
BATCH, STEPS, LEARNING_RATE = 16, 40, 1e-4
CARBON_DREAMS = 160


class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb, self.pos = nn.Embedding(SYMBOLS, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block(WIDTH, HEADS) for _ in range(LAYERS))
        self.ln, self.head = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, SYMBOLS, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        t = ids.shape[1]
        mask = torch.triu(torch.full((t, t), float("-inf")), 1)
        x = self.emb(ids) + self.pos(torch.arange(t))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln(x))


class TransformerLife:
    """Same nightly fine-tuning as the evaluation notebook: AdamW, 40 steps of 16 windows of 256 symbols."""

    def __init__(self, top: int, micro: int) -> None:
        torch.manual_seed(0)
        self.model, self.micro = Transformer(), micro
        if top:
            trained = [p for b in self.model.blocks[-top:] for p in b.parameters()]
            trained += [*self.model.ln.parameters(), *self.model.head.parameters()]
        else:
            trained = list(self.model.parameters())
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in trained:
            p.requires_grad_(True)
        self.trained = sum(p.numel() for p in trained)
        self.opt = torch.optim.AdamW(trained, lr=LEARNING_RATE, weight_decay=0.0)

    def talk(self) -> None:
        with torch.no_grad():
            self.model(torch.randint(0, SYMBOLS, (1, CONTEXT)))

    def night(self, steps: int) -> None:
        self.model.train()
        for _ in range(steps):
            ids = torch.randint(0, SYMBOLS, (BATCH, CONTEXT + 1))
            self.opt.zero_grad(set_to_none=True)
            for part in ids.split(self.micro):
                logits = self.model(part[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, SYMBOLS), part[:, 1:].reshape(-1))
                (loss * len(part) / BATCH).backward()
                del logits, loss
            self.opt.step()
        self.model.eval()


class CarbonLife:
    def __init__(self, weights: str) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import carbon0_chat as c

        torch.set_grad_enabled(False)
        self.talker = c.Talker(c.load_device(weights), seed=7)
        self.talker.new_user()
        cfg = self.talker.b.cfg
        self.settings = {k: getattr(cfg, k) for k in ("user_layers", "chat_dreams", "dream_batch", "interleave", "night_fade")}
        for fact in FACTS:
            self.talker.turn(fact)

    def talk(self) -> None:
        self.talker.hear("u: it is sunny here.\n", learn=False)

    def night(self, dreams: int) -> None:
        self.talker.b.sleep(dreams)


def tensor_peak_mb(work: Callable[[], None]) -> float:
    """Most tensor memory held at once during `work`, above the start."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        work()
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    if not events:
        raise RuntimeError("the profiler recorded no memory events")
    held = peak = 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        held += e.nbytes()
        peak = max(peak, held)
    return round(peak / MB, 1)


def process_bytes(proc: psutil.Process) -> int:
    info = proc.memory_info()
    return getattr(info, "private", info.rss)      # Windows can trim rss at any time; private bytes it cannot


def timed_night(work: Callable[[], None]) -> dict[str, float]:
    proc = psutil.Process()
    before, peak, running = process_bytes(proc), [0], [True]

    def watch() -> None:
        while running[0]:
            peak[0] = max(peak[0], process_bytes(proc))
            time.sleep(0.002)

    watcher = threading.Thread(target=watch)
    watcher.start()
    start = time.perf_counter()
    work()
    seconds = time.perf_counter() - start
    running[0] = False
    watcher.join()
    return {"night_s": round(seconds, 1), "process_peak_mb": round((peak[0] - before) / MB, 1),
            "process_before_mb": round(before / MB, 1)}


def build(case: str, weights: str | None) -> tuple[object, int, dict]:
    if case == "carbon":
        if not weights:
            raise SystemExit("carbon needs the path to carbon0_device.pt")
        life = CarbonLife(weights)
        return life, CARBON_DREAMS, life.settings
    options = {"all": (0, BATCH), "top2": (2, BATCH), "top2-micro": (2, 1), "all-micro": (0, 1)}
    if case not in options:
        raise SystemExit(f"unknown case {case!r}; choose carbon, {', '.join(options)}")
    life = TransformerLife(*options[case])
    return life, STEPS, {"trained_millions": round(life.trained / 1e6, 2)}


def main() -> None:
    torch.set_num_threads(THREADS)
    case = sys.argv[1] if len(sys.argv) > 1 else ""
    life, steps, settings = build(case, sys.argv[2] if len(sys.argv) > 2 else None)
    life.talk()
    full = timed_night(lambda: life.night(steps))            # first, so nothing is warmed up or reused
    del life                                                 # before the next one loads, to save memory
    fresh = build(case, sys.argv[2] if case == "carbon" else None)[0]
    # 25 dreams covers Carbon's every-20-dreams size check; 3 steps covers AdamW's state, made in the first
    result = {"case": case, **settings, **full, "talk_peak_mb": tensor_peak_mb(fresh.talk),
              "tensor_peak_mb": tensor_peak_mb(lambda: fresh.night(25 if case == "carbon" else 3))}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
