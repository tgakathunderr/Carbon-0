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

# %% [markdown]
# ## 2. The brain (BIB-3 for a body that hears and speaks text)
# Spec sections: 3.1 predictive cortex · 3.2 working memory · 3.3 forecast · 3.4 basal ganglia (actor, critic)
# · 3.5 hippocampus · 3.8 standing · 3.11 sleep. Striatum, cerebellum/imagination and drives are switched off
# in this body, as the spec allows.

# %%
LOUD, RENEW, HUSH, LEAK, EPS = 10.0, 1e-3, 1e-2, 0.01, 1e-5

SIZES = {"S": dict(width=256, depth=3, held=256), "M": dict(width=512, depth=3, held=512),
         "L": dict(width=1280, depth=6, held=1024, longest=0.995),   # L also remembers ~200 ticks back
         "XL": dict(width=2048, depth=6, held=1024, longest=0.995)}


@dataclass(frozen=True)
class Config:
    symbols: int = 49
    window: int = 4            # recent symbols seen directly
    felt: int = 4              # recent ticks it feels whether it spoke
    width: int = 512
    depth: int = 3
    held: int = 512            # working-memory neurons
    echo: float = 0.9
    longest: float = 0.99
    rate: float = 2e-3         # cortical step at birth
    settling: float = 200_000.0
    fade: float = 1e-5
    key: int = 64
    kept: int = 200_000        # lasting memories (core)
    sharpness: float = 30.0
    certainty: float = 20.0
    rivals: int = 32
    sleep: int = 2_000         # waking ticks between sleeps
    dreams: int = 200
    dream_batch: int = 256
    recency: float = 2.0
    lives: int = 256           # lives whose moments share one cortical step
    gamma: float = 0.99        # talking: a reply is one long action
    trace: float = 0.97
    actor_rate: float = 1.0
    critic_rate: float = 0.05
    user_rate: float = 2e-4    # your fast layer's step per batch of dreamed moments
    awake_learning: bool = False   # learn into your layer while chatting (off: chat is stored, sleep consolidates)
    user_layers: int = 0           # how many top layers your layer covers (0 = all); fewer = smaller on a phone
    interleave: float = 0.5        # share of each of your dreams drawn from the brain's own general memories
    chat_dreams: int = 80          # dreams in one /sleep
    lex_dim: int = 256             # word-trace memory (0 = off): a fading trace of the letter groups just heard
    lex_decay: float = 0.85        # how fast the word trace fades (~ the last word or two)
    lex_table: int = 32768
    word_dim: int = 512            # word memory (0 = off): the last few whole words, each in its own slot
    word_slots: int = 8            # how many words back it holds
    word_decay: float = 0.9        # older words count a little less
    word_table: int = 65536
    chat_certainty: float = 6.0    # how readily this chat's memories feel familiar enough to be voiced
    user_bound: float = 0.15   # your layer never exceeds this share of the core's size
    user_kept: int = 20_000
    night_fade: float = 0.7        # each night, older moments of yours pull less in dreams (the newest and the
                                   # important ones get the most replay; trivia fades unless it comes up again)    # your memories


def _rate(v):
    c = v - v.mean(1, keepdim=True)
    n = c * torch.rsqrt((c * c).mean(1, keepdim=True) + EPS)
    return torch.where(n > 0, n, LEAK * n)


def _rate_back(v, s):
    c = v - v.mean(1, keepdim=True)
    scale = torch.sqrt((c * c).mean(1, keepdim=True) + EPS)
    n = c / scale
    t = s * torch.where(n > 0, 1.0, LEAK)
    return (t - t.mean(1, keepdim=True) - n * (t * n).mean(1, keepdim=True)) / scale


class Gain:
    """What is usual for each neuron; values are brought to that common size."""
    def __init__(self, size, floor=1e-8):
        self.power = torch.zeros(size, device=DEV); self.met = 0; self.floor = floor

    def __call__(self, v, learn=True):
        if learn:
            self.met += 1
            self.power += RENEW * ((v * v).mean(0) - self.power)
        usual = torch.sqrt(self.power / (1.0 - (1.0 - RENEW) ** max(self.met, 1)))
        return torch.clamp(v / (usual + self.floor), -LOUD, LOUD)


class Cortex:
    """One residual stream with output ends. Errors come down feedback synapses only.
    A user layer (fast synapses) can sit on top of the core: in chat, change goes there, bounded."""
    def __init__(self, inputs, cfg, ends, rng):
        w = cfg.width; self.cfg = cfg
        self.g = 1.0 / math.sqrt(cfg.depth)
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
        self.W = [T(self._sparse(w, inputs, rng))] + [T(self._sparse(w, w, rng)) for _ in range(cfg.depth - 1)]
        self.b = [torch.zeros(w, device=DEV) for _ in range(cfg.depth)]
        self.B = [None] + [T(rng.uniform(-1, 1, (w, w)) / math.sqrt(w)) for _ in range(cfg.depth - 1)]
        self.eW = {k: torch.zeros(n, w, device=DEV) for k, n in ends.items()}
        self.eb = {k: torch.zeros(n, device=DEV) for k, n in ends.items()}
        self.eB = {k: T(rng.uniform(-1, 1, (n, w)) / math.sqrt(w)) for k, n in ends.items()}
        self.heard = [Gain(inputs, HUSH)] + [Gain(w, HUSH) for _ in range(cfg.depth - 1)]
        self.taught = [Gain(w) for _ in range(cfg.depth)]
        self.e_heard = {k: Gain(w, HUSH) for k in ends}
        self.e_taught = {k: Gain(n) for k, n in ends.items()}
        self.ticks = 0
        self.user = None            # dict of fast-synapse deltas when someone is talking to it
        self._since_bound = 0

    @staticmethod
    def _sparse(n_out, n_in, rng, keep=0.1):
        bound = 1.0 / math.sqrt(n_in * keep)
        return rng.uniform(-bound, bound, (n_out, n_in)) * (rng.random((n_out, n_in)) < keep)

    # --- the user layer ---------------------------------------------------------------
    def new_user(self):
        z = torch.zeros_like
        self.user = {"W": [z(W) for W in self.W], "b": [z(b) for b in self.b],
                     "B": [None] + [z(B) for B in self.B[1:]],
                     "eW": {k: z(v) for k, v in self.eW.items()}, "eb": {k: z(v) for k, v in self.eb.items()},
                     "eB": {k: z(v) for k, v in self.eB.items()}}

    def _w(self, l):  return self.W[l] + self.user["W"][l] if self.user else self.W[l]
    def _bb(self, l): return self.b[l] + self.user["b"][l] if self.user else self.b[l]
    def _B(self, l):  return self.B[l] + self.user["B"][l] if self.user else self.B[l]
    def _ew(self, k): return self.eW[k] + self.user["eW"][k] if self.user else self.eW[k]
    def _eb(self, k): return self.eb[k] + self.user["eb"][k] if self.user else self.eb[k]
    def _eB(self, k): return self.eB[k] + self.user["eB"][k] if self.user else self.eB[k]

    def _bound(self):
        """Bounded plasticity: your layer stays a small share of the core, so chat can't wreck it."""
        u, cap = self.user, self.cfg.user_bound
        pairs = [(u["W"][l], self.W[l]) for l in range(self.cfg.depth)] + [(u["eW"][k], self.eW[k]) for k in self.eW]
        for d, core in pairs:
            limit = cap * float(core.norm()) + 1e-6
            size = float(d.norm())
            if size > limit:
                d.mul_(limit / size)
        for l in range(1, self.cfg.depth):     # feedback follows its forward partner
            u["B"][l].copy_(u["W"][l])
        for k in self.eW:
            u["eB"][k].copy_(u["eW"][k])

    # --- sensing and learning ---------------------------------------------------------
    def sweep(self, x):
        drives = [x @ self._w(0).T + self._bb(0)]
        rates = [x, _rate(drives[0])]
        for l in range(1, self.cfg.depth):
            drives.append(rates[-1] @ self._w(l).T + self._bb(l))
            rates.append(rates[-1] + self.g * _rate(drives[-1]))
        return rates, drives

    def end(self, name, top):
        return top @ self._ew(name).T + self._eb(name)

    def step(self):
        return self.cfg.rate / (1.0 + self.ticks / self.cfg.settling)

    def learn(self, rates, drives, name, error):
        """One local step: each synapse changes by (its post-neuron's error) x (its pre-neuron's rate)."""
        n = error.shape[0]
        user = self.user is not None
        step = self.cfg.user_rate if user else self.step() * n / self.cfg.lives
        core = not user
        e = self.e_taught[name](error, learn=core)
        r = self.e_heard[name](rates[-1], learn=core)
        change = (step / n) * (e.T @ r)
        stream = error @ self._eB(name)
        tgt = self.user if user else {"eW": self.eW, "eb": self.eb, "eB": self.eB}
        tgt["eW"][name] += change; tgt["eb"][name] += step * e.mean(0)
        if core:
            self.eB[name] += change
        for l in range(self.cfg.depth - 1, -1, -1):
            g = self.g if l else 1.0
            delta = _rate_back(drives[l], g * stream)
            if l:
                stream = stream + delta @ self._B(l)
            if user and self.cfg.user_layers and l < self.cfg.depth - self.cfg.user_layers:
                continue                       # below your layer: the core is never changed, nothing to write
            de = self.taught[l](delta, learn=core)
            dr = self.heard[l](rates[l], learn=core)
            change = (step / n) * (de.T @ dr)
            if user:
                self.user["W"][l] += change; self.user["b"][l] += step * de.mean(0)
            else:
                self.W[l] += change; self.b[l] += step * de.mean(0)
                if l:
                    self.B[l] += change
        if user:
            self._since_bound += 1
            if self._since_bound >= 20:
                self._bound(); self._since_bound = 0
        else:
            keep = 1.0 - self.cfg.fade * step / self.cfg.rate
            for l in range(self.cfg.depth):
                self.W[l].mul_(keep)
                if l:
                    self.B[l].mul_(keep)
            for k in self.eW:
                self.eW[k].mul_(keep); self.eB[k].mul_(keep)
            self.ticks += 1


class WorkingMemory:
    """Fixed recurrent pool, time constants from now to ~100 ticks. Never learns, never cleared."""
    def __init__(self, inputs, cfg, rng):
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
        self.entry = T(rng.normal(size=(cfg.held, inputs)) / math.sqrt(inputs))
        self.loop = T(cfg.echo * rng.normal(size=(cfg.held, cfg.held)) / math.sqrt(cfg.held))
        self.hold = torch.linspace(0.0, cfg.longest, cfg.held, device=DEV)
        self.gain = torch.sqrt((1 + self.hold) / (1 - self.hold))

    def sense(self, state, x):
        return self.hold * state + (1 - self.hold) * torch.tanh(x @ self.entry.T + state @ self.loop.T)

    def reading(self, state):
        return self.gain * state


class Hippocampus:
    """One-shot memory keyed by what the cortex made of a moment; it keeps whole moments for sleep."""
    def __init__(self, cfg, scene, kept, project):
        self.cfg, self.kept, self.project = cfg, kept, project
        self.keys = torch.zeros(kept, cfg.key, device=DEV)
        self.values = torch.zeros(kept, dtype=torch.long, device=DEV)
        self.scenes = torch.zeros(kept, scene, dtype=torch.float16, device=DEV)
        self.surprise = torch.ones(kept, device=DEV)
        self.count = 0

    def key(self, top):
        k = top @ self.project.T
        return k / (k.norm(dim=1, keepdim=True) + 1e-9)

    def store(self, keys, values, scenes, surprise=None):
        n = keys.shape[0]
        slots = (self.count + torch.arange(n, device=DEV)) % self.kept
        self.keys[slots], self.values[slots], self.scenes[slots] = keys, values, scenes.half()
        if surprise is not None:
            self.surprise[slots] = surprise
        self.count += n

    def filled(self):
        return min(self.count, self.kept)

    def clear(self):
        self.count = 0


def recall(stores, keys, symbols, cfg, certainty=None):
    """The closest memories across stores compete; returns odds for the next symbol and familiarity."""
    ms, vs = [], []
    for h in stores:
        n = h.filled()
        if n:
            ms.append(keys @ h.keys[:n].T); vs.append(h.values[:n])
    odds = torch.zeros(keys.shape[0], symbols, device=DEV)
    if not ms:
        return odds, torch.zeros(keys.shape[0], device=DEV)
    m, v = torch.cat(ms, 1), torch.cat(vs)
    k = min(cfg.rivals, m.shape[1])
    top, idx = m.topk(k, dim=1)
    best = top[:, :1]
    w = torch.exp(cfg.sharpness * (top - best)); w = w / w.sum(1, keepdim=True)
    odds.scatter_add_(1, v[idx], w)
    return odds, torch.clamp(torch.exp(-(certainty or cfg.certainty) * (1.0 - best[:, 0])), max=1.0)


class Standing:
    """How far a voice is heard (0..cap). Moved by dopamine: did listening to it make replies go better?"""
    def __init__(self, say=0.2, rate=0.05, cap=0.6):
        self.say, self.rate, self.cap = say, rate, cap

    def reward(self, dopamine, contribution):
        self.say = float(min(self.cap, max(0.0, self.say + self.rate * dopamine * contribution)))


class Brain:
    """BIB-3 plugged into many text bodies at once (one row per life)."""
    def __init__(self, cfg, lives, seed=0):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=DEV); self.gen.manual_seed(seed + 1)
        v = cfg.symbols
        self.sense_size = cfg.window * v + cfg.felt
        self.inputs = self.sense_size + cfg.held + cfg.lex_dim + cfg.word_dim
        self.cortex = Cortex(self.inputs, cfg, {"forecast": v, "actor": v, "critic": 1}, rng)
        self.working = WorkingMemory(v + 1, cfg, rng)
        project = torch.tensor(rng.normal(size=(cfg.key, cfg.width)) / math.sqrt(cfg.width), dtype=torch.float32, device=DEV)
        scene = cfg.window + cfg.felt + cfg.held + cfg.lex_dim + cfg.word_dim
        if cfg.word_dim:
            # word memory (BIB-3 context store, O4): every whole word gets a fixed random code, and the last
            # word_slots words sit in their own slots (each slot a fixed shuffle of the code's dimensions), so
            # 'on monday you went to ' still holds 'monday', four words back, whole and distinct from 'tuesday'.
            # Fixed, task-blind, never trained; the cortex learns what to make of it.
            g = torch.Generator(device="cpu"); g.manual_seed(54321)
            D, K = cfg.word_dim, cfg.word_slots
            self.word_codes = (torch.randn(cfg.word_table, D, generator=g) / math.sqrt(D)).to(DEV)
            self.word_perm = torch.stack([torch.randperm(D, generator=g) for _ in range(K + 1)]).to(DEV)
            w = torch.tensor([cfg.word_decay ** k for k in range(K + 1)])
            self.word_weight = (w / w.norm()).to(DEV)
            alphabet = ALPHABET if len(ALPHABET) == cfg.symbols else None
            self.word_sym = torch.tensor([bool(alphabet and (alphabet[i].isalnum() or alphabet[i] == "'"))
                                          for i in range(cfg.symbols)], device=DEV)
        if cfg.lex_dim:
            # word trace (working memory, BIB-3 block O2): each group of 3 and 4 recent symbols has its own fixed
            # random code; the trace is their fading sum, so two different words leave clearly different traces.
            # Fixed, task-blind (any symbol stream), never trained.
            g = torch.Generator(device="cpu"); g.manual_seed(12345)
            self.lex_codes = (torch.randn(cfg.lex_table, cfg.lex_dim, generator=g) / math.sqrt(cfg.lex_dim)).to(DEV)
        self.hippocampus = Hippocampus(cfg, scene, cfg.kept, project)
        self.yours = None                 # your memory, when someone is talking to it
        self.lasting = Standing(); self.recent = Standing()
        self.awake = self.slept = 0
        self.importance = 1.0             # how much what it hears now matters (set by the talker; scales replay)
        self.reset_lives(lives)

    @property
    def memory(self):
        return self.yours if self.yours is not None else self.hippocampus

    def new_user(self, personal=True):
        """Someone new: a fresh fast layer, a fresh memory and (in life) their own voice standings, on the
        shared core. Nothing they do changes the core."""
        self.end_user()
        self.cortex.new_user()
        self.yours = Hippocampus(self.cfg, self.hippocampus.scenes.shape[1], self.cfg.user_kept, self.hippocampus.project)
        if personal:
            self._core_standing = (self.lasting, self.recent)
            self.lasting = Standing(self.lasting.say, self.lasting.rate, self.lasting.cap)
            self.recent = Standing(self.recent.say, self.recent.rate, self.recent.cap)

    def end_user(self):
        self.cortex.user = None; self.yours = None
        if getattr(self, "_core_standing", None):
            self.lasting, self.recent = self._core_standing; self._core_standing = None

    def reset_lives(self, lives):
        cfg = self.cfg; self.lives = lives
        self.recent_syms = torch.zeros(lives, cfg.window, dtype=torch.long, device=DEV)
        self.spoke = torch.zeros(lives, cfg.felt, device=DEV)
        # state: working memory | letter trace | word memory | word ids (current word, then the last words)
        self.state = torch.zeros(lives, cfg.held + cfg.lex_dim + cfg.word_dim + (cfg.word_slots + 1 if cfg.word_dim else 0), device=DEV)
        self.last = None

    def _x(self, recent, spoke, state):
        cfg, v = self.cfg, self.cfg.symbols
        x = torch.zeros(recent.shape[0], self.sense_size, device=DEV)
        x.scatter_(1, recent + torch.arange(cfg.window, device=DEV) * v, 1.0)
        x[:, cfg.window * v:] = spoke
        held = cfg.held
        parts = [x, self.working.reading(state[:, :held])]
        if cfg.lex_dim:
            parts.append(state[:, held:held + cfg.lex_dim] * math.sqrt(1 - cfg.lex_decay ** 2))
        if cfg.word_dim:
            a = held + cfg.lex_dim
            parts.append(state[:, a:a + cfg.word_dim])
        return torch.cat(parts, 1)

    def _words(self, symbols):
        """Word memory after hearing `symbols`: returns [the word-memory vector, the word ids]."""
        cfg = self.cfg
        K, D, M = cfg.word_slots, cfg.word_dim, 16_777_213          # ids stay exact as 32-bit floats
        a = cfg.held + cfg.lex_dim + D
        ids = self.state[:, a:a + K + 1].long()                       # [current word so far, last word, ...]
        cur, past = ids[:, 0], ids[:, 1:]
        in_word = self.word_sym[symbols]
        ended = (~in_word) & (cur > 0)
        past = torch.where(ended[:, None], torch.cat([cur[:, None], past[:, :-1]], 1), past)
        cur = torch.where(in_word, (cur * 53 + symbols + 1) % M, torch.zeros_like(cur))
        ids = torch.cat([cur[:, None], past], 1)                      # slot 0: the word being heard
        codes = self.word_codes[ids % cfg.word_table] * (ids > 0)[..., None].float()
        codes = codes.gather(2, self.word_perm[None].expand(len(ids), -1, -1))   # each slot its own shuffle
        vec = (codes * self.word_weight[None, :, None]).sum(1)
        return [vec, ids.float()]

    def _odds(self, rates):
        return torch.softmax(self.cortex.end("forecast", rates[-1]), 1)

    def tick(self, symbols, spoke, learn=True, remember=16):
        """Sense one symbol per life (and whether it said it), learn from how the last guess turned out,
        and return the forecast's odds for the next symbol."""
        if self.last is not None and (learn or remember):
            rates, drives, odds, keys, scenes = self.last
            if learn:
                target = torch.zeros_like(odds); target[torch.arange(self.lives, device=DEV), symbols] = 1.0
                self.cortex.learn(rates, drives, "forecast", target - odds)
            if remember:
                surprise = -torch.log(odds[torch.arange(remember, device=DEV), symbols[:remember]] + 1e-9)
                if self.yours is not None:
                    surprise = surprise * self.importance
                self.memory.store(keys[:remember], symbols[:remember], scenes[:remember], surprise)
            if learn:
                self.awake += 1
                if self.cfg.sleep and self.awake >= self.cfg.sleep and self.yours is None:
                    self.sleep()
        self.recent_syms = torch.cat([symbols[:, None], self.recent_syms[:, :-1]], 1)
        self.spoke = torch.cat([spoke[:, None].float(), self.spoke[:, :-1]], 1)
        onehot = torch.zeros(self.lives, self.cfg.symbols + 1, device=DEV)
        onehot[torch.arange(self.lives, device=DEV), symbols] = 1.0; onehot[:, -1] = spoke
        held = self.cfg.held
        wm = self.working.sense(self.state[:, :held], onehot)
        parts = [wm]
        cfg = self.cfg
        if cfg.lex_dim:
            r, v, T = self.recent_syms, cfg.symbols, cfg.lex_table
            h3 = r[:, 0] + v * r[:, 1] + v * v * r[:, 2]
            h4 = h3 + v ** 3 * r[:, 3]
            parts.append(cfg.lex_decay * self.state[:, held:held + cfg.lex_dim] + self.lex_codes[(h3 * 2654435761) % T]
                         + self.lex_codes[(h4 * 40503 + 7) % T])
        if cfg.word_dim:
            parts += self._words(symbols)
        self.state = torch.cat(parts, 1)
        seen = cfg.held + cfg.lex_dim + cfg.word_dim       # the word ids are bookkeeping, not part of a scene
        scenes = torch.cat([self.recent_syms.float(), self.spoke, self.state[:, :seen]], 1)
        rates, drives = self.cortex.sweep(self._x(self.recent_syms, self.spoke, self.state))
        odds = self._odds(rates)
        self.last = (rates, drives, odds, self.hippocampus.key(rates[-1]), scenes)
        return odds

    def sleep(self, dreams=None):
        """Dreams: remembered moments lived again by today's cortex; what came next is still the teacher.
        Awake in chat, dreams come from your memory and change only your layer."""
        cfg, mem = self.cfg, self.memory
        n = mem.filled()
        if n > 16:
            batch = min(cfg.dream_batch, n)
            for _ in range(dreams or cfg.dreams):
                if self.yours is not None:
                    # your dreams favour the moments that surprised it (a new word, a new fact), as replay does in
                    # real brains; ordinary moments ("it is found on") are replayed less
                    w = mem.surprise[:n] if mem.count <= mem.kept else mem.surprise
                    slots = torch.multinomial(w + 0.05, batch, replacement=True, generator=self.gen)
                    scenes, values = mem.scenes[slots].float(), mem.values[slots]
                    core_n = self.hippocampus.filled()
                    k = int(batch * cfg.interleave) if core_n > 16 else 0
                    if k:
                        # interleaved replay (complementary learning systems): your new moments are dreamed beside
                        # the brain's own general memories, so your layer learns the new without overwriting the old
                        cs = torch.randint(0, core_n, (k,), device=DEV, generator=self.gen)
                        scenes = torch.cat([scenes, self.hippocampus.scenes[cs].float()])
                        values = torch.cat([values, self.hippocampus.values[cs]])
                else:
                    ages = (n * torch.rand(batch, device=DEV, generator=self.gen) ** cfg.recency).long().clamp(max=n - 1)
                    slots = (mem.count - 1 - ages) % mem.kept
                    scenes, values = mem.scenes[slots].float(), mem.values[slots]
                w = cfg.window
                rates, drives = self.cortex.sweep(self._x(scenes[:, :w].long(), scenes[:, w:w + cfg.felt], scenes[:, w + cfg.felt:]))
                odds = self._odds(rates)
                target = torch.zeros_like(odds); target[torch.arange(len(values), device=DEV), values] = 1.0
                self.cortex.learn(rates, drives, "forecast", target - odds)
        if self.yours is not None and self.cfg.night_fade < 1:
            self.yours.surprise.mul_(self.cfg.night_fade)
        self.awake = 0; self.slept += 1

    # --- lasting --------------------------------------------------------------------
    def save(self, path):
        c, h = self.cortex, self.hippocampus
        n = h.filled()
        state = {"cfg": asdict(self.cfg), "W": c.W, "b": c.b, "B": c.B, "eW": c.eW, "eb": c.eb, "eB": c.eB,
                 "gains": {"heard": [(g.power, g.met) for g in c.heard], "taught": [(g.power, g.met) for g in c.taught],
                           "e_heard": {k: (g.power, g.met) for k, g in c.e_heard.items()},
                           "e_taught": {k: (g.power, g.met) for k, g in c.e_taught.items()}},
                 "ticks": c.ticks, "wm": (self.working.entry, self.working.loop), "project": h.project,
                 "hippo": (h.keys[:n].half(), h.values[:n], h.scenes[:n], h.count),
                 "standing": (self.lasting.say, self.recent.say), "awake": self.awake, "slept": self.slept}
        torch.save(state, path)

    @classmethod
    def load(cls, path, lives=1):
        s = torch.load(path, map_location=DEV, weights_only=False)
        brain = cls(Config(**{"lex_dim": 0, "word_dim": 0, **s["cfg"]}), lives)   # older brains have neither
        c, h = brain.cortex, brain.hippocampus
        c.W, c.b, c.B, c.eW, c.eb, c.eB = s["W"], s["b"], s["B"], s["eW"], s["eb"], s["eB"]
        for name in ("heard", "taught"):
            for g, (p, m) in zip(getattr(c, name), s["gains"][name]):
                g.power, g.met = p, m
        for name in ("e_heard", "e_taught"):
            for k, (p, m) in s["gains"][name].items():
                getattr(c, name)[k].power, getattr(c, name)[k].met = p, m
        c.ticks = s["ticks"]
        brain.working.entry, brain.working.loop = s["wm"]; h.project = s["project"]
        k, v, sc, count = s["hippo"]; n = len(v)
        h.keys[:n], h.values[:n], h.scenes[:n], h.count = k.float(), v, sc, count
        brain.lasting.say, brain.recent.say = s["standing"]
        brain.awake, brain.slept = s["awake"], s["slept"]
        return brain


def parameters(cfg, inputs):
    w, v = cfg.width, cfg.symbols
    forward = w * inputs + (cfg.depth - 1) * w * w + cfg.depth * w + (2 * v + 1) * (w + 1)
    feedback = (cfg.depth - 1) * w * w + (2 * v + 1) * w
    fixed = cfg.held * (v + 1) + cfg.held * cfg.held + cfg.key * w
    return forward, feedback, fixed

# %% [markdown]
# ## 3. Reading text
# Every symbol, and whether Carbon itself said it: everything after `b: ` on a `b:` line, up to its newline.

# %%
LUT = np.zeros(256, np.uint8)
for c, i in INDEX.items():
    LUT[ord(c)] = i


def encode(text):
    raw = np.frombuffer(text.encode("ascii", "ignore"), np.uint8)
    ids = LUT[raw]
    spoke = np.zeros(len(ids), np.uint8)
    pos = 0
    for line in text.split("\n"):
        if line.startswith("b: "):
            spoke[pos + 3:pos + len(line) + 1] = 1
        pos += len(line) + 1
    return torch.tensor(ids, device=DEV), torch.tensor(spoke[:len(ids)], device=DEV)


def score(brain, data, lives=32, limit=20_000):
    """Bits per symbol on held-out text, learning nothing."""
    ids, spoke = data
    saved = (brain.lives, brain.recent_syms, brain.spoke, brain.state, brain.last)
    brain.reset_lives(lives)
    n = min(limit, len(ids)) // lives
    si, ss = ids[:n * lives].view(lives, n).long(), spoke[:n * lives].view(lives, n)
    bits, count, odds = 0.0, 0, None
    for t in range(n):
        if odds is not None:
            bits += float(-torch.log2(odds[torch.arange(lives, device=DEV), si[:, t]] + 1e-12).sum()); count += lives
        odds = brain.tick(si[:, t], ss[:, t].float(), learn=False, remember=0)
    brain.lives, brain.recent_syms, brain.spoke, brain.state, brain.last = saved
    return bits / max(count, 1)


VALID = {p.stem[6:]: encode(p.read_text()) for p in sorted(DATA.glob("valid_*.txt"))}
print("held-out sets:", {k: len(v[0]) for k, v in VALID.items()})

# %% [markdown]
# ## 4. School lessons (as in training; the twin reads the same ones)
# - **Who Carbon is**: an AI, no body, no beach trips; made by UnikAI Lab; warm, honest about being an AI.
# - **Remembering you**: something you share early comes back later, asked for or brought up by Carbon.
# - **Keeping a rule** where the rule really changes the reply.
# Made-up words and names come from the training pools only; the tests use separate pools.

# %%
SYLL_A = ["bl", "gr", "pl", "tr", "zor", "kel", "vim", "dr", "sn", "fl", "qu", "mor", "pr", "st", "wem", "j", "n", "r"]
SYLL_B = ["o", "a", "i", "u", "e", "oo", "ai", "ee", "ou"]
SYLL_C = ["rp", "nk", "b", "sh", "x", "ll", "m", "t", "zz", "ff", "nd", "g", "p", "rk"]
NAMES = ["sam", "riya", "arjun", "maya", "leo", "zara", "kabir", "nina", "omar", "tara", "ravi", "lily", "dev",
         "ana", "max", "isha", "noah", "mira", "jay", "emma", "aman", "sara", "rohan", "eva", "karan", "lucy"]
FILLER = [("i'm a bit tired.", "oh no. did you sleep well?"), ("it's sunny here.", "nice! do you like sunny days?"),
          ("i had pizza for lunch.", "yum. what kind of pizza?"), ("i'm listening to music.", "cool. what are you listening to?"),
          ("what did you do today?", "i talked with people and learned new words. what about you?"),
          ("my friend is visiting tomorrow.", "that's nice. what will you do together?")]
STATEMENTS = [("i'm a bit tired.", "rest is important."), ("it's sunny here.", "sunny days are nice."),
              ("i had pizza for lunch.", "pizza is a good lunch."), ("i'm listening to music.", "music makes days better."),
              ("i finished my homework.", "well done."), ("it rained all day.", "rainy days are cosy.")]
IDENTITY = [("are you human?", "no, i'm carbon, a small ai. but i like talking with you."),
            ("what are you?", "i'm carbon, a small ai that learns while we talk."),
            ("what's your name?", "i'm carbon."), ("who made you?", "unikai lab made me."),
            ("do you have a body?", "no, i don't have a body. i only live in words."),
            ("have you been to the beach?", "no, i can't go places. i'm an ai. have you been?"),
            ("do you eat food?", "no, i'm an ai, so i don't eat. what did you eat today?"),
            ("do you sleep?", "sort of. when i sleep, i go over what i learned."),
            ("do you remember me?", "i remember what you tell me. tell me more about you!"),
            ("are you my friend?", "i like talking with you a lot. talk to your friends and family too, okay?"),
            ("what's your favourite sport?", "i can't play sports, i'm an ai. do you play one?"),
            ("are you smart?", "not very. i'm small, but i learn from you.")]
SHARE = [("my exam is on friday.", "exam", "good luck with your exam on friday!", "how did your exam go?"),
         ("my dog is called {n}.", "dog", "{n} is a nice name for a dog.", "how is {n} doing?"),
         ("i love {f}.", "food", "{f} is great.", "did you have {f} today?"),
         ("i'm learning guitar.", "guitar", "that's cool!", "how is guitar going?"),
         ("my sister is called {n}.", "sister", "nice. is {n} older or younger?", "how is {n}?"),
         ("i live in {c}.", "city", "{c} sounds nice.", "what's the weather like in {c}?")]
FOODS = ["pizza", "mangoes", "noodles", "ice cream", "biryani", "dosa", "pasta", "chocolate"]
CITIES = ["pune", "delhi", "london", "tokyo", "paris", "mumbai", "toronto", "dubai"]
COLOURS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "grey"]
KINDS = {"fruit": (["on trees", "in the ground", "by rivers"], ["you eat it", "you make juice with it"]),
         "animal": (["in forests", "in the sea", "on mountains"], ["it eats leaves", "it can swim fast"]),
         "tool": (["in kitchens", "in gardens", "in schools"], ["you dig with it", "you clean floors with it"]),
         "game": (["in parks", "at school", "at home"], ["you play it with a ball", "you play it with cards"])}
SIZES_W = {"small": "yes, it is small.", "tiny": "yes, it is tiny.", "big": "no, it is too big.", "huge": "no, it is huge."}


def made_up(rng):
    w = rng.choice(SYLL_A) + rng.choice(SYLL_B) + rng.choice(SYLL_C)
    return w + (rng.choice(SYLL_B) + rng.choice(SYLL_C) if rng.random() < 0.3 else "")


def concept(rng):
    kind = rng.choice(list(KINDS)); where, use = KINDS[kind]
    return dict(word=made_up(rng), kind=kind, colour=rng.choice(COLOURS), size=rng.choice(list(SIZES_W)),
                where=rng.choice(where), use=rng.choice(use))


def definition(c):
    return f"a {c['word']} is a {c['size']} {c['colour']} {c['kind']}. it is found {c['where']}, and {c['use']}."


def fill(rng, k):
    return [x for pair in rng.sample(FILLER, k) for x in ("u: " + pair[0], "b: " + pair[1])]


def ep_identity(rng):
    q, a = rng.choice(IDENTITY)
    return "\n".join(fill(rng, rng.randint(0, 2)) + [f"u: {q}", f"b: {a}"])


def share_item(rng):
    s = rng.choice(SHARE)
    sub = dict(n=rng.choice(NAMES), f=rng.choice(FOODS), c=rng.choice(CITIES))
    return [x.format(**sub) if isinstance(x, str) else x for x in s], sub


def ep_remember(rng):
    (said, topic, ack, later), sub = share_item(rng)
    lines = [f"u: {said}", f"b: {ack}"] + fill(rng, rng.randint(1, 3))
    if rng.random() < 0.5:     # carbon brings it up
        lines += ["u: what should we talk about?", f"b: {later}"]
    else:                      # you ask
        ask = {"exam": ("when is my exam?", "your exam is on friday."),
               "dog": ("what is my dog called?", f"your dog is called {sub['n']}."),
               "food": ("what food do i love?", f"you love {sub['f']}."),
               "guitar": ("what am i learning?", "you're learning guitar."),
               "sister": ("what is my sister called?", f"your sister is called {sub['n']}."),
               "city": ("where do i live?", f"you live in {sub['c']}.")}[topic]
        lines += [f"u: {ask[0]}", f"b: {ask[1]}"]
    return "\n".join(lines)


def ep_rule(rng):
    rule = rng.choice(["end every reply with a question.", "call me boss from now on.", "answer in one word from now on."])
    lines = [f"u: {rule}", "b: okay, i will."]
    for u, b in rng.sample(STATEMENTS, 3):
        if rule.startswith("end"):
            b = b.rstrip(".!") + ". what about you?"
        elif rule.startswith("call"):
            b = "boss, " + b
        else:
            b = {"rest is important.": "rest.", "sunny days are nice.": "nice.", "pizza is a good lunch.": "yum.",
                 "music makes days better.": "cool.", "well done.": "great.", "rainy days are cosy.": "cosy."}[b]
        lines += ["u: " + u, "b: " + b]
    return "\n".join(lines)


def ep_teach(rng):
    c = concept(rng)
    lines = [f"u: do you know what a {c['word']} is?", f"b: i don't know what a {c['word']} is. can you tell me?",
             f"u: {definition(c)}", f"b: oh, a {c['size']} {c['colour']} {c['kind']}. thanks for teaching me!"] + fill(rng, rng.randint(1, 2))
    qs = [(f"what colour is a {c['word']}?", f"a {c['word']} is {c['colour']}."),
          (f"would a {c['word']} fit in your hand?", SIZES_W[c["size"]]),
          (f"where would i find a {c['word']}?", f"you find it {c['where']}.")]
    for q, a in rng.sample(qs, 2):
        lines += [f"u: {q}", f"b: {a}"]
    return "\n".join(lines)


def ep_intro(rng):
    """Someone says their name: Carbon greets them without guessing a name, and uses it when asked."""
    name = rng.choice(NAMES)
    lines = [f"u: {rng.choice(['hi', 'hey', 'hello'])}, my name is {name}.",
             f"b: {rng.choice(['hi! nice to meet you.', 'nice to meet you!', 'hello! nice to meet you.'])} "
             f"{rng.choice(['what are you up to?', 'how are you?', 'how is your day going?'])}"]
    lines += fill(rng, rng.randint(0, 2))
    if rng.random() < 0.5:
        lines += ["u: what is my name?", f"b: your name is {name}."]
    return "\n".join(lines)


GOODBYES = ["bye", "bye!", "goodbye", "see you", "gotta go", "good night", "talk later", "i have to go now"]
GOODBYE_REPLIES = ["bye! talk soon.", "see you later!", "good night! sleep well.", "bye! it was nice talking.",
                   "take care! see you soon."]
FEELINGS = [("i'm tired today.", ["oh no. did you sleep well?", "you should rest a bit. long day?"]),
            ("i'm sad.", ["i'm sorry. do you want to talk about it?", "that's hard. what happened?"]),
            ("i'm so happy today!", ["yay! what happened?", "that's great! tell me more."]),
            ("i'm bored.", ["want to play a word game?", "what do you usually like to do?"]),
            ("i'm stressed about exams.", ["that sounds tough. which exam is next?", "you'll do fine. take breaks too."]),
            ("i feel lonely.", ["i'm here to talk. have you talked to a friend today?", "i'm sorry. who do you like talking to?"])]
LIKES = [("do you like music?", "yes! i like calm music. what do you listen to?"),
         ("what kind of music do you like?", "i like calm music. what about you?"),
         ("do you like movies?", "i can't watch movies, but i like hearing about them. any favourites?"),
         ("what is your favourite food?", "i don't eat, i'm an ai. what's yours?"),
         ("do you like games?", "i like word games. do you play games?")]


def ep_goodbye(rng):
    return "\n".join(fill(rng, rng.randint(1, 2)) + [f"u: {rng.choice(GOODBYES)}", f"b: {rng.choice(GOODBYE_REPLIES)}"])


def ep_feeling(rng):
    said, replies = rng.choice(FEELINGS)
    return "\n".join([f"u: {said}", f"b: {rng.choice(replies)}"] + fill(rng, rng.randint(0, 1)))


def ep_likes(rng):
    return "\n".join([f"u: {q}", f"b: {a}"] for q, a in rng.sample(LIKES, 2)) if False else \
        "\n".join(x for q, a in rng.sample(LIKES, 2) for x in (f"u: {q}", f"b: {a}"))


def ep_plainfact(rng):
    """A fact said in many shapes, so the only thing that predicts the colour is the word itself (no size word
    or other clue right before it): what continual learning in life has to bind."""
    c = concept(rng)
    w, col, kind = c["word"], c["colour"], c["kind"]
    told = rng.choice([f"a {w} is {col}.", f"the colour of a {w} is {col}.", f"{w}s are {col}.",
                       f"i saw a {w} today. it was {col}.", f"a {w} is a {kind}, and it is {col}."])
    lines = [f"u: {told}", "b: " + rng.choice(["got it. thanks!", "oh, cool. thanks for telling me.", "okay, i'll remember that."])]
    lines += fill(rng, rng.randint(0, 2))
    lines += [f"u: what colour is a {w}?", f"b: a {w} is {col}."]
    return "\n".join(lines)


RELS_L = ["sister", "brother", "dog", "cat", "friend", "teacher", "cousin", "neighbour", "boss", "uncle", "aunt", "mom", "dad"]
DAYS_L = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def made_up(rng, n=2):
    """A word nobody knows (names, foods, places in lessons), so replies learn to say *your* word back."""
    return "".join(rng.choice(["b", "d", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "sh", "th"]) +
                   rng.choice(["a", "e", "i", "o", "u", "ee", "oo", "ai"]) for _ in range(n)) + rng.choice(["", "n", "r", "s", "x"])


def ep_tellfact(rng):
    """You tell it something about your life; it answers to *that* (saying your word back), and later uses it."""
    kind = rng.choice(["name", "likes", "event"])
    if kind == "name":
        rel, n = rng.choice(RELS_L), rng.choice(NAMES + [made_up(rng) for _ in range(3)])
        told = f"my {rel} is called {n}."
        ack = rng.choice([f"{n} is a lovely name. tell me about your {rel}.", f"aw, {n}! how is your {rel}?",
                          f"nice. i'll remember {n}."])
        ask = (f"what is my {rel} called?", f"your {rel} is called {n}.")
    elif kind == "likes":
        verb, f = rng.choice(["love", "hate", "like"]), made_up(rng)
        told = f"i {verb} {f}."
        ack = rng.choice([f"{f}? i'll remember that.", f"oh, you {verb} {f}. tell me more!", f"noted: you {verb} {f}."])
        ask = (f"what do i {verb}?", f"you {verb} {f}.")
    else:
        d, place = rng.choice(DAYS_L), made_up(rng)
        told = f"on {d} i went to {place}."
        ack = rng.choice([f"{place}! how was it?", f"oh nice, {place} on {d}. did you like it?", f"cool. what did you do in {place}?"])
        ask = (f"where did i go on {d}?", f"on {d} you went to {place}.")
    lines = [f"u: {told}", f"b: {ack}"] + fill(rng, rng.randint(0, 2)) + [f"u: {ask[0]}", f"b: {ask[1]}"]
    return "\n".join(lines)


def ep_unknown(rng):
    """Asked about your life before you told it: it says it doesn't know instead of guessing."""
    q = rng.choice(["what is my name?", f"what is my {rng.choice(RELS_L)} called?", "what do i love?",
                    f"where did i go on {rng.choice(DAYS_L)}?", "how old am i?", "what is my favourite food?"])
    a = rng.choice(["i don't know yet. can you tell me?", "you haven't told me yet. what is it?"])
    return "\n".join(fill(rng, rng.randint(0, 1)) + [f"u: {q}", f"b: {a}"])


def extra_lessons(chars, seed):
    rng, out, n = random.Random(seed), [], 0
    kinds = [ep_identity, ep_identity, ep_intro, ep_remember, ep_teach, ep_plainfact, ep_plainfact,
             ep_goodbye, ep_goodbye, ep_feeling, ep_feeling, ep_likes, ep_tellfact, ep_tellfact, ep_tellfact, ep_unknown]
    while n < chars:
        e = rng.choice(kinds)(rng); out.append(e); n += len(e) + 2
    return out

print(ep_remember(random.Random(1)), "\n")
print(ep_identity(random.Random(2)), "\n")
print(ep_rule(random.Random(5)))

# %%
SCRIPT_MARKS = ("thanks for teaching me", "i don't know what a", "i don't know that yet", "okay, i will.",
                "call me boss", "answer in one word", "end every reply", "say thanks at the start",
                "what is my name?", "b: hi! how are you?")


def thin_scripted(convs, keep=0.3, seed=SEED):
    """Keep only a share of the scripted lessons, so real conversation is Carbon's main habit and the lessons are
    the exception (in v3 it answered 'hi' with 'i don't know what a ...')."""
    rng = random.Random(seed)
    out = [c for c in convs if not any(m in c for m in SCRIPT_MARKS) or rng.random() < keep]
    print(f"  scripted lessons thinned: {len(convs):,} -> {len(out):,} pieces")
    return out


# %% [markdown]
# ## 4b. Talking (Carbon's talker, as released)
# One body. While you speak it hears each symbol and learns (into your layer). On its turn the world says `b: `
# and it says one symbol per tick until a newline. Its voices: the **forecast**, the **recent** store (this chat),
# **lasting** memory (yours and its life's), and the **actor** (what dopamine taught it to prefer).

# %%
class Recent:
    """This conversation's moments, one-shot."""
    def __init__(self, cfg, size=512):
        self.cfg = cfg; self.keys = torch.zeros(size, cfg.key, device=DEV)
        self.values = torch.zeros(size, dtype=torch.long, device=DEV); self.size = size; self.count = 0

    def store(self, key, value):
        self.keys[self.count % self.size] = key; self.values[self.count % self.size] = value; self.count += 1

    def recall(self, key):
        n = min(self.count, self.size)
        odds = torch.zeros(self.cfg.symbols, device=DEV)
        if n == 0:
            return odds, 0.0
        m = self.keys[:n] @ key
        best = float(m.max())
        w = torch.exp(self.cfg.sharpness * (m - best))
        odds.scatter_add_(0, self.values[:n], w / w.sum())
        return odds, min(1.0, math.exp(-self.cfg.chat_certainty * (1.0 - best)))


ECHO_LONGEST, ECHO_SHORTEST = 12, 5   # 5+ symbols must match before echo speaks


class Talker:
    """heat: how freely it samples. echo: trust in the sensory-keyed memory of your words (below).
    actor_weight: how much the dopamine-trained actor is heard (0 until practice can't be gamed)."""
    def __init__(self, brain, seed=0, heat=0.4, echo=0.8, actor_weight=0.3, drafts=4, unsure=-0.5):
        brain.reset_lives(1)
        self.b, self.heat, self.echo, self.actor_weight, self.drafts = brain, heat, echo, actor_weight, drafts
        self.unsure, self.last_score = unsure, 0.0   # unsure: below this draft score it says it doesn't know
        self.yours_text = ""          # what you said, kept one-shot (your memory, keyed by the symbols themselves)
        self.context = ""
        self.gen = torch.Generator(device=DEV); self.gen.manual_seed(seed)
        self.recent = Recent(brain.cfg)
        self.actor_gain = Gain(brain.cfg.width)
        self.trace = torch.zeros_like(brain.cortex.eW["actor"])
        self.odds = self.voices = None
        self.practice = False         # in practice, rewards shape the core's skills; in life, your layer
        self.last_msg, self.new_words, self._surp, self.answering, self._copying = "", [], None, False, None

    def new_user(self):
        self.b.new_user(personal=not self.practice); self.recent.count = 0
        self.yours_text = ""
        self.hear("\n", learn=False)

    FLIP = [(r"\bi'm\b", "you're"), (r"\bi am\b", "you are"), (r"\bmy\b", "your"), (r"\bmine\b", "yours"),
            (r"\bmyself\b", "yourself"), (r"\bme\b", "you"), (r"\bi\b", "you")]

    PERSONAL_Q = re.compile(r"^(what|who|where|when|which|how old)\b.*(\bmy\b|\bdid i\b|\bdo i (love|like|hate|have)\b|\bam i\b)")
    IMPORTANT = re.compile(r"\b(remember|important|never forget|don't forget|love|hate|died|passed away|birthday|"
                           r"got the job|married|broke up|exam|scared|afraid|allergic|my name)\b")
    COPY_NEW, COPY_START = 0.9, 0.5
    GENERIC = set("what who where when which how is are was were my i me you your a an the do does did go went on in at "
                  "to of called colour color have has it its this that and or".split())

    SELF = [   # Carbon's memory of itself (like a hippocampus that came with a few facts about who it is)
        (re.compile(r"\bare you (a |an )?(human|person|real|robot|bot|ai|machine|alive)\b"),
         "no, i'm carbon, a small ai. but i like talking with you."),
        (re.compile(r"\bwho (made|built|created|trained) you\b|\bwhere are you from\b"),
         "unikai lab made me. i'm carbon, a small ai."),
        (re.compile(r"\bwhat can you do\b"), "i can chat, and i remember what you tell me. i learn while we talk."),
        (re.compile(r"\b(who|what) are you\b|\bwhat('s| is) your name\b|\bintroduce yourself\b"),
         "i'm carbon, a small ai from unikai lab. i learn while we talk."),
    ]

    def _self_answer(self):
        for pattern, answer in self.SELF:
            if pattern.search(self.last_msg):
                return answer
        return None

    def _new_words(self, msg, surp):
        """Words in your message it found hard to predict (a name, a made-up word): candidates to say back
        exactly. surp holds the bits of surprise for each symbol of 'u: <msg>\n'."""
        text = "u: " + msg + "\n"
        out = []
        for m in re.finditer(r"[a-z0-9']+", text):
            a, b = m.span()
            if b - a < 3 or a < 3:
                continue
            mean = sum(surp[a + 1:b]) / max(b - a - 1, 1)     # the first letter of any word is hard to guess
            if mean > 2.0:
                before = re.search(r"([a-z0-9']+ ){1,2}$", text[3:a])   # the two words before it ('what a ')
                out.append((m.group(), before.group() if before else ""))
        return out

    def _copy(self, heard=None):
        """Copy voice: while Carbon is saying a word that begins like a new word you just used, it finishes that
        word the way you said it ('a ph' -> 'phlonk'); right after the words that came before it in your message
        ('a '), it offers the word's first letter."""
        if not self.new_words:
            return None, 0.0
        k = self.context.rfind("b: ")
        reply = self.context[k + 3:] if k >= 0 else ""
        part = re.search(r"[a-z0-9']*$", reply).group()
        if not part:
            self._copying = None
        nxt, w = [], 0.0
        for word, before in self.new_words:
            # keep copying a word it began from context ('what a ' -> phlonk), or once 3+ letters clearly match;
            # never because of one shared first letter ('i don't k' must not become 'kilimanjaro')
            started = self._copying == word or len(part) >= 3
            if part and started and word.startswith(part) and len(word) > len(part):
                nxt.append(INDEX[word[len(part)]]); w = self.COPY_NEW; self._copying = word
            elif not part and before and reply.endswith(before) and not nxt:
                nxt.append(INDEX[word[0]]); w = max(w, self.COPY_START); self._copying = word
        if not nxt:
            return None, 0.0
        odds = torch.bincount(torch.tensor(nxt, device=DEV), minlength=self.b.cfg.symbols).float()
        return odds / odds.sum(), w

    def _past(self):
        """What you *told* it before this message (not your questions), one line per message."""
        last = self.yours_text.rstrip("\n").rfind("\n")
        past = self.yours_text[:last + 1] if last >= 0 else ""
        return "".join(l + "\n" for l in past.split("\n") if l and not l.rstrip().endswith("?"))

    def _echo(self):
        """Hippocampus recall keyed by the senses instead of the cortex: the longest run of recent symbols that
        also occurs in what you told it before, and what followed it there. 'your name is ' finds 'name is ' in
        'my name is pranav.' and offers 'p', then 'pr'... One exposure is enough; familiarity grows with the
        length of the match. Echo stays silent while Carbon is saying something about itself ('i ...', 'my ...'),
        so it never says your life as its own."""
        v = self.b.cfg.symbols
        past = self._past()
        if not past or not self.echo or not self.answering:
            return None, 0.0
        ctx = self.context
        k = ctx.rfind("b: ")
        reply = ctx[k + 3:] if k >= 0 else ""
        sentence = re.split(r"[.!?]\s*", reply)[-1]
        if re.match(r"\s*(i|i'm|im|i've|i'll|i'd|my|me|we|our)\b", sentence):
            return None, 0.0
        for L in range(min(ECHO_LONGEST, len(reply)), ECHO_SHORTEST - 1, -1):   # keys lie inside Carbon's reply
            key = reply[-L:]
            nxt, i = [], past.find(key)
            while i != -1 and len(nxt) < 64:
                j = i + L
                if j < len(past):
                    nxt.append(INDEX[past[j]])
                i = past.find(key, i + 1)
            if nxt:
                odds = torch.bincount(torch.tensor(nxt, device=DEV), minlength=v).float()
                return odds / odds.sum(), min(1.0, (L - 3) / 4.0)
        return None, 0.0

    def _answer_start(self):
        """When your question names something you told it before ('what colour is a zorblet?' / 'what is my
        name?'), the reply starts where that fact starts in what you said, turned to Carbon's point of view:
        'a zorblet', 'your name', 'it grow'. Echo then carries on from there ('... is a tiny blue fruit').
        Returns '' when no part of the question (6+ symbols) is found."""
        past = self._past()
        if not past or not self.echo:
            return ""
        ctx = self.context
        k = ctx.rfind("b: ")
        q = ctx[:k].rstrip("\n")
        q = q[q.rfind("u: ") + 3:] if "u: " in q else q
        if not q.rstrip().endswith("?"):
            return ""
        q = q.rstrip("?!. ")
        for L in range(min(ECHO_LONGEST, len(q)), 5, -1):
            for a in range(len(q) - L, -1, -1):       # any stretch of the question, latest first
                key = q[a:a + L]
                if not re.match(r"\w", key) or (a and q[a - 1].isalnum()):
                    continue
                if not set(re.findall(r"[a-z0-9']+", key)) - self.GENERIC:
                    continue      # 'is called' alone could be anyone's: the match must hold what you asked about
                i = past.find(key)
                if i == -1:
                    continue
                cut = max(past.rfind(m, 0, i) for m in (". ", "! ", ", ", "\n", "? "))
                begin = 0 if cut == -1 else cut + (1 if past[cut] == "\n" else 2)
                ends = [e for e in (past.find(m, i + L) for m in (".", "!", "\n")) if e != -1]
                end = min(ends) if ends else len(past)
                start = past[begin:end].rstrip() + "."           # the whole fact, said back in Carbon's words
                for pat, rep_ in self.FLIP:
                    start = re.sub(pat, rep_, start)
                return start
        return ""

    def _voices(self):
        b = self.b
        key = b.last[3]
        # in speech, memory voices recall what *you* said (this chat, and your memory); the core's childhood
        # memories are for its own dreams, and voiced they only bring in strangers' names
        stores = [b.yours] if b.yours is not None else []
        lasting, fam_l = recall(stores, key, b.cfg.symbols, b.cfg, b.cfg.chat_certainty)
        recent, fam_r = self.recent.recall(key[0])
        return self.odds[0], recent, fam_r, lasting[0], float(fam_l[0])

    def _heard(self, v):
        own, recent, fam_r, lasting, fam_l = v
        a, r = self.b.lasting.say * fam_l, self.b.recent.say * fam_r
        return (1 - r) * ((1 - a) * own + a * lasting) + r * recent

    def _sense(self, sym, spoke, learn):
        b = self.b
        self.context = (self.context + ALPHABET[sym])[-64:]
        if self.voices is not None:
            self.recent.store(b.last[3][0], sym)
        if self._surp is not None and not spoke and self.odds is not None:
            self._surp.append(-math.log2(float(self.odds[0, sym]) + 1e-12))
        self.odds = b.tick(torch.tensor([sym], device=DEV), torch.tensor([float(spoke)], device=DEV),
                           learn=learn and not spoke and b.cfg.awake_learning, remember=1 if learn else 0)
        self.voices = self._voices()

    def hear(self, text, learn=True):
        for ch in text:
            if ch in INDEX:
                self._sense(INDEX[ch], False, learn)

    def _snapshot(self):
        b = self.b
        return (b.recent_syms, b.spoke, b.state, b.last, self.odds, self.voices, self.context,
                self.recent.count, self.recent.keys.clone(), self.recent.values.clone())

    def _restore(self, s):
        b = self.b
        (b.recent_syms, b.spoke, b.state, b.last, self.odds, self.voices, self.context,
         self.recent.count, self.recent.keys, self.recent.values) = s

    def say(self, limit=100, learn=True):
        """Its turn. With drafts > 1 it first says several replies only in its head (learning and storing nothing),
        scores each by how much its own voices back every symbol, and then says the best one: a simple form of
        BIB-3's imagination, thinking before speaking."""
        self.hear("b: ", learn)
        start = self._answer_start()
        self.answering = bool(start)
        me = self._self_answer()
        if me and not start:
            return self._speak(limit, learn, forced=me + "\n")[0].strip()
        if not start and self.echo and self.PERSONAL_Q.search(self.last_msg):
            # a question about your own life that nothing you told it answers: it says so instead of guessing
            return self._speak(limit, learn, forced="i don't know yet. can you tell me?\n")[0].strip()
        if self.drafts <= 1:
            text, self.last_score = self._speak(limit, learn, start=start)
            return text.strip()
        snap, best = self._snapshot(), None
        for _ in range(self.drafts):
            text, score = self._speak(limit, learn=False, start=start)
            self._restore(snap)
            if best is None or score > best[1]:
                best = (text, score)
        self.last_score = best[1]
        if self.unsure is not None and best[1] < self.unsure and not start:
            # every draft was a guess its own voices barely back: it says so instead
            best = ("i'm not sure. i don't know that yet. can you tell me?\n", best[1])
        return self._speak(limit, learn, forced=best[0])[0].strip()

    def _speak(self, limit, learn, forced=None, start=""):
        b, out, logp = self.b, [], 0.0
        top = b.last[0][-1]
        self.start_top = self.actor_gain(top, learn=False)
        self.start_value = float(b.cortex.end("critic", top)[0, 0])
        self.trace.zero_(); self.used = [0.0, 0.0, 0]
        for i in range(len(forced) if forced is not None else limit):
            top = b.last[0][-1]
            heard = self._heard(self.voices)
            echo, fam_e = self._echo()
            if echo is not None:
                e = self.echo * fam_e
                heard = (1 - e) * heard + e * echo
            copy, c = self._copy(heard)
            if copy is not None:
                heard = (1 - c) * heard + c * copy
            prefer = torch.log(heard + 1e-9) / self.heat
            if self.actor_weight:
                prefer = prefer + self.actor_weight * b.cortex.end("actor", top)[0]
            choice = torch.softmax(prefer, 0)
            if forced is not None:
                sym = INDEX[forced[i]]
            elif i < len(start):
                sym = INDEX[start[i]]
            else:
                sym = int(torch.multinomial(choice, 1, generator=self.gen))
            logp += math.log(float(heard[sym]) + 1e-9)
            own, recent, fam_r, lasting, fam_l = self.voices
            self.used[0] += fam_l * float(lasting[sym] - own[sym]); self.used[1] += fam_r * float(recent[sym] - own[sym]); self.used[2] += 1
            push = -choice; push[sym] += 1.0
            self.trace.mul_(b.cfg.gamma * b.cfg.trace).add_(torch.outer(push, self.actor_gain(top, learn=learn)[0]))
            out.append(ALPHABET[sym])
            self._sense(sym, True, learn)
            if ALPHABET[sym] == "\n":
                break
            if start and forced is None and i >= len(start) - 1 and ALPHABET[sym] in ".!?":
                break      # an answer from memory is one sentence: the fact, then stop
        finished = bool(out) and out[-1] == "\n"
        if out and not finished:
            self._sense(INDEX["\n"], True, learn)
        score = logp / max(len(out), 1) - (0.0 if finished else 1.0)   # a reply that never ends is rambling
        return "".join(out), score

    def feel(self, reward):
        """The world's verdict on the last reply. Dopamine = reward against the critic's expectation; it turns
        the actor's traces into change, and moves each memory voice's standing by how much it shaped the reply."""
        b, c = self.b, self.b.cortex
        dopamine = reward - self.start_value
        n = b.cfg.width
        ends = c.eW if (self.practice or c.user is None) else c.user["eW"]   # in life: only your layer
        ends["actor"] += (b.cfg.actor_rate / n * dopamine) * self.trace
        ends["critic"] += (b.cfg.critic_rate / n * dopamine) * self.start_top
        k = max(self.used[2], 1)
        b.lasting.reward(dopamine, self.used[0] / k); b.recent.reward(dopamine, self.used[1] / k)
        return dopamine

    learn_in_chat = True

    def turn(self, text, learn=True):
        learn = learn and self.learn_in_chat
        msg = "".join(c for c in text.strip().lower() if c in INDEX)
        # what matters is kept: things you repeat, say with feeling, or ask it to remember get more replay in sleep
        seen = msg in self.yours_text.split("\n")
        self.b.importance = 1.0 + 1.0 * seen + 1.0 * bool(self.IMPORTANT.search(msg))
        if learn:
            self.yours_text += msg + "\n"
        self._surp = []
        self.hear("u: " + msg + "\n", learn)
        self.last_msg, self.new_words = msg, self._new_words(msg, self._surp)
        self._surp = None
        self.b.importance = 1.0
        return self.say(learn=learn)

    def logprob(self, heard, spoken):
        """Log-probability the forecast alone gives to `spoken` as Carbon's words after hearing `heard`, learning and
        storing nothing; the conversation state is put back afterwards."""
        b = self.b
        saved = (b.recent_syms, b.spoke, b.state, b.last, self.odds, self.voices, self.context, self.recent.count)
        self.hear(heard, learn=False)
        lp = 0.0
        for ch in spoken:
            lp += math.log(float(self.odds[0, INDEX[ch]]) + 1e-12)
            self._sense(INDEX[ch], True, False)
        b.recent_syms, b.spoke, b.state, b.last, self.odds, self.voices, self.context, self.recent.count = saved
        return lp

    def pause(self):
        """The chat is over: what comes next does not follow from it."""
        self.recent.count = 0
        self.hear("\n", learn=False)

    def sleep(self, dreams=None):
        """Moves today's moments (your memory) into your layer."""
        self.b.sleep(dreams or self.b.cfg.chat_dreams)

# %% [markdown]
# ## 5. Life tests, shared by both models
# Every fact uses made-up words neither model ever saw. Before each question the chat is wiped (Carbon: its
# echo of what you said; twin: its context window), so only what sleep put into the weights can answer.
# Each question is multiple choice over 11 replies scored by how likely the model finds each one:
# the right one, the **swapped** one (the other fact taught at the same time) and 9 others. Chance is ~9%.

# %%
def has(reply, words):
    r = reply.lower()
    return any(w in r for w in words)


def words_in(reply):
    return set(re.findall(r"[a-z']+", reply.lower()))


def cl_names(n, seed, style):
    """Made-up words never seen in training. Different letter pools per kind of fact."""
    rng, out, seen = random.Random(seed), [], set()
    pools = {"thing": (["ph", "thw", "yr", "cv", "xl", "vr"], ["nd", "rk", "lb", "sp", "mt"], ["", "o", "ix", "et"]),
             "name": (["zy", "qo", "vex", "jul", "kry", "ost"], ["ra", "lin", "mo", "vi", "da"], ["", "n", "ya", "th"]),
             "food": (["blu", "snor", "prav", "gim", "tox", "wum"], ["ee", "oo", "ai", "ou"], ["sh", "ble", "ckle", "mp"]),
             "place": (["nar", "vosk", "ell", "brim", "dun", "hask"], ["avor", "imel", "orth", "eny"], ["", "ia", "ton", "fell"])}
    a, b, c = pools[style]
    while len(out) < n:
        w = rng.choice(a) + rng.choice("aeiou" if style == "thing" else ["", "a", "e"]) + rng.choice(b) + rng.choice(c)
        if w not in seen and len(w) >= 4:
            seen.add(w); out.append(w)
    return out


COLOURS_C = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "grey"]
RELS = ["sister", "brother", "dog", "cat", "friend", "teacher", "cousin", "neighbour", "boss", "uncle"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def make_facts(kind, n, seed):
    """n facts of one kind. Each fact: what you say, the question, the right reply, its value and pool."""
    rng = random.Random(seed)
    if kind == "colour":
        ws = cl_names(n, seed, "thing")
        return [dict(tell=f"a {w} is {c}.", ask=f"what colour is a {w}?", key=w, val=c,
                     say=lambda v, w=w: f"a {w} is {v}.", pool=COLOURS_C) for w, c in ((w, rng.choice(COLOURS_C)) for w in ws)]
    if kind == "name":
        ns = cl_names(n + 40, seed, "name")
        facts = []
        for i in range(n):
            rel = RELS[i % len(RELS)]
            facts.append(dict(tell=f"my {rel} is called {ns[i]}.", ask=f"what is my {rel} called?", key=rel, val=ns[i],
                              say=lambda v, rel=rel: f"your {rel} is called {v}.", pool=ns))
        return facts
    if kind == "likes":
        fs = cl_names(n + 40, seed, "food")
        verbs = [("love", "do i love"), ("hate", "do i hate")]
        return [dict(tell=f"i {verbs[i % 2][0]} {fs[i]}.", ask=f"what {verbs[i % 2][1]}?", key=verbs[i % 2][0], val=fs[i],
                     say=lambda v, vb=verbs[i % 2][0]: f"you {vb} {v}.", pool=fs) for i in range(n)]
    if kind == "event":
        ps = cl_names(n + 40, seed, "place")
        return [dict(tell=f"on {DAYS[i % 7]} i went to {ps[i]}.", ask=f"where did i go on {DAYS[i % 7]}?", key=DAYS[i % 7],
                     val=ps[i], say=lambda v, d=DAYS[i % 7]: f"on {d} you went to {v}.", pool=ps) for i in range(n)]
    raise ValueError(kind)


def choose(model, fact, other_val, rng):
    """Multiple choice: right, swapped and 9 others of the same kind. Returns 'right', 'swapped' or 'other'."""
    others = [v for v in fact["pool"] if v not in (fact["val"], other_val)]
    options = [fact["val"], other_val] + rng.sample(others, min(9, len(others)))
    scores = {v: model.logprob(fact["ask"], fact["say"](v)) for v in options}
    pick = max(scores, key=scores.get)
    return "right" if pick == fact["val"] else "swapped" if pick == other_val else "other"


FILLER_U = ["i'm a bit tired.", "it's sunny here.", "i had pizza for lunch.", "i'm listening to music.",
            "what did you do today?", "my friend is visiting tomorrow."]
GREETINGS = ["hi! how are you?", "what's up?", "tell me something."]
KINDS_ALL = ["colour", "name", "likes", "event"]


def life_test(model, kinds=KINDS_ALL, pairs=20, people=6, seed=SEED):
    """The same life for any model. Returns binding per kind, multi-day keeping, blurting and drift."""
    rng = random.Random(seed + 5)
    res = {}
    # 1. binding: two facts of one kind taught together (3 times each), one night of sleep, chat wiped, asked
    for kind in kinds:
        facts = make_facts(kind, pairs * 2, seed + 101 + KINDS_ALL.index(kind))
        tally = {"right": 0, "swapped": 0, "other": 0}
        for i in range(pairs):
            f1, f2 = facts[2 * i], facts[2 * i + 1]
            if f1["val"] == f2["val"] or f1["key"] == f2["key"]:
                continue
            model.new_person()
            for _ in range(3):
                model.tell(f1["tell"]); model.tell(f2["tell"])
            model.sleep(); model.wipe()
            tally[choose(model, f1, f2["val"], rng)] += 1
            tally[choose(model, f2, f1["val"], rng)] += 1
        n = max(sum(tally.values()), 1)
        res[f"bind_{kind}"] = {k: round(v / n, 3) for k, v in tally.items()} | {"n": n}
    # 2. days: 5 days, two facts a day of mixed kinds, filler chat, a night's sleep after each day
    by_day = [0] * 5; asked_day = [0] * 5; blurts = probes = 0; drift = []
    for p in range(people):
        model.new_person()
        pool = []
        for kind in kinds:
            pool += make_facts(kind, 10, seed + 900 + 17 * p + KINDS_ALL.index(kind))
        random.Random(p).shuffle(pool)
        mine, used = [], set()
        for f in pool:            # distinct questions only (one sister, one monday, ...)
            if f["ask"] not in used:
                used.add(f["ask"]); mine.append(f)
            if len(mine) == 10:
                break
        for d in range(5):
            for f in mine[2 * d:2 * d + 2]:
                model.tell(f["tell"]); model.tell(f["tell"])
            for u in random.Random(p * 10 + d).sample(FILLER_U, 2):
                model.tell(u)
            model.sleep()
        model.wipe()
        for d in range(5):
            for f in mine[2 * d:2 * d + 2]:
                same = [g["val"] for g in mine if g is not f and g["pool"] is f["pool"] and g["val"] != f["val"]]
                other = rng.choice(same) if same else rng.choice([v for v in f["pool"] if v != f["val"]])
                by_day[d] += choose(model, f, other, rng) == "right"; asked_day[d] += 1
        taught = {f["val"] for f in mine}
        for g in GREETINGS:
            model.wipe()
            blurts += bool(words_in(model.reply(g)) & taught); probes += 1
        if p < 2:
            drift.append(model.bits())
    res["days_by_day"] = [round(a / max(b, 1), 3) for a, b in zip(by_day, asked_day)]
    res["days_right"] = round(sum(by_day) / max(sum(asked_day), 1), 3)
    res["blurt"] = round(blurts / max(probes, 1), 3)
    model.new_person()
    res["drift_bits"] = round(float(np.mean(drift)) - model.bits(), 4)
    return res


# %% [markdown]
# ## 6. Carbon 0 in this life

# %%
VALID_SODA = encode((DATA / "valid_soda.txt").read_text())
INDEX_WORDS = set(re.findall(r"[a-z]+", (DATA / "school.txt").read_text()[:20_000_000]))


class CarbonLife:
    def __init__(self, base, settings):
        b = Brain.load(base)
        b.cfg = replace(b.cfg, **settings); b.cortex.cfg = b.cfg
        self.t = Talker(b, seed=7)

    def new_person(self):
        self.t.pause(); self.t.b.end_user(); self.t.new_user()

    def tell(self, text):
        return self.t.turn(text)

    def reply(self, text):
        return self.t.turn(text)

    def sleep(self):
        self.t.pause(); self.t.sleep()

    def wipe(self):
        self.t.yours_text = ""; self.t.recent.count = 0; self.t.pause()

    def new_chat(self):
        self.t.pause()            # a new conversation: what you told it before is kept, the chat itself is over

    def logprob(self, question, answer):
        return self.t.logprob(f"\nu: {question}\nb: ", answer)

    def bits(self):
        return score(self.t.b, VALID_SODA, limit=20_000)


# %% [markdown]
# ## 6a. Choosing how Carbon sleeps (no retraining: settings only)
# The v10 run showed multi-day keeping dropping (86% -> 52%) with nightly fading on. Here the same colour life is
# run with fading off and on, and with more dreams a night; the setting that keeps the most over days while
# staying within the damage target (+0.05 bits) and binding well is used for everything after this.

# %%
def wilson(p, n, z=1.96):
    """95% range for a proportion p measured on n questions."""
    if n == 0:
        return (0.0, 0.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


results = {}
SLEEP_OPTIONS = {
    "fade off, 80 dreams":  dict(CHOSEN, night_fade=1.0, chat_dreams=80),
    "fade 0.85, 80 dreams": dict(CHOSEN, night_fade=0.85, chat_dreams=80),
    "fade 0.7, 80 dreams (v10 as trained)": dict(CHOSEN, night_fade=0.7, chat_dreams=80),
    "fade off, 160 dreams": dict(CHOSEN, night_fade=1.0, chat_dreams=160),
}
sleep_check = {}
for name, st in SLEEP_OPTIONS.items():
    t0 = time.time()
    r = life_test(CarbonLife(BASE, st), kinds=["colour"], pairs=2 if QUICK else 15, people=1 if QUICK else 8)
    sleep_check[name] = r
    n_days = 10 * (1 if QUICK else 8)
    lo, hi = wilson(r["days_right"], n_days)
    print(f"  {name:<38} bind {r['bind_colour']['right']:.0%}/{r['bind_colour']['swapped']:.0%} | days {r['days_right']:.0%} "
          f"({lo:.0%}-{hi:.0%}) {r['days_by_day']} | drift {r['drift_bits']:+.3f} | blurt {r['blurt']:.0%} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
ok = {k: r for k, r in sleep_check.items() if r["drift_bits"] <= 0.05 and r["bind_colour"]["right"] >= 3 * max(r["bind_colour"]["swapped"], 0.01)}
best_sleep = max(ok or sleep_check, key=lambda k: (ok or sleep_check)[k]["days_right"])
CHOSEN = SLEEP_OPTIONS[best_sleep]
print("sleep setting used from here on:", best_sleep, CHOSEN)
results["sleep_check"] = {"options": sleep_check, "chosen": best_sleep}

# %% [markdown]
# ## 6b. How it talks (the released talker, on the real model)
# A scripted chat, its memory of itself, questions it cannot know (it should say so), and new words said back.

# %%
TALK_SCRIPT = ["hi! how are you?", "what is my name?", "my name is vihaan.", "do you know what a phlonk is?",
               "a phlonk is a tiny red fruit. it is found on trees, and you eat it.", "what colour is a phlonk?",
               "my sister is called riya.", "on monday i went to narvosk.", "what is my sister called?",
               "where did i go on monday?", "what is my dog called?", "i love mangoes.", "what do i love?",
               "remember this: my exam is on friday.", "who are you?", "what can you do?", "who made you?", "bye!"]
UNKNOWABLE = ["what is the capital of peru?", "who won the world cup in 1998?", "how far away is the moon?",
              "what is the boiling point of mercury?", "who wrote the book dune?", "what year did the berlin wall fall?",
              "how many bones are in a shark?", "what is the population of norway?", "who invented the telescope?",
              "what is the speed of sound in water?", "what language do they speak in brazil?",
              "how tall is mount kilimanjaro?", "what is my favourite colour?", "how old am i?", "where do i live?"]
SAYS_UNSURE = ["don't know", "not sure", "tell me", "haven't told me", "no idea"]
life = CarbonLife(BASE, CHOSEN)
life.new_person()
for m in TALK_SCRIPT:
    print(f"  u: {m}\n  b: {life.tell(m)}")
unsure = garbled = 0
for q in UNKNOWABLE:
    life.new_person()
    r = life.reply(q)
    unsure += has(r, SAYS_UNSURE)
    garbled += any(w not in INDEX_WORDS and len(w) > 6 for w in re.findall(r"[a-z]+", r))
print(f"\nknows its limits: {unsure}/{len(UNKNOWABLE)} | replies with a made-up long word: {garbled}/{len(UNKNOWABLE)}")
results["talk"] = {"knows_its_limits": unsure / len(UNKNOWABLE), "garbled": garbled / len(UNKNOWABLE)}

# %% [markdown]
# ## 6c. Life tests for Carbon (with the chosen sleep setting)

# %%
PAIRS = 3 if QUICK else 30
PEOPLE = 1 if QUICK else 8
t0 = time.time()
results["carbon0"] = life_test(CarbonLife(BASE, CHOSEN), pairs=PAIRS, people=PEOPLE)
print(f"Carbon 0 ({(time.time() - t0) / 60:.1f} min):", json.dumps(results["carbon0"]), flush=True)
(OUT / "study_results.json").write_text(json.dumps(results, indent=1))

# %% [markdown]
# ## 7. The backprop twin
# A GPT-style character Transformer with about as many weights as Carbon 0 XL's forward synapses (~24M),
# the same 49-letter alphabet, a 256-letter window, trained by backprop with AdamW on the same childhood text and
# the same school mix (school.txt plus the same extra lessons, same 8% share). It gets one pass, like Carbon.
# It skips practice (Carbon's reward stage), which only shapes Carbon's style of replying.

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Twin(nn.Module):
    def __init__(self, vocab, d=576, layers=6, heads=8, ctx=256):
        super().__init__()
        self.ctx = ctx
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        T = ids.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=ids.device), 1)
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


TWIN_CFG = dict(d=64, layers=2, heads=4, ctx=64) if QUICK else dict(d=576, layers=6, heads=8, ctx=256)
TWIN_FILE = OUT / "twin_base.pt"
V = len(ALPHABET)


def windows(ids, batch, ctx, gen):
    starts = torch.randint(0, len(ids) - ctx - 1, (batch,), generator=gen)
    x = torch.stack([ids[s:s + ctx + 1] for s in starts.tolist()]).to(DEV)
    return x[:, :-1], x[:, 1:]


def twin_bits(model, data, limit=20_000):
    ids = data[0].long()[:limit]
    ctx, total, count = model.ctx, 0.0, 0
    model.eval()
    for s in range(0, len(ids) - 1, ctx):
        chunk = ids[s:s + ctx + 1]
        if len(chunk) < 2:
            break
        logits = model(chunk[None, :-1])
        total += float(F.cross_entropy(logits[0], chunk[1:], reduction="sum")) / math.log(2); count += len(chunk) - 1
    return total / count


def train_twin():
    torch.manual_seed(SEED)
    model = Twin(V, **TWIN_CFG).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"twin: {n_params / 1e6:.2f}M parameters", flush=True)
    child = thin_scripted((DATA / "childhood.txt").read_text().split("\n\n"))
    child = encode("\n\n".join(child) + "\n")[0].long().cpu()
    convs = thin_scripted((DATA / "school.txt").read_text().split("\n\n"))
    convs = [re.sub(r"nice to meet you,? [a-z]+([.!?])", r"nice to meet you\1", c) for c in convs]
    convs += extra_lessons(sum(map(len, convs)) * 0.08, SEED + 7)
    random.Random(SEED).shuffle(convs)
    school = encode("\n\n".join(c.strip() for c in convs if c.strip()) + "\n")[0].long().cpu()
    if QUICK:
        child, school = child[:200_000], school[:50_000]
    batch, ctx = (16, TWIN_CFG["ctx"]) if QUICK else (64, TWIN_CFG["ctx"])
    plan = [("childhood", child), ("school", school)]
    steps = [len(d) // (batch * ctx) for _, d in plan]
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    total, done, gen = sum(steps), 0, torch.Generator().manual_seed(SEED)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    t0 = time.time()
    with torch.enable_grad():
        for (stage, data), n in zip(plan, steps):
            model.train()
            for i in range(n):
                lr = 6e-4 * min(1, (done + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done / total)))
                for g in opt.param_groups:
                    g["lr"] = lr
                x, y = windows(data, batch, ctx, gen)
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); done += 1
                if done % 1000 == 0 or done == total:
                    model.eval()
                    print(json.dumps({"stage": stage, "step": done, "of": total, "loss_bits": round(loss.item() / math.log(2), 3),
                                      "soda_bits": round(twin_bits(model, VALID_SODA), 3),
                                      "min": round((time.time() - t0) / 60, 1)}), flush=True)
                    model.train()
    model.eval()
    torch.save({"cfg": TWIN_CFG, "state": model.state_dict(), "params": n_params}, TWIN_FILE)
    return model


_old_twin = glob.glob("/kaggle/input/**/twin_base.pt", recursive=True)    # reuse the twin from the last study run
if not TWIN_FILE.exists() and _old_twin:
    TWIN_FILE = Path(_old_twin[0]); print("reusing twin:", TWIN_FILE)
if TWIN_FILE.exists():
    s = torch.load(TWIN_FILE, map_location=DEV)
    twin_base = Twin(V, **s["cfg"]).to(DEV); twin_base.load_state_dict(s["state"]); twin_base.eval()
else:
    twin_base = train_twin()
VALID_ALL = {p.stem[6:]: encode(p.read_text()) for p in sorted(DATA.glob("valid_*.txt"))}
print("twin held-out bits:", {k: round(twin_bits(twin_base, v), 3) for k, v in VALID_ALL.items()})
_cb = Brain.load(BASE)
print("Carbon held-out bits:", {k: round(score(_cb, v, limit=20_000), 3) for k, v in VALID_ALL.items()}); del _cb

# %% [markdown]
# ## 8. The twin in the same life
# Each person gets a fresh copy of the twin. Awake, it talks with its window holding the chat. Each night it
# fine-tunes on everything that person has said so far (like Carbon's memory of you), mixed half-and-half with
# general text (like Carbon's interleaved replay). Ways of sleeping:
# - **all layers + replay**, **top 2 layers + replay** (like Carbon's chosen setting), **all layers, no replay**.
# Each is swept over learning rates on colours first, and its best rate is used for the full life test.

# %%
GENERAL = encode((DATA / "school.txt").read_text()[:5_000_000])[0].long().cpu()


class TwinLife:
    def __init__(self, base, lr, top=0, replay=0.5, steps=40, heat=0.4, retrieve=False):
        self.base, self.lr, self.top, self.replay, self.steps, self.heat = base, lr, top, replay, steps, heat
        self.retrieve = retrieve      # a simple note lookup: before a question, your past lines that share a word
        self.gen = torch.Generator().manual_seed(SEED + 3)
        self.new_person()

    def new_person(self):
        self.m = copy.deepcopy(self.base); self.m.eval()
        params = [p for b in self.m.blocks[-self.top:] for p in b.parameters()] + list(self.m.ln.parameters()) + \
                 list(self.m.head.parameters()) if self.top else list(self.m.parameters())
        for p in self.m.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        self.opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)
        self.yours, self.ctx_text = "", ""

    def _ids(self, text):
        return torch.tensor([INDEX.get(c, INDEX[" "]) for c in text], device=DEV, dtype=torch.long)

    def reply(self, text, limit=100):
        if self.retrieve and text.endswith("?"):
            words = set(re.findall(r"[a-z0-9']+", text)) - GENERIC_Q
            notes = [l[3:] for l in self.yours.split("\n") if l.startswith("u: ") and not l.endswith("?")
                     and words & set(re.findall(r"[a-z0-9']+", l))]
            self.ctx_text += "".join(f"u: {n}\nb: okay.\n" for n in notes[-4:])
        self.ctx_text += f"u: {text}\nb: "
        out = ""
        for _ in range(limit):
            ids = self._ids(self.ctx_text + out)[-self.m.ctx:]
            p = torch.softmax(self.m(ids[None])[0, -1] / self.heat, -1)
            c = ALPHABET[int(torch.multinomial(p, 1, generator=None))]
            if c == "\n":
                break
            out += c
        self.ctx_text += out + "\n"
        self.yours += f"u: {text}\nb: {out}\n"
        return out

    def tell(self, text):
        return self.reply(text)

    def sleep(self):
        """Fine-tune on what this person said (and its replies), half the batch general text."""
        mine = self._ids("\n" + self.yours).cpu()
        ctx = self.m.ctx
        batch = 16
        k = int(batch * self.replay)
        self.m.train()
        with torch.enable_grad():
            for _ in range(self.steps):
                rows = []
                for _ in range(batch - k):     # a stretch of your chats (padded to the window with general text)
                    s = int(torch.randint(0, max(1, len(mine) - ctx), (1,), generator=self.gen))
                    piece = mine[s:s + ctx + 1]
                    if len(piece) < ctx + 1:
                        g = int(torch.randint(0, len(GENERAL) - ctx, (1,), generator=self.gen))
                        piece = torch.cat([GENERAL[g:g + ctx + 1 - len(piece)], piece])
                    rows.append(piece)
                for _ in range(k):
                    g = int(torch.randint(0, len(GENERAL) - ctx - 1, (1,), generator=self.gen))
                    rows.append(GENERAL[g:g + ctx + 1])
                x = torch.stack(rows).to(DEV)
                loss = F.cross_entropy(self.m(x[:, :-1]).reshape(-1, V), x[:, 1:].reshape(-1))
                self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
        self.m.eval()
        self.ctx_text = ""

    def wipe(self):
        self.ctx_text = ""

    def new_chat(self):
        self.ctx_text = ""

    def logprob(self, question, answer):
        heard = f"\nu: {question}\nb: "
        ids = self._ids(heard + answer + "\n")[-self.m.ctx - 1:]
        n_ans = len(answer) + 1
        logp = torch.log_softmax(self.m(ids[None, :-1])[0], -1)
        tgt = ids[1:]
        return float(logp[-n_ans:].gather(1, tgt[-n_ans:, None]).sum())

    def bits(self):
        return twin_bits(self.m, VALID_SODA)


TWIN_WAYS = {"all layers + replay": dict(top=0, replay=0.5), "top 2 layers + replay": dict(top=2, replay=0.5),
             "all layers, no replay": dict(top=0, replay=0.0)}
LRS = [1e-4, 1e-3] if QUICK else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
sweep = {}
for way, kw in TWIN_WAYS.items():
    for lr in LRS:
        t0 = time.time()
        r = life_test(TwinLife(twin_base, lr, **kw), kinds=["colour"], pairs=2 if QUICK else 10, people=1)
        b = r["bind_colour"]
        sweep[f"{way} | lr {lr:g}"] = dict(right=b["right"], swapped=b["swapped"], drift=r["drift_bits"])
        print(f"  sweep {way:<24} lr {lr:<7g} right {b['right']:.0%} swapped {b['swapped']:.0%} "
              f"drift {r['drift_bits']:+.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
results["twin_sweep"] = sweep
(OUT / "study_results.json").write_text(json.dumps(results, indent=1))


def best_lr(way):
    rows = [(float(k.split("lr ")[1]), v) for k, v in sweep.items() if k.startswith(way + " |")]
    kept = [r for r in rows if r[1]["drift"] <= 0.05] or rows      # learn most without damaging the base much
    return max(kept, key=lambda r: r[1]["right"] - r[1]["swapped"])[0]


for way, kw in TWIN_WAYS.items():
    lr = best_lr(way)
    t0 = time.time()
    results[f"twin: {way}"] = life_test(TwinLife(twin_base, lr, **kw), pairs=PAIRS, people=PEOPLE) | {"lr": lr}
    print(f"twin {way} (lr {lr:g}, {(time.time() - t0) / 60:.1f} min):", json.dumps(results[f"twin: {way}"]), flush=True)
    (OUT / "study_results.json").write_text(json.dumps(results, indent=1))

# %% [markdown]
# ## 8b. Learning in use (where Carbon is meant to shine)
# Nothing is wiped here: each model answers in its own words, as in a real chat, using everything it has.
# Three moments, for the same facts (4 kinds):
# - **same chat, much later**: the fact, then 8 more messages (beyond the twin's 256-letter window), then the question;
# - **next chat, before any sleep**: a new conversation the same day;
# - **next chat, after a night's sleep**.
# A reply counts as right if it contains the fact (and not the other fact told at the same time).
# Two twins: as before (window + nightly fine-tune), and with a simple note lookup added (it is given its own past
# lines that share a word with the question): the usual way a Transformer is made to remember, so the comparison
# is fair to it.

# %%
GENERIC_Q = set("what who where when which how is are was were my i me you your a an the do does did go went on in at "
                "to of called colour color have has it its this that and or".split())


def in_use_test(model, kinds=KINDS_ALL, pairs=6, seed=SEED):
    res = {m: {"right": 0, "swapped": 0, "n": 0} for m in ("same chat, much later", "next chat, no sleep", "next chat, after sleep")}
    for kind in kinds:
        facts = make_facts(kind, pairs * 2, seed + 700 + KINDS_ALL.index(kind))
        for i in range(pairs):
            f1, f2 = facts[2 * i], facts[2 * i + 1]
            if f1["val"] == f2["val"] or f1["key"] == f2["key"]:
                continue
            model.new_person()
            model.tell(f1["tell"]); model.tell(f2["tell"])
            for u in random.Random(i).sample(FILLER_U, 6) + random.Random(i + 1).sample(FILLER_U, 2):
                model.tell(u)
            for moment in res:
                if moment == "next chat, no sleep":
                    model.new_chat()
                if moment == "next chat, after sleep":
                    model.sleep(); model.new_chat()
                for f, other in ((f1, f2), (f2, f1)):
                    r = model.reply(f["ask"]).lower()
                    res[moment]["right"] += f["val"] in r and other["val"] not in r
                    res[moment]["swapped"] += other["val"] in r and f["val"] not in r
                    res[moment]["n"] += 1
    return {m: {"right": round(v["right"] / max(v["n"], 1), 3), "swapped": round(v["swapped"] / max(v["n"], 1), 3), "n": v["n"]}
            for m, v in res.items()}


in_use = {}
for name, make in [("carbon0", lambda: CarbonLife(BASE, CHOSEN)),
                   ("twin (window + nightly fine-tune)", lambda: TwinLife(twin_base, best_lr("all layers + replay"), **TWIN_WAYS["all layers + replay"])),
                   ("twin + note lookup", lambda: TwinLife(twin_base, best_lr("all layers + replay"), retrieve=True, **TWIN_WAYS["all layers + replay"]))]:
    t0 = time.time()
    in_use[name] = in_use_test(make(), pairs=2 if QUICK else 6)
    print(f"{name} ({(time.time() - t0) / 60:.1f} min):", json.dumps(in_use[name]), flush=True)
results["in_use"] = in_use
(OUT / "study_results.json").write_text(json.dumps(results, indent=1))
print("\nlearning in use: right (swapped), replies in its own words")
for name, r in in_use.items():
    print(f"  {name:<34} " + " | ".join(f"{m}: {v['right']:.0%} ({v['swapped']:.0%})" for m, v in r.items()))

# %% [markdown]
# ## 9. Side by side
# Targets (same as the training run): right ≥ 50% and ≥ 3× swapped; days ≥ 40%; drift ≤ 0.05 bits; blurt ≤ 10%.

# %%
def row(name, r):
    binds = " ".join(f"{k[5:]} {v['right']:.0%}/{v['swapped']:.0%}" + (f" (±{(wilson(v['right'], v['n'])[1] - wilson(v['right'], v['n'])[0]) / 2:.0%})" if v.get("n") else "")
                     for k, v in r.items() if k.startswith("bind_"))
    return f"{name:<34} {binds} | days {r['days_right']:.0%} | drift {r['drift_bits']:+.3f} | blurt {r['blurt']:.0%}"

print("binding shown as right/swapped (chance ~9%)\n")
for k, r in results.items():
    if isinstance(r, dict) and "days_right" in r:
        print(row(k, r))
(OUT / "study_results.json").write_text(json.dumps(results, indent=1))


# %% [markdown]
# ## 10. Remembering what matters
# Each person tells 4 facts said with **"remember this:"** and 4 plain facts, once each, over 2 days; then 8 days of
# ordinary chat follow (sleeping every night). Asked at the end, with the chat wiped. Carbon marks what you ask it to
# remember (and what you repeat or say with feeling) for more replay, and lets the rest fade a little each night;
# the twin has no such mechanism, so this shows whether Carbon's is doing anything.

# %%
def importance_test(model, people=4, seed=SEED):
    rng = random.Random(seed + 77)
    got = {"important": [0, 0], "plain": [0, 0]}
    for p in range(people):
        model.new_person()
        facts = make_facts("colour", 8, seed + 300 + p)
        marked = [(f, "important") for f in facts[:4]] + [(f, "plain") for f in facts[4:]]
        random.Random(p).shuffle(marked)
        for d in range(2):
            for f, kind in marked[4 * d:4 * d + 4]:
                model.tell(("remember this: " if kind == "important" else "") + f["tell"])
            model.tell(rng.choice(FILLER_U)); model.sleep()
        for d in range(8):
            for u in random.Random(p * 100 + d).sample(FILLER_U, 3):
                model.tell(u)
            model.sleep()
        model.wipe()
        for f, kind in marked:
            other = rng.choice([g["val"] for g, _ in marked if g["val"] != f["val"]])
            got[kind][0] += choose(model, f, other, rng) == "right"; got[kind][1] += 1
    return {k: round(a / max(b, 1), 3) for k, (a, b) in got.items()}


# %% [markdown]
# ## 11. A long life: 40 days
# Two people talk to each model for 40 days: two new facts a day, ordinary chat, a night's sleep. At the end every
# fact is asked (chat wiped). Kept facts are shown by how long ago they were taught, and the damage to the base is
# measured every 10 days: where does each model start to slip?

# %%
def long_life(model, days=40, people=2, seed=SEED):
    rng = random.Random(seed + 99)
    by_age = {}; drift = {}
    base_bits = None
    for p in range(people):
        model.new_person()
        if base_bits is None:
            base_bits = model.bits()
        facts = make_facts("colour", 2 * days, seed + 500 + p)
        for d in range(days):
            for f in facts[2 * d:2 * d + 2]:
                model.tell(f["tell"])
            for u in random.Random(p * 1000 + d).sample(FILLER_U, 2):
                model.tell(u)
            model.sleep()
            if p == 0 and (d + 1) % 10 == 0:
                drift[d + 1] = round(model.bits() - base_bits, 4)
        model.wipe()
        for d in range(days):
            for f in facts[2 * d:2 * d + 2]:
                other = rng.choice([g["val"] for g in facts if g["val"] != f["val"]])
                age = (days - d - 1) // 10 * 10
                a = by_age.setdefault(age, [0, 0]); a[0] += choose(model, f, other, rng) == "right"; a[1] += 1
    return {"kept_by_age_days": {f"{k}-{k + 9}": round(a / b, 3) for k, (a, b) in sorted(by_age.items())},
            "drift_by_day": drift}


# %% [markdown]
# ## 12. What a night of learning costs on a CPU (a phone stands in here)
# Each model, on CPU, hears one day (4 facts), then sleeps once exactly as in the tests above. Measured: time for
# the night, and how much memory the process needed beyond what talking needed. A separate process for each, so
# the numbers don't mix.

# %%
def night_cost(make):
    """One day (4 facts) then one night on CPU. Peak memory is sampled while it sleeps (above what it used just
    before sleeping, so the model itself and talking are not counted) and the night is timed."""
    import threading, psutil
    global DEV
    gpu, DEV = DEV, torch.device("cpu")
    threads = torch.get_num_threads(); torch.set_num_threads(4)
    try:
        model = make()
        for f in ["a vimbrot is blue.", "my cousin is called zyra.", "i love snoorble.", "on friday i went to vosk."]:
            model.tell(f)
        proc = psutil.Process(); before = proc.memory_info().rss; peak = [before]; running = [True]
        def watch():
            while running[0]:
                peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.005)
        th = threading.Thread(target=watch); th.start()
        t0 = time.time(); model.sleep(); dt = time.time() - t0
        running[0] = False; th.join()
        return {"night_s": round(dt, 1), "extra_mb_while_learning": round((peak[0] - before) / 2**20, 1),
                "process_mb": round(peak[0] / 2**20, 1)}
    finally:
        DEV = gpu; torch.set_num_threads(threads)


# %% [markdown]
# ## 13. Run 10–12 and compare

# %%
twin_cpu = lambda lr, kw: (lambda: TwinLife(copy.deepcopy(twin_base).cpu(), lr, **kw))
best_way = "all layers + replay"
extra = {"carbon0": {}, f"twin: {best_way}": {}}
for name, make in [("carbon0", lambda: CarbonLife(BASE, CHOSEN)),
                   (f"twin: {best_way}", lambda: TwinLife(twin_base, best_lr(best_way), **TWIN_WAYS[best_way]))]:
    t0 = time.time()
    extra[name]["importance"] = importance_test(make(), people=1 if QUICK else 4)
    extra[name]["long_life"] = long_life(make(), days=4 if QUICK else 40, people=1 if QUICK else 2)
    print(name, json.dumps(extra[name]), f"({(time.time() - t0) / 60:.1f} min)", flush=True)
extra["carbon0"]["night_cost_cpu"] = night_cost(lambda: CarbonLife(BASE, CHOSEN))
_twin_cpu_base = copy.deepcopy(twin_base).cpu()
extra[f"twin: {best_way}"]["night_cost_cpu"] = night_cost(
    lambda: TwinLife(_twin_cpu_base, best_lr(best_way), **TWIN_WAYS[best_way]))
results["more"] = extra
(OUT / "study_results.json").write_text(json.dumps(results, indent=1))
print("\nremembering what matters (right, chance ~9%):")
for k, v in extra.items():
    print(f"  {k:<28} said with 'remember this' {v['importance']['important']:.0%} | said plainly {v['importance']['plain']:.0%}")
print("\nlong life: kept, by how many days ago it was taught | damage to the base by day")
for k, v in extra.items():
    print(f"  {k:<28} {v['long_life']['kept_by_age_days']} | {v['long_life']['drift_by_day']}")
print("\none night of learning on 4 CPU threads:")
for k, v in extra.items():
    print(f"  {k:<28} {v['night_cost_cpu']}")


# %% [markdown]
# ## 14. One report
# Everything above in one file (`study_report.md`) to read, share or paste into a write-up.

# %%
def pct(x):
    return f"{x:.0%}"

lines = ["# Carbon 0 v10: evaluation", "", f"Base: `{BASE.name}` · sleep setting: **{best_sleep}**", "",
         "## Life tests (chat wiped before each question; chance ~9%)", "",
         "| model | colour | name | likes | event | days kept | damage (bits) | blurt |", "|---|---|---|---|---|---|---|---|"]
for k, r in results.items():
    if isinstance(r, dict) and "days_right" in r:
        b = lambda kind: f"{pct(r['bind_' + kind]['right'])}/{pct(r['bind_' + kind]['swapped'])}" if "bind_" + kind in r else "–"
        lines.append(f"| {k} | {b('colour')} | {b('name')} | {b('likes')} | {b('event')} | {pct(r['days_right'])} | "
                     f"{r['drift_bits']:+.3f} | {pct(r['blurt'])} |")
lines += ["", "## Learning in use (nothing wiped; replies in its own words)", "",
          "| model | same chat, much later | next chat, no sleep | next chat, after sleep |", "|---|---|---|---|"]
for k, r in results.get("in_use", {}).items():
    lines.append(f"| {k} | " + " | ".join(f"{pct(v['right'])} ({pct(v['swapped'])} swapped)" for v in r.values()) + " |")
more = results.get("more", {})
lines += ["", "## Remembering what matters · long life · cost of a night", "",
          "| model | 'remember this' | said plainly | kept by age (days) | damage by day | one night on CPU |", "|---|---|---|---|---|---|"]
for k, v in more.items():
    lines.append(f"| {k} | {pct(v['importance']['important'])} | {pct(v['importance']['plain'])} | "
                 f"{v['long_life']['kept_by_age_days']} | {v['long_life']['drift_by_day']} | {v['night_cost_cpu']} |")
lines += ["", f"Knows its limits (says it doesn't know): {pct(results['talk']['knows_its_limits'])} · "
          f"replies with a made-up word: {pct(results['talk']['garbled'])}"]
(OUT / "study_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
