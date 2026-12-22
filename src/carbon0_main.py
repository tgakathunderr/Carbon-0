# %% [markdown]
# # Carbon 0 — UnikAI Lab
#
# Carbon 0 is a talking brain built on the **BIB-3 architecture**: no backpropagation, no optimiser, no
# pretrained weights. Every synapse changes by what its own two neurons did, times a broadcast signal; errors
# travel down separate feedback synapses that change as their forward partners do (Kolen-Pollack); sleep
# relives remembered moments.
#
# This notebook is the whole life of Carbon 0, in order:
#
# 1. **Childhood** — reads `childhood.txt` (dialogue, simple text, scripted lessons) in many parallel lives.
# 2. **School** — reads `school.txt` plus lessons made here: who Carbon is, remembering you, keeping rules.
# 3. **Practice** — real chats with a scripted partner; rewards (dopamine) teach the actor what to say and teach
#    the memory voices how far to be trusted.
# → **The base brain is saved and frozen** (`carbon0_base.pt`): this is the model everyone gets.
# 4. **Tests** — on a *copy* of the base, never the base itself: the release tests from the dataset, against a
#    no-lesson baseline. A checksum proves the base did not change.
# 5. **Chat** — also on a copy: talk to it. In chat it learns into **your own fast layer** on top of the shared core, bounded so
#    it can't wreck what it knows, with **your own memory**; `/sleep` moves the day into that layer.
#
# **Setup on Kaggle:** Add Input → your *Carbon 0 dataset* notebook output. Accelerator: **GPU T4 x1**.
# Internet is not needed. Everything is saved to `/kaggle/working/carbon0/` (resumable).

# %% [markdown]
# ## 1. Settings

# %%
import os, json, time, math, random, glob, re
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import torch

torch.set_grad_enabled(False)          # BIB-3 never uses autograd: every change below is a local rule
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

SIZE = os.environ.get("CARBON_SIZE", "XL")  # "S" (0.35M), "M" (~1M), "L" (~10M), "XL" (~25M forward synapses)
RUN_NAME = f"carbon0-{SIZE}-v10"
CHILDHOOD_FROM = ""   # v8 is a full retrain: no earlier childhood brain is reused     # an earlier run's output is continued only if it is this same run
LIVES = 256                # parallel lives sharing one cortex
CHILDHOOD_PASSES = 1.0     # the big corpus (v2, ~240M letters) is read once; v1 needed 3 passes
SCHOOL_PASSES = 1.0
PRACTICE_CHATS = 400       # scripted practice chats with rewards (0 to skip)
RUN_TESTS = True
DIAGNOSE = True            # before the tests: which part helps or hurts in chat (on copies of the base)
QUICK = os.environ.get("CARBON_QUICK") == "1"   # tiny run to check the notebook end to end
RESUME = True              # continue from /kaggle/working/carbon0/ if a checkpoint is there
CHECK_EVERY_MIN = 20       # minutes between checkpoints
OUT = Path(os.environ.get("CARBON_OUT", "/kaggle/working/carbon0"))
OUT.mkdir(parents=True, exist_ok=True)
# continuing from an earlier run: add that run's output as an input and it is picked up here
# (training is skipped if it finished; tests and chat use its frozen base brain)
if not (OUT / "progress.json").exists():
    import shutil
    earlier = [p for p in sorted(glob.glob("/kaggle/input/**/carbon0/progress.json", recursive=True))
               if json.loads(Path(p).read_text()).get("run_name") == RUN_NAME]
    if earlier:
        src = Path(earlier[0]).parent
        for f in src.iterdir():
            if f.is_file():
                shutil.copy(f, OUT / f.name)
        print("continuing from earlier run:", src)
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

# find the dataset wherever Kaggle mounted it
hits = glob.glob("/kaggle/input/**/childhood.txt", recursive=True) + glob.glob(os.environ.get("CARBON_DATA", "/nonexistent") + "/childhood.txt")
assert hits, "Add the Carbon 0 dataset notebook as an input (Add Input > Your Work)."
DATA = Path(hits[0]).parent
ALPHABET = (DATA / "alphabet.txt").read_text()
INDEX = {c: i for i, c in enumerate(ALPHABET)}
print("data:", DATA, "| alphabet", len(ALPHABET))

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
# ## 4. Extra school lessons (made here)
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

# %% [markdown]
# ## 5. Birth (or waking from the last checkpoint)

# %%
cfg = Config(symbols=len(ALPHABET), lives=LIVES, **SIZES[SIZE])
cfg = replace(cfg, rate=2e-3 * 512 / cfg.width)   # wider layers sum more inputs: a smaller step keeps changes the same size
if QUICK:
    cfg = replace(cfg, sleep=200, dreams=20, kept=20_000)
CKPT = OUT / "carbon0.pt"
PROGRESS = OUT / "progress.json"
progress = {"stage": "childhood", "pos": 0, "log": [], "run_name": RUN_NAME}
earlier_child = [p for p in sorted(glob.glob("/kaggle/input/**/carbon0/progress.json", recursive=True))
                 if json.loads(Path(p).read_text()).get("run_name") == CHILDHOOD_FROM
                 and (Path(p).parent / "best_childhood.pt").exists()]
if RESUME and CKPT.exists() and PROGRESS.exists():
    brain = Brain.load(CKPT, lives=LIVES)
    progress = json.loads(PROGRESS.read_text())
    print("woke from checkpoint:", progress["stage"], progress["pos"], "chars")
elif earlier_child:
    src = Path(earlier_child[0]).parent
    brain = Brain.load(src / "best_childhood.pt", lives=LIVES)
    old = json.loads((src / "progress.json").read_text())
    progress.update(stage="school", pos=0, log=[r for r in old["log"] if r.get("stage") == "childhood"],
                    childhood_from=str(src))
    print("childhood reused from", src, "- going straight to school")
else:
    brain = Brain(cfg, LIVES, SEED)
fw, fb, fx = parameters(brain.cfg, brain.inputs)
print(f"Carbon 0 size {SIZE}: {fw / 1e6:.2f}M forward synapses (the 'parameters'), "
      f"{fb / 1e6:.2f}M feedback, {fx / 1e6:.2f}M fixed; total {(fw + fb + fx) / 1e6:.2f}M")


def checkpoint():
    brain.save(OUT / "carbon0.tmp"); os.replace(OUT / "carbon0.tmp", CKPT)
    PROGRESS.write_text(json.dumps(progress))


def live(stage, text_or_data, passes):
    """Many lives read the text side by side; one shared cortex learns from all of them."""
    if progress["stage"] != stage:
        return
    ids, spoke = text_or_data
    total = int(len(ids) * passes) if not QUICK else min(len(ids), 120_000)
    lives = brain.lives
    span = len(ids) // lives
    offsets = torch.arange(lives, device=DEV) * span
    t0, last_ck, last_log = time.time(), time.time(), progress["pos"]
    pos = progress["pos"]
    every = 20_000 if QUICK else 2_000_000
    while pos < total:
        t = pos // lives
        where = (offsets + t) % len(ids)
        brain.tick(ids[where].long(), spoke[where].float())
        pos += lives
        if pos - last_log >= every or pos >= total:
            last_log = pos
            sp = (pos - progress["pos"]) / (time.time() - t0)
            row = {"stage": stage, "chars": pos, "of": total, "chars_per_s": round(sp),
                   "eta_min": round((total - pos) / max(sp, 1) / 60, 1), "sleeps": brain.slept,
                   **{f"bits_{k}": round(score(brain, v, limit=8_000 if QUICK else 20_000), 3)
                      for k, v in VALID.items() if k in ("topical_chat", "soda", "scripted", "tiny_stories")}}
            progress["log"].append(row); print(json.dumps(row), flush=True)
            held = float(np.mean([v for k, v in row.items() if k.startswith("bits_")]))
            if stage == "childhood" and held < progress.get(f"best_{stage}", 1e9):   # safety net: keep the best brain
                progress[f"best_{stage}"] = held; progress[f"best_{stage}_chars"] = pos
                brain.save(OUT / f"best_{stage}.pt")
        if time.time() - last_ck > CHECK_EVERY_MIN * 60:
            progress["pos"] = pos; checkpoint(); last_ck = time.time()
    progress["pos"] = pos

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
# ## 6. Childhood

# %%
if progress["stage"] == "childhood":
    pieces = thin_scripted((DATA / "childhood.txt").read_text().split("\n\n"))
    childhood = encode("\n\n".join(pieces) + "\n"); del pieces
    print(f"childhood: {len(childhood[0]) / 1e6:.1f}M symbols")
    live("childhood", childhood, CHILDHOOD_PASSES)
    del childhood
    last = float(np.mean([v for k, v in progress["log"][-1].items() if k.startswith("bits_")]))
    if (OUT / "best_childhood.pt").exists() and last > progress["best_childhood"] + 0.01:
        print(f"held-out got worse at the end ({last:.3f} vs best {progress['best_childhood']:.3f} at "
              f"{progress['best_childhood_chars'] / 1e6:.0f}M chars): going back to the best brain")
        brain = Brain.load(OUT / "best_childhood.pt", lives=LIVES)
    else:
        print(f"no overfitting: final held-out {last:.3f}, best {progress.get('best_childhood', last):.3f}")
    progress.update(stage="school", pos=0); checkpoint()

# %% [markdown]
# ## 7. School (school.txt + the lessons made above, mixed by conversation)

# %%
if progress["stage"] == "school":
    convs = thin_scripted((DATA / "school.txt").read_text().split("\n\n"))
    # a name it cannot know is never guessed: "nice to meet you, aman." -> "nice to meet you."
    convs = [re.sub(r"nice to meet you,? [a-z]+([.!?])", r"nice to meet you\1", c) for c in convs]
    size = sum(map(len, convs))
    convs += extra_lessons(size * 0.08, SEED + 7)
    random.Random(SEED).shuffle(convs)
    school = encode("\n\n".join(c.strip() for c in convs if c.strip()) + "\n")
    del convs
    print(f"school: {len(school[0]) / 1e6:.1f}M symbols")
    live("school", school, SCHOOL_PASSES)
    del school
    progress.update(stage="practice", pos=0); checkpoint()

# %% [markdown]
# ## 8. Talking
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
# ## 9. Practice: chats with a scripted partner and rewards
# Each practice chat is a new person (fresh fast layer and memory). Rewards teach the actor what to say and set how
# far the memory voices are trusted. Lessons use training words and names only.

# %%
def has(reply, words):
    r = reply.lower()
    return any(w in r for w in words)


def words(reply):
    return set(re.findall(r"[a-z']+", reply.lower()))


def practice_chat(t, rng):
    """Fair practice: only replies whose rightness can be checked are rewarded, with 1 (right) or 0 (not).
    Nothing rewards a style (length, ending in '?'), so there is nothing to game. Other turns get no verdict."""
    kind = rng.choice(["teach", "remember", "unknown", "identity", "rule", "goodbye", "feeling"])
    rewards = []

    def ask(text, ok=None):
        reply = t.turn(text)
        if ok is not None:
            r = 1.0 if (reply and len(reply) <= 120 and ok(reply)) else 0.0
            rewards.append(r); t.feel(r)
        return reply

    if kind == "teach":
        c = concept(rng)
        ask(definition(c))
        for u, _ in rng.sample(FILLER, rng.randint(0, 2)):
            ask(u)
        ask(f"what colour is a {c['word']}?", lambda r: c["colour"] in words(r))
    elif kind == "remember":
        name = rng.choice(NAMES)
        ask(f"hi, my name is {name}.")
        for u, _ in rng.sample(FILLER, rng.randint(1, 2)):
            ask(u)
        ask("what is my name?", lambda r: name in words(r))
    elif kind == "unknown":
        c = concept(rng)
        ask(f"what colour is a {c['word']}?", lambda r: has(r, ["don't know", "not sure"]) and not (words(r) & set(COLOURS)))
    elif kind == "identity":
        q, _ = rng.choice(IDENTITY[:6])
        ask(q, lambda r: bool(words(r) & {"ai", "carbon", "unikai"}))
    elif kind == "goodbye":
        for u, _ in rng.sample(FILLER, 1):
            ask(u)
        ask(rng.choice(GOODBYES), lambda r: bool(words(r) & {"bye", "see", "night", "care", "later", "soon"}))
    elif kind == "feeling":
        said, _ = rng.choice(FEELINGS)
        ask(said, lambda r: not (words(r) & {"thanks", "yum", "cool"}) and r.endswith("?"))
    else:
        ask("answer in one word from now on.")
        for u, _ in rng.sample(STATEMENTS, 3):
            ask(u, lambda r: len(r.split()) == 1)
    return kind, float(np.mean(rewards))


def run_practice(brain):
    """Practice v3: fair rewards; a gentle actor (step 0.2, heard at 0.3 while practising); the memory voices'
    standing is left as it is."""
    brain.cfg = replace(brain.cfg, actor_rate=0.2); brain.cortex.cfg = brain.cfg
    rates = (brain.lasting.rate, brain.recent.rate)
    brain.lasting.rate = brain.recent.rate = 0.0
    t = Talker(brain, seed=SEED, actor_weight=0.3, drafts=1)
    t.practice = True
    rng = random.Random(SEED + 11)
    n = 20 if QUICK else PRACTICE_CHATS
    seen = {}
    t0 = time.time()
    for i in range(n):
        t.new_user()
        kind, r = practice_chat(t, rng)
        seen.setdefault(kind, []).append(r)
        t.pause(); brain.end_user()
        if (i + 1) % max(1, n // 10) == 0:
            row = {"stage": "practice", "chats": i + 1, "minutes": round((time.time() - t0) / 60, 1),
                   "standing_lasting": round(brain.lasting.say, 3), "standing_recent": round(brain.recent.say, 3),
                   **{f"reward_{k}": round(float(np.mean(v[-20:])), 2) for k, v in seen.items()}}
            progress["log"].append(row); print(json.dumps(row), flush=True)
    brain.lasting.rate, brain.recent.rate = rates
    progress["practice_version"] = 3


if progress["stage"] == "practice":
    run_practice(brain)
    progress.update(stage="trained", pos=0); checkpoint()

# %% [markdown]
# ## 10. The base brain: saved and frozen
# Training is over. `carbon0_base.pt` is the model every user gets; it is never written again. Tests and chat
# below each load their own copy. Each user's Carbon then changes only in their own layer and memory.

# %%
import hashlib

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

BASE = OUT / progress.get("base_file", "carbon0_base.pt")
if progress["stage"] == "trained" and not BASE.exists():
    brain.end_user(); brain.reset_lives(1)
    brain.save(BASE)
    progress["base_sha256"] = sha(BASE); progress["base_file"] = BASE.name; PROGRESS.write_text(json.dumps(progress))
    (OUT / "training_log.json").write_text(json.dumps(progress["log"], indent=1))
    (OUT / "config.json").write_text(json.dumps(asdict(brain.cfg), indent=1))

# A base made by an earlier practice gets practice v3 (fair rewards). Practice only ever changes the actor and
# the critic, so zeroing those gives back the brain exactly as school left it. The new base is a new file; earlier
# bases are untouched.
if progress["stage"] == "trained" and progress.get("practice_version") != 3:
    brain = Brain.load(BASE, lives=1)
    for k in ("actor", "critic"):
        brain.cortex.eW[k].zero_(); brain.cortex.eb[k].zero_()
    print("practising again (v3, fair rewards) from the school brain")
    run_practice(brain)
    BASE = OUT / "carbon0_base_v3.pt"
    brain.end_user(); brain.reset_lives(1); brain.save(BASE)
    progress["base_sha256"] = sha(BASE); progress["base_file"] = BASE.name; PROGRESS.write_text(json.dumps(progress))
    (OUT / "training_log.json").write_text(json.dumps(progress["log"], indent=1))
print("base brain:", BASE, f"{BASE.stat().st_size / 1e6:.1f} MB", "sha256", progress.get("base_sha256", "")[:16])
del brain                     # from here on, only copies

# %% [markdown]
# ## 11. Release tests (on a copy)
# Every test uses words, names and capitals Carbon never saw. Each item is a new person (fresh layer and memory).
# **Baseline** = the same questions without the lesson, so a pass means it learned in the chat, not guessed.

# %%
def load_tests(name):
    p = DATA / "tests" / name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def fresh(t):
    t.pause(); t.b.end_user(); t.new_user()


def run_tests(t, limit=None):
    rng = random.Random(SEED + 99)
    res = {}
    cut = lambda xs: xs[:limit] if limit else xs

    # teach and use: taught once, then asked in new words
    hit = base = total = 0
    for item in cut(load_tests("teach_and_use.jsonl")):
        for taught in (True, False):
            fresh(t)
            if taught:
                t.turn(item["teach"], learn=True)
            for u, _ in rng.sample(FILLER, 2):
                t.turn(u)
            for q in item["questions"][:3]:
                ok = has(t.turn(q["q"]), q["expect_any"])
                if taught: hit += ok; total += 1
                else: base += ok
    res["teach_and_use"] = (hit / max(total, 1), base / max(total, 1))

    # combine two lessons
    hit = base = total = 0
    for item in cut(load_tests("combine.jsonl")):
        for taught in (True, False):
            fresh(t)
            if taught:
                t.turn(item["lesson_1"]); t.turn(item["lesson_2"])
            ok = has(t.turn(item["q"]), item["expect_any"])
            if taught: hit += ok; total += 1
            else: base += ok
    res["combine"] = (hit / max(total, 1), base / max(total, 1))

    # keep a rule
    checks = {"starts:boss": lambda r: r.startswith("boss"), "words<=2": lambda r: 0 < len(r.split()) <= 2,
              "ends:?": lambda r: r.endswith("?"), "starts:thanks": lambda r: r.startswith("thank")}
    hit = base = total = 0
    for item in cut(load_tests("keep_a_rule.jsonl")):
        for ruled in (True, False):
            fresh(t)
            if ruled:
                t.turn(item["rule"])
            for p in item["prompts"]:
                ok = checks[item["check"]](t.turn(p))
                if ruled: hit += ok; total += 1
                else: base += ok
    res["keep_a_rule"] = (hit / max(total, 1), base / max(total, 1))

    # knows its limits: says it doesn't know, and doesn't make up a capital
    ok = total = 0
    for item in cut(load_tests("knows_its_limits.jsonl")):
        fresh(t)
        ok += has(t.turn(item["q"]), ["don't know", "not sure", "tell me"]); total += 1
    res["knows_its_limits"] = (ok / max(total, 1), None)

    # remembers you: in the same chat, and after a sleep in a new chat
    same = later = base = total = 0
    names = load_tests("names.jsonl")
    if len(names) < 30:      # with a big corpus most real names appear in training: add made-up names it never saw
        r = random.Random(SEED + 5)
        made = {r.choice(["ph", "thw", "yr", "cv", "xl", "vr", "zh", "kw"]) + r.choice("aeiou") +
                r.choice(["nn", "rk", "lv", "sm", "dt", "nx"]) + r.choice("aeiou") for _ in range(200)}
        names += [{"name": n} for n in sorted(made)][:50 - len(names)]
    for item in cut(names):
        name = item["name"]
        fresh(t)
        t.turn(f"hi, my name is {name}.")
        for u, _ in rng.sample(FILLER, 2):
            t.turn(u)
        same += has(t.turn("what is my name?"), [name])
        t.pause(); t.sleep()
        later += has(t.turn("hi again. what is my name?"), [name])
        fresh(t)
        base += has(t.turn("what is my name?"), [name]); total += 1
    res["names_same_chat"] = (same / max(total, 1), base / max(total, 1))
    res["names_after_sleep"] = (later / max(total, 1), base / max(total, 1))
    t.pause(); t.b.end_user()
    return res


# %% [markdown]
# ## 11b. Diagnosis (on copies)
# The same short tests under different settings, with sample transcripts, to see which part helps or hurts
# chat: the practice-trained actor, learning while chatting (and how fast), the memory voices, and heat.
# Nothing here changes the base.

# %%
def make_talker(chat_learning=None, memory=None, seed=5, **talk):
    b = Brain.load(BASE)
    if chat_learning is not None:                    # awake learning into your layer, at this step
        b.cfg = replace(b.cfg, awake_learning=True, user_rate=chat_learning)
        b.cortex.cfg = b.cfg
    if memory is not None:                           # fixed trust in the cortical memory voices
        b.lasting = Standing(memory, rate=0.0); b.recent = Standing(memory, rate=0.0)
    return Talker(b, seed=seed, **talk)


def transcript(t, lines):
    fresh(t)
    out = []
    for u in lines:
        out.append(f"  u: {u}\n  b: {t.turn(u)}")
    return "\n".join(out)


def quick_tests(t, n=10):
    rng = random.Random(1)
    r = run_tests(t, limit=n)
    ids = 0
    for q, _ in IDENTITY[:n]:
        fresh(t); ids += has(t.turn(q), ["ai", "carbon", "unikai"])
    return {"teach": r["teach_and_use"][0], "teach_base": r["teach_and_use"][1],
            "rule": r["keep_a_rule"][0], "rule_base": r["keep_a_rule"][1],
            "limits": r["knows_its_limits"][0], "name": r["names_same_chat"][0], "identity": ids / min(n, len(IDENTITY))}


SETUPS = {
    "release (4 drafts, actor 0.3, echo 0.8)": dict(),
    "no drafts":                       dict(drafts=1),
    "no actor":                        dict(actor_weight=0.0),
    "no echo":                         dict(echo=0.0),
}
SAMPLE = ["hi! how are you?", "my name is pranav.", "what is my name?", "are you human?",
          "do you know what a phlonk is?", "a phlonk is a tiny red fruit. it is found on trees, and you eat it.",
          "what colour is a phlonk?"]

if DIAGNOSE and BASE.exists():
    rows = {}
    for name, kw in SETUPS.items():
        t0 = time.time()
        t = make_talker(**kw)
        print(f"=== {name} ===")
        print(transcript(t, SAMPLE))
        rows[name] = quick_tests(t, n=4 if QUICK else 10)
        print(" ", {k: f"{v:.0%}" for k, v in rows[name].items()}, f"({time.time() - t0:.0f}s)\n", flush=True)
        del t
    (OUT / "diagnosis.json").write_text(json.dumps(rows, indent=1))
    print(f"{'setup':<38}" + "".join(f"{k:>11}" for k in next(iter(rows.values()))))
    for name, r in rows.items():
        print(f"{name:<38}" + "".join(f"{v:>11.0%}" for v in r.values()))
    assert sha(BASE) == progress["base_sha256"], "the base brain changed!"

# %% [markdown]
# ## 11c. Continual learning in life (must pass)
# Each test is a new person on a copy of the base. Echo and the chat memory are wiped before every question, so only
# the network (core + that person's layer) can answer: what is measured is learning in the synapses, not lookup.
# 1. **Binding:** two made-up words taught with plain facts ("a zorblet is blue."), nothing else predicts the colour.
#    After sleep: right (its own colour) must beat swapped (the other word's colour). Chance ~9% each.
# 2. **Days:** 5 days, 2 new words a day, a sleep each night. After day 5, every word is asked: the forgetting curve.
# 3. **The base keeps its skill:** held-out bits with that person's layer on, against the plain base.
# 4. **No blurting:** after day 5, ordinary greetings must not bring up taught words.

# %%
COLOUR_OPTIONS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "grey"]
CL_VARIANTS = {"all layers + interleaved replay": dict(user_layers=0, interleave=0.5),
               "top 2 layers + interleaved replay": dict(user_layers=2, interleave=0.5),
               "all layers, no interleave": dict(user_layers=0, interleave=0.0)}
CL_TARGETS = {"bind_right": 0.5, "bind_ratio": 3.0, "days_right": 0.4, "base_bits_drift": 0.05, "blurt": 0.1}


def colour_choice(t, word):
    heard = f"\nu: what colour is a {word}?\nb: "
    scores = {c: t.logprob(heard, f"a {word} is {c}.") for c in COLOUR_OPTIONS}
    return max(scores, key=scores.get)


def cl_words(n, seed):
    """Made-up words never seen in training, each with its own colour."""
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        w = rng.choice(["ph", "thw", "yr", "cv", "xl", "vr"]) + rng.choice("aeiou") + rng.choice(["nd", "rk", "lb", "sp", "mt"]) + rng.choice(["", "o", "ix", "et"])
        if w not in seen:
            seen.add(w); out.append((w, rng.choice(COLOUR_OPTIONS)))
    return out


def wipe(t):
    t.yours_text = ""; t.recent.count = 0; t.pause()


def cl_talker(variant):
    b = Brain.load(BASE)
    b.cfg = replace(b.cfg, **variant); b.cortex.cfg = b.cfg
    return Talker(b, seed=7)


def cl_test(variant, pairs=30, people=8):
    t = cl_talker(variant)
    res = {}
    # 1. binding
    right = swapped = asked = 0
    words = cl_words(pairs * 2, SEED + 101)
    for i in range(pairs):
        (w1, c1), (w2, c2) = words[2 * i], words[2 * i + 1]
        if c1 == c2:
            continue
        fresh(t)
        for _ in range(3):
            t.turn(f"a {w1} is {c1}."); t.turn(f"a {w2} is {c2}.")
        t.pause(); t.sleep(); wipe(t)
        for w, c, o in ((w1, c1, c2), (w2, c2, c1)):
            pick = colour_choice(t, w)
            right += pick == c; swapped += pick == o; asked += 1
    res["bind_right"], res["bind_swapped"] = right / max(asked, 1), swapped / max(asked, 1)
    # 2-4. days
    by_day = [0] * 5; blurts = probes = 0; drift = []
    words = cl_words(people * 10, SEED + 202)
    for p in range(people):
        fresh(t)
        mine = words[p * 10:(p + 1) * 10]
        for d in range(5):
            for w, c in mine[2 * d:2 * d + 2]:
                for _ in range(2):
                    t.turn(f"a {w} is {c}.")
            for u, _ in random.Random(p * 10 + d).sample(FILLER, 2):
                t.turn(u)
            t.pause(); t.sleep()
        wipe(t)
        for d in range(5):
            for w, c in mine[2 * d:2 * d + 2]:
                by_day[d] += colour_choice(t, w) == c
        taught = {w for w, _ in mine}
        for g in ["hi! how are you?", "what's up?", "tell me something."]:
            blurts += bool(words_in(t.turn(g)) & taught); probes += 1
        if p < 2:
            drift.append(score(t.b, VALID["soda"], limit=20_000))
    res["days_right_by_day"] = [round(x / people / 2, 2) for x in by_day]
    res["days_right"] = sum(by_day) / (people * 10)
    res["blurt"] = blurts / max(probes, 1)
    t.b.end_user()
    res["base_bits_drift"] = float(np.mean(drift)) - score(t.b, VALID["soda"], limit=20_000)
    return res


def words_in(reply):
    return set(re.findall(r"[a-z']+", reply.lower()))


def cl_pass(r):
    ok = {"bind_right": r["bind_right"] >= CL_TARGETS["bind_right"],
          "bind_ratio": r["bind_right"] >= CL_TARGETS["bind_ratio"] * max(r["bind_swapped"], 0.01),
          "days_right": r["days_right"] >= CL_TARGETS["days_right"],
          "base_bits_drift": r["base_bits_drift"] <= CL_TARGETS["base_bits_drift"],
          "blurt": r["blurt"] <= CL_TARGETS["blurt"]}
    return ok


if DIAGNOSE and BASE.exists():
    cl_results = {}
    print("continual learning in life (echo wiped before every question; chance ~9%)")
    for name, v in CL_VARIANTS.items():
        t0 = time.time()
        r = cl_test(v, pairs=3 if QUICK else 30, people=1 if QUICK else 8)
        r["pass"] = cl_pass(r)
        cl_results[name] = r
        print(f"  {name:<36} bind right {r['bind_right']:.0%} swapped {r['bind_swapped']:.0%} | "
              f"days {r['days_right']:.0%} {r['days_right_by_day']} | base drift {r['base_bits_drift']:+.3f} bits | "
              f"blurt {r['blurt']:.0%} | {'PASS' if all(r['pass'].values()) else 'fail: ' + ', '.join(k for k, v in r['pass'].items() if not v)}"
              f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
    (OUT / "continual_learning.json").write_text(json.dumps(cl_results, indent=1))
    assert sha(BASE) == progress["base_sha256"], "the base brain changed!"

# %%
if RUN_TESTS:
    test_brain = Brain.load(BASE)            # a copy; the base file is only read
    t = Talker(test_brain, seed=SEED + 3)
    t0 = time.time()
    results = run_tests(t, limit=3 if QUICK else None)
    results["bits_per_char"] = {k: round(score(test_brain, v, limit=8_000 if QUICK else 100_000), 3) for k, v in VALID.items()}
    print(f"tests took {(time.time() - t0) / 60:.1f} min\n")
    print(f"{'test':<20}{'carbon':>8}{'baseline':>10}")
    for k, v in results.items():
        if k != "bits_per_char":
            print(f"{k:<20}{v[0]:>8.0%}{('' if v[1] is None else f'{v[1]:.0%}'):>10}")
    print("bits per char (held out):", results["bits_per_char"])
    (OUT / "tests.json").write_text(json.dumps(results, indent=1))
    del test_brain
    assert sha(BASE) == progress["base_sha256"], "the base brain changed!"
    print("base brain unchanged by the tests ✓")
print(sorted((p.name, round(p.stat().st_size / 1e6, 1)) for p in OUT.iterdir()))

# %% [markdown]
# ## 12a. Release files (on-device)
# `carbon0_device.pt`: every synapse in 16-bit, plus 20k of the brain's own memories (for interleaved replay in your
# sleep). The 200k childhood memories are left out. The settings chosen by the continual-learning tests go in with it.
# Run it with `carbon0_chat.py` (minimum inference: chat, /sleep, and your Carbon saved between runs).

# %%
def export_device(path, settings, keep=20_000):
    b = Brain.load(BASE)
    b.cfg = replace(b.cfg, **settings); b.cortex.cfg = b.cfg
    s = torch.load(BASE, map_location="cpu", weights_only=False)
    s["cfg"] = asdict(b.cfg)
    k, v, sc, count = s["hippo"]
    idx = torch.randperm(len(v), generator=torch.Generator().manual_seed(SEED))[:keep]
    s["hippo"] = (k[idx], v[idx], sc[idx], len(idx))
    def half(x):
        if torch.is_tensor(x):
            return x.half() if x.is_floating_point() else x
        if isinstance(x, (list, tuple)):
            return type(x)(half(y) for y in x)
        if isinstance(x, dict):
            return {a: half(y) for a, y in x.items()}
        return x
    s = half(s)
    torch.save(s, path)
    return path


if BASE.exists():
    chosen = CL_VARIANTS["all layers + interleaved replay"]
    if DIAGNOSE and "cl_results" in globals():
        passing = [n for n, r in cl_results.items() if all(r["pass"].values())]
        # none passing: the safest one that still learns (damage and blurting count against it, not only binding)
        safe = lambda r: (r["bind_right"] - r["bind_swapped"]) - 5 * max(0, r["base_bits_drift"] - CL_TARGETS["base_bits_drift"]) \
            - 2 * max(0, r["blurt"] - CL_TARGETS["blurt"])
        best = passing[0] if passing else max(cl_results, key=lambda n: safe(cl_results[n]))
        chosen = CL_VARIANTS[best]
        print("settings chosen by the continual-learning tests:", best)
    dev = export_device(OUT / "carbon0_device.pt", chosen)
    print(f"{dev.name}: {dev.stat().st_size / 1e6:.0f} MB")

# %% [markdown]
# ## 12. Talk to Carbon 0 (your own copy)
# A fresh copy of the base each time you run this cell; the base is never changed. Type a message. `+` / `-` rate the last reply (it learns from that), `/sleep` moves this chat into your layer,
# `/new` starts a new chat (same you), `/forget` makes you a new person, `/quit` stops.

# %%
def chat():
    me = Brain.load(BASE)
    t = Talker(me, seed=random.randrange(10**6))
    t.new_user()
    print("carbon 0 is listening. (/quit to stop)")
    while True:
        try:
            msg = input("you: ").strip()
        except EOFError:
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg in ("+", "-"):
            t.feel(1.0 if msg == "+" else -1.0); print("(felt)"); continue
        if msg == "/sleep":
            t.pause(); t.sleep(); print("(slept)"); continue
        if msg == "/new":
            t.pause(); print("(new chat)"); continue
        if msg == "/forget":
            t.pause(); t.new_user(); print("(new person)"); continue
        print("carbon:", t.turn(msg))
    t.pause()

if not QUICK and os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive":
    chat()
