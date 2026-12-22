#!/usr/bin/env python3
"""Carbon 0 (UnikAI Lab): minimum inference, on your own device.

    python carbon0_chat.py carbon0_device.pt [your-name]

Chat normally. /sleep moves today's chat into your own layer, /new starts a new chat, /forget starts over,
/quit saves and exits. Your Carbon (your layer + your memories) is saved in ~/.carbon0/<your-name>.pt and only
ever changes for you; the base file is only read. Built on the BIB-3 brain architecture: no backpropagation.
"""
import os, sys, json, time, math, random, glob, re
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import torch

torch.set_grad_enabled(False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789.,?!':;-\"()"
INDEX = {c: i for i, c in enumerate(ALPHABET)}
SEED = 0
# ## 2. The brain (BIB-3 for a body that hears and speaks text)
# Spec sections: 3.1 predictive cortex · 3.2 working memory · 3.3 forecast · 3.4 basal ganglia (actor, critic)
# · 3.5 hippocampus · 3.8 standing · 3.11 sleep. Striatum, cerebellum/imagination and drives are switched off
# in this body, as the spec allows.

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

# ## 8. Talking
# One body. While you speak it hears each symbol and learns (into your layer). On its turn the world says `b: `
# and it says one symbol per tick until a newline. Its voices: the **forecast**, the **recent** store (this chat),
# **lasting** memory (yours and its life's), and the **actor** (what dopamine taught it to prefer).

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



# how Carbon sleeps in life; the evaluation notebook (section 6a) says which is best: fading off kept the most
# over 5 days in the checks so far. Change here if the evaluation picks another.
LIFE = dict(night_fade=1.0, chat_dreams=160)   # the setting the v10 evaluation chose


def load_device(path):
    s = torch.load(path, map_location=DEV, weights_only=False)
    def full(x):
        if torch.is_tensor(x):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, (list, tuple)):
            return type(x)(full(y) for y in x)
        if isinstance(x, dict):
            return {a: full(y) for a, y in x.items()}
        return x
    s = full(s)
    k, v, sc, n = s["hippo"]
    s["hippo"] = (k, v, sc.half(), n)
    s["cfg"]["kept"] = max(len(v), 1)
    s["cfg"].update(LIFE)
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "carbon0_full.pt"
    torch.save(s, tmp)
    b = Brain.load(tmp)
    tmp.unlink()
    return b


def save_you(t, path):
    """Your Carbon: your layer (16-bit, forward synapses only; feedback copies them and is rebuilt on load; layers
    your Carbon never changed are skipped) and your memories."""
    b, u = t.b, t.b.cortex.user
    y = b.yours
    n = y.filled()
    W = {l: d.half() for l, d in enumerate(u["W"]) if d.abs().max() > 0}
    layer = {"W": W, "b": {l: u["b"][l].half() for l in W},
             "eW": {k: d.half() for k, d in u["eW"].items()}, "eb": {k: d.half() for k, d in u["eb"].items()}}
    torch.save({"layer": layer, "yours": (y.keys[:n].half().clone(), y.values[:n].clone(), y.scenes[:n].clone(), y.surprise[:n].half().clone(), y.count),
                "text": t.yours_text, "standing": (b.lasting.say, b.recent.say)}, path)


def load_you(t, path):
    b = t.b
    d = torch.load(path, map_location=DEV, weights_only=False)
    u, L = b.cortex.user, d["layer"]
    for l, w in L["W"].items():
        u["W"][l].copy_(w.float()); u["b"][l].copy_(L["b"][l].float())
        if l:
            u["B"][l].copy_(w.float())
    for k in u["eW"]:
        u["eW"][k].copy_(L["eW"][k].float()); u["eb"][k].copy_(L["eb"][k].float()); u["eB"][k].copy_(L["eW"][k].float())
    k, v, sc, sp, count = d["yours"]
    n = len(v)
    y = b.yours
    y.keys[:n], y.values[:n], y.scenes[:n], y.surprise[:n], y.count = k.float(), v, sc, sp.float(), count
    t.yours_text = d["text"]
    b.lasting.say, b.recent.say = d["standing"]


def pure(t):
    """Switch off every hand-written memory rule: no sentence lookup in what you said, no letter copying of your
    words, no forced "i don't know yet". What Carbon then says about you comes from its weights (learned in sleep)."""
    t.echo, t.unsure = 0.0, None
    t._copy = lambda heard=None: (None, 0.0)
    t.PERSONAL_Q = re.compile(r"(?!x)x")


if __name__ == "__main__":
    PURE = "--pure" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--pure"]
    base = sys.argv[1] if len(sys.argv) > 1 else "carbon0_device.pt"
    name = re.sub(r"[^a-z0-9_-]", "", (sys.argv[2] if len(sys.argv) > 2 else "me").lower()) or "me"
    store = Path.home() / ".carbon0"; store.mkdir(exist_ok=True)
    mine = store / f"{name}.pt"
    t0 = time.time()
    brain = load_device(base)
    t = Talker(brain, seed=random.randrange(10**6))
    t.new_user()
    if PURE:
        pure(t); print("(pure mode: memory rules off - Carbon answers from what sleep put in its weights)")
    if mine.exists():
        load_you(t, mine); print(f"(welcome back - your carbon loaded from {mine})")
    print(f"carbon 0 is ready ({time.time() - t0:.0f}s). /sleep /new /forget /quit")
    while True:
        try:
            msg = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            msg = "/quit"
        if not msg:
            continue
        if msg == "/quit":
            t.pause(); save_you(t, mine); print(f"(saved to {mine})"); break
        if msg == "/sleep":
            t.pause(); t.sleep(); save_you(t, mine); print("(carbon slept and saved)"); continue
        if msg == "/new":
            t.pause(); print("(new chat)"); continue
        if msg == "/forget":
            t.pause(); t.new_user()
            if mine.exists():
                mine.unlink()
            print("(forgotten - a fresh carbon)"); continue
        print("carbon:", t.turn(msg), flush=True)
