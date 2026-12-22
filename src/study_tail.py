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
