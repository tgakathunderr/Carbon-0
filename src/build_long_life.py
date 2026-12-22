import ast, json
K = "/home/claude/carbon/kaggle/"
chat = open(K + "carbon0_chat.py").read()
st = open(K + "study_tail.py").read()
WANT = ["has","words_in","cl_names","COLOURS_C","RELS","DAYS","make_facts","choose","FILLER_U","GREETINGS","KINDS_ALL",
        "CarbonLife","wilson","life_test","in_use_test"]
got = {}
for n in ast.parse(st).body:
    name = getattr(n, "name", None) or (n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None)
    if name in WANT:
        got[name] = "\n".join(st.splitlines()[n.lineno - 1:n.end_lineno])
missing = set(WANT) - set(got); assert not missing, missing
defs = "\n\n\n".join(got[w] for w in WANT if w != "CarbonLife")

setup = r'''
import glob, json, os, random, re, time, zipfile
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
from carbon0_chat import *

QUICK = os.environ.get("QUICK") == "1"          # only for a smoke test; leave off
SEED = 0
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("CARBON_OUT", "."))
ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")

def find_weights():
    found = []
    for p in sorted(glob.glob(ROOT + "/**/carbon0*device*", recursive=True)):
        p = Path(p)
        if p.is_dir() and (p / "data.pkl").exists():      # Kaggle sometimes unpacks a .pt into a folder
            out = OUT / f"weights_{len(found)}.pt"
            with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        z.write(f, "carbon0_device/" + str(f.relative_to(p)))
            found.append(out)
        elif p.is_file() and p.suffix in (".pt", ".zip"):
            found.append(p)
    for p in found:                                       # v10 is the one with word memory
        if torch.load(p, map_location="cpu", weights_only=False)["cfg"].get("word_dim", 0):
            return p
    raise SystemExit("Add your carbon-0-v10 training notebook as an input (it holds carbon0_device.pt).")

BASE = find_weights(); print("brain:", BASE)
hits = glob.glob(ROOT + "/**/valid_soda.txt", recursive=True)
assert hits, "Add the dataset notebook (carbon-0-dataset-bigger) as an input."
LUT = np.full(128, INDEX[" "], np.uint8)
for c, i in INDEX.items():
    LUT[ord(c)] = i; LUT[ord(c.upper())] = i
def encode(text):
    ids = LUT[np.frombuffer(text.encode("ascii", "ignore"), np.uint8)]
    spoke = np.zeros(len(ids), np.uint8); pos = 0
    for line in text.split("\n"):
        if line.startswith("b: "):
            spoke[pos + 3:pos + len(line) + 1] = 1
        pos += len(line) + 1
    return torch.tensor(ids, device=DEV), torch.tensor(spoke[:len(ids)], device=DEV)
VALID_SODA = encode(Path(hits[0]).read_text())

def score(brain, data, lives=32, limit=20_000):
    """Bits per symbol on held-out general chat, learning nothing (lower is better)."""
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
print("device:", DEV)
'''

harness = defs + r'''


class CarbonLife:
    def __init__(self, settings):
        b = load_device(BASE)
        b.cfg = replace(b.cfg, **settings); b.cortex.cfg = b.cfg
        self.t = Talker(b, seed=7)
    def new_person(self):
        self.t.pause(); self.t.b.end_user(); self.t.new_user()
    def tell(self, text):
        return self.t.turn(text)
    reply = tell
    def sleep(self):
        self.t.pause(); self.t.sleep()
    def wipe(self):
        self.t.yours_text = ""; self.t.recent.count = 0; self.t.pause()
    def new_chat(self):
        self.t.pause()
    def logprob(self, question, answer):
        return self.t.logprob(f"\nu: {question}\nb: ", answer)
    def bits(self):
        return score(self.t.b, VALID_SODA, limit=2_000 if QUICK else 20_000)


def long_life(model, days, people, ablate=False, seed=SEED):
    """Two new facts a day, ordinary chat, a night's sleep. At the end the chat and the saved text are wiped and
    every fact is asked. Same facts and order as the eval notebook, so the numbers compare."""
    rng = random.Random(seed + 99)
    by_age, drift, right, total, base_bits = {}, {}, 0, 0, None
    parts = {"layer only": 0, "stored memories only": 0}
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
            if p == 0 and (d + 1) % 5 == 0:
                drift[d + 1] = round(model.bits() - base_bits, 4)
        model.wipe()
        asks = []
        for d in range(days):
            for f in facts[2 * d:2 * d + 2]:
                other = rng.choice([g["val"] for g in facts if g["val"] != f["val"]])
                asks.append((f, other))
                age = (days - d - 1) // 10 * 10
                a = by_age.setdefault(age, [0, 0]); ok = choose(model, f, other, rng) == "right"
                a[0] += ok; a[1] += 1; right += ok; total += 1
        if ablate:
            b = model.t.b; y = b.yours; n = y.count; layer = b.cortex.user
            def count():
                r = random.Random(7)
                return sum(choose(model, f, o, r) == "right" for f, o in asks)
            y.count = 0; parts["layer only"] += count(); y.count = n
            b.cortex.new_user(); parts["stored memories only"] += count(); b.cortex.user = layer
    out = {"right": round(right / total, 3), "n": total,
           "kept_by_age_days": {f"{k}-{k + 9}": round(a / b, 3) for k, (a, b) in sorted(by_age.items())},
           "drift_by_day": drift, "drift": drift[max(drift)] if drift else 0.0}
    if ablate:
        out.update({k: round(v / total, 3) for k, v in parts.items()})
    return out
'''

screen = r'''
# user_bound = how large the per-user layer may grow (share of the base's size). user_layers 0 = all 6 layers.
COMMON = dict(interleave=0.5, night_fade=1.0, chat_dreams=4 if QUICK else 160)
def setting(bound, layers):
    return dict(COMMON, user_bound=bound, user_layers=layers)
GRID = {"shipped (0.15, top 2)": setting(0.15, 2), "0.3, top 2": setting(0.3, 2), "0.6, top 2": setting(0.6, 2),
        "1.2, top 2": setting(1.2, 2), "0.6, all layers": setting(0.6, 0)}
if QUICK:
    GRID = {k: GRID[k] for k in list(GRID)[:2]}
results = {"screen": {}}
def save():
    (OUT / "longlife_results.json").write_text(json.dumps(results, indent=1))
for name, st in GRID.items():
    t0 = time.time()
    r = long_life(CarbonLife(st), days=2 if QUICK else 15, people=1 if QUICK else 2, ablate=name.startswith("shipped"))
    results["screen"][name] = r; save()
    print(f"{name}: right {r['right']:.0%} of {r['n']} | damage {r['drift']:+.3f} bits | {(time.time()-t0)/60:.1f} min", flush=True)
    if "layer only" in r:
        print(f"    layer only {r['layer only']:.0%}, stored memories only {r['stored memories only']:.0%}")

DAMAGE_LIMIT = 0.05
safe = [k for k, r in results["screen"].items() if r["drift"] <= DAMAGE_LIMIT] or [min(results["screen"], key=lambda k: results["screen"][k]["drift"])]
BEST = max(safe, key=lambda k: results["screen"][k]["right"])
results["best"] = BEST; save()
print("\nwinner (most kept with damage <= +0.05 bits):", BEST)
'''

full40 = r'''
results["long_40_days"] = long_life(CarbonLife(GRID[BEST]), days=4 if QUICK else 40, people=1 if QUICK else 2)
save()
r = results["long_40_days"]
print("kept by age (days old):", r["kept_by_age_days"])
print("damage by day:", r["drift_by_day"])
'''

fulltests = r'''
t0 = time.time()
results["life"] = life_test(CarbonLife(GRID[BEST]), pairs=2 if QUICK else 30, people=1 if QUICK else 8); save()
print(f"life tests done in {(time.time()-t0)/60:.1f} min")
t0 = time.time()
results["in_use"] = in_use_test(CarbonLife(GRID[BEST]), pairs=2 if QUICK else 6); save()
print(f"in-use test done in {(time.time()-t0)/60:.1f} min")
'''

table = r'''
# "before" and the Transformer are the numbers from your finished v10 eval run (same tests, same seeds).
L, r, u = results["life"], results["long_40_days"], results["in_use"]
rows = [("colour bound right/swapped", "98/2", f"{L['bind_colour']['right']:.0%}/{L['bind_colour']['swapped']:.0%}", "95/5"),
        ("name", "83%", f"{L['bind_name']['right']:.0%}", "100%"),
        ("likes", "97%", f"{L['bind_likes']['right']:.0%}", "100%"),
        ("event", "67%", f"{L['bind_event']['right']:.0%}", "100%"),
        ("5 days", "75%", f"{L['days_right']:.0%}", "96%"),
        ("blurt", "4%", f"{L['blurt']:.0%}", "-"),
        ("damage, 5-day test", "+0.024", f"{L['drift_bits']:+.3f}", "+0.044")]
ages = {"0-9": ("17.5%", "60%"), "10-19": ("15%", "70%"), "20-29": ("32.5%", "72.5%"), "30-39": ("25%", "70%")}
for k, v in r["kept_by_age_days"].items():
    old, twin = ages.get(k, ("-", "-"))
    rows.append((f"kept, {k} days old", old, f"{v:.0%}", twin))
rows.append(("damage, day 40", "+0.030", f"{r['drift']:+.3f}", "+0.052"))
for m, v in u.items():
    rows.append((f"in use: {m}", "100%", f"{v['right']:.0%}", "-"))
lines = [f"Setting: {BEST}", "", "| test | Carbon before | Carbon now | Transformer |", "|---|---|---|---|"]
lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
report = "\n".join(lines)
(OUT / "longlife_report.md").write_text(report); print(report)
'''

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = [md("""# Carbon 0: keeping memories for longer (full test)
No training. The base brain is unchanged; only how large each user's layer may grow is varied.

1. **Add Input** → your `carbon-0-v10` training notebook and `carbon-0-dataset-bigger`.
2. **Accelerator: GPU.** Then **Save Version → Save & Run All**.
3. Send back the last table (or the whole log).

Steps: screen 5 settings over 15 days → pick the winner → 40 days, life tests and in-use test on the winner."""),
    code("%%writefile carbon0_chat.py\n" + chat), md("## Setup"), code(setup), md("## Tests"), code(harness),
    md("## 1. Screen the settings (15 days, 2 people)"), code(screen), md("## 2. The winner over 40 days"), code(full40),
    md("## 3. Life tests and in-use test on the winner"), code(fulltests), md("## 4. Before and after"), code(table)]
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
           "nbformat": 4, "nbformat_minor": 5}, open("carbon0_longlife.ipynb", "w"), indent=1)
open("chat_part.py", "w").write(chat)
open("run_smoke.py", "w").write("\n".join([setup, harness, screen, full40, fulltests, table]))
print("ok")
