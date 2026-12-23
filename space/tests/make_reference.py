"""Numbers from the original Python model, for the tests to compare the browser port with.

    python tests/make_reference.py <folder with carbon0_chat.py and carbon0_device.pt>
"""
import json, random, sys
from pathlib import Path
import numpy as np
import torch
HERE, MODEL = Path(__file__).resolve().parent, Path(sys.argv[1])
sys.path.insert(0, str(MODEL))
import carbon0_chat as c

DREAMS = 20
b = c.load_device(MODEL / "carbon0_device.pt")
t = c.Talker(b, seed=1); t.new_user()
out = {"codes": {"lex": {r: b.lex_codes[r].tolist() for r in (0, 5, 777, 32767)},
                 "word": {r: b.word_codes[r].tolist() for r in (1, 4242, 65535)}}}

lines = ["hello! how are you?", "a zorblet is green.", "my sister is called nira.", "i love rainy days.", "a zorblet is green."]
out["lines"], out["hear"] = lines, []
def take():
    return {"odds": b.last[2][0].tolist(), "key": b.last[3][0].tolist(), "heard": t._heard(t.voices).tolist(),
            "actor": b.cortex.end("actor", b.last[0][-1])[0].tolist()}
for line in lines:
    t._surp = []
    t.hear("u: " + line + "\n"); surp = t._surp; t._surp = None
    got = take(); got["surprise"] = surp; got["words"] = t._new_words(line, surp)
    t.hear("b: "); t._speak(100, True, forced="ok, that is nice.\n")
    got["after"] = take(); out["hear"].append(got)
out["stored"] = b.yours.count

rng = np.random.default_rng(0); n = b.yours.filled(); batch = min(256, n); picks = []
def multinomial(w, k, **_):
    picks.append({"yours": rng.integers(0, n, k).tolist()}); return torch.tensor(picks[-1]["yours"])
def randint(lo, hi, size, **_):
    picks[-1]["core"] = rng.integers(lo, hi, size[0]).tolist(); return torch.tensor(picks[-1]["core"])
torch.multinomial, torch.randint = multinomial, randint
t.pause(); t.sleep(DREAMS)
u = b.cortex.user
out["picks"] = picks
out["layer"] = {"W4": u["W"][4][:40, :40].tolist(), "W5": u["W"][5][1000:1040, 500:540].tolist(), "b4": u["b"][4][:64].tolist(),
                "b5": u["b"][5][:64].tolist(), "eW": u["eW"]["forecast"][:49, :40].tolist(), "eb": u["eb"]["forecast"].tolist(),
                "norms": [float(u["W"][l].norm()) for l in range(6)] + [float(u["eW"]["forecast"].norm())]}
t.pause(); t.hear("u: what colour is a zorblet?\nb: ")
out["slept"] = take()
(HERE / "reference.json").write_text(json.dumps(out))

# the hand-written rules, on made-up situations
rules, r = [], random.Random(3)
told = ["my name is pranav.", "a zorblet is a tiny blue fruit. it grows on ice!", "i love mangoes, and my dog is called rex", "is it late?",
        "on monday i went to the beach.", "i'm scared of spiders", "remember the code is 4471."]
asks = ["what is my name?", "what colour is a zorblet?", "what is my dog called?", "where did i go on monday?", "what am i scared of?",
        "what is the code?", "who are you?", "are you a robot?", "what do i love?", "is it called?", "tell me a story", "what can you do?"]
replies = ["", "your name is ", "a zor", "your dog is called ", "a zorblet is a ti", "i am called ", "on monday you went to ", "ok. the code is ", "a phl"]
for _ in range(400):
    text = "\n".join(r.sample(told, r.randint(0, 5)) + [r.choice(asks)]) + "\n"
    q, rep = text.rstrip("\n").split("\n")[-1], r.choice(replies)
    t.yours_text, t.last_msg, t.answering = text, q, True
    t.context = ("u: " + q + "\nb: ")[-64:]; start = t._answer_start()
    t.context = (t.context + rep)[-64:]
    t.new_words = r.choice([[], [("phlonk", "what a ")], [("zorblet", "a "), ("zorba", "called ")]]); t._copying = r.choice([None, "phlonk"])
    words, was = t.new_words, t._copying
    echo, e = t._echo(); copy, w = t._copy()
    rules.append({"text": text, "q": q, "reply": rep, "start": start, "self": t._self_answer(), "personal": bool(t.PERSONAL_Q.search(q)),
                  "past": t._past(), "words": words, "was": was, "copying": t._copying, "copy": [copy.tolist() if copy is not None else None, w],
                  "echo": [echo.tolist() if echo is not None else None, e], "context": t.context,
                  "important": bool(t.IMPORTANT.search(q))})
(HERE / "rules.json").write_text(json.dumps(rules))
print("dreams", DREAMS, "moments", n, "norms", out["layer"]["norms"])
