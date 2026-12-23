"""Turn carbon0_device.pt into two flat 16-bit files the browser can stream.

    python tools/export_weights.py <carbon0_device.pt> <weights folder>

chat.bin  : everything needed to talk (forward synapses, working memory, memory key projection)
sleep.bin : everything needed to learn at night (top feedback synapses, usual sizes, general memories)
Rows are padded to 2048 inputs / 64 outputs with zeros, which changes no result.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import torch

WIDTH, HEAD_ROWS = 2048, 64
RENEW, HUSH, FLOOR = 1e-3, 1e-2, 1e-8


def padded(m, rows, cols):
    out = np.zeros((rows, cols), np.float16)
    out[:m.shape[0], :m.shape[1]] = m.numpy()
    return out


def usual_inverse(power, met, floor):
    p = power.double().numpy()
    return (1.0 / (np.sqrt(p / (1.0 - (1.0 - RENEW) ** max(met, 1))) + floor)).astype(np.float32)


def word_perms(cfg):
    """The fixed shuffles Brain.__init__ draws right after the word codes, from the same generator."""
    g = torch.Generator(device="cpu"); g.manual_seed(54321)
    torch.randn(cfg["word_table"], cfg["word_dim"], generator=g)
    return torch.stack([torch.randperm(cfg["word_dim"], generator=g) for _ in range(cfg["word_slots"] + 1)])


def write(path, arrays):
    index, offset = {}, 0
    with open(path, "wb") as f:
        for name, a in arrays.items():
            data = np.ascontiguousarray(a).tobytes()
            data += b"\0" * (-len(data) % 16)
            index[name] = {"offset": offset, "shape": list(a.shape), "type": str(a.dtype)}
            f.write(data); offset += len(data)
    return {"bytes": offset, "arrays": index}


def main(source, target):
    s = torch.load(source, map_location="cpu", weights_only=False)
    cfg, target = s["cfg"], Path(target)
    assert cfg["width"] == WIDTH and cfg["user_layers"] == 2, "the browser port learns in the top two layers only"
    top, g = cfg["depth"] - 1, s["gains"]
    chat = {f"W{l}": padded(w, WIDTH, WIDTH) for l, w in enumerate(s["W"])}
    chat |= {f"b{l}": b.float().numpy() for l, b in enumerate(s["b"])}
    for k in ("forecast", "actor"):
        chat[f"eW_{k}"] = padded(s["eW"][k], HEAD_ROWS, WIDTH)
        chat[f"eb_{k}"] = padded(s["eb"][k][None], 1, HEAD_ROWS)[0].astype(np.float32)
    chat["project"] = padded(s["project"], HEAD_ROWS, WIDTH)
    chat["entry"], chat["loop"] = (x.float().numpy().astype(np.float16) for x in s["wm"])
    chat["perm"] = word_perms(cfg).numpy().astype(np.int32)
    _, values, scenes, count = s["hippo"]
    sleep = {f"B{top}": padded(s["B"][top], WIDTH, WIDTH), "eB_forecast": padded(s["eB"]["forecast"], HEAD_ROWS, WIDTH)}
    for l in (top - 1, top):
        sleep[f"heard{l}"] = usual_inverse(*g["heard"][l], HUSH)
        sleep[f"taught{l}"] = usual_inverse(*g["taught"][l], FLOOR)
    sleep["e_heard"] = usual_inverse(*g["e_heard"]["forecast"], HUSH)
    taught = np.zeros(HEAD_ROWS, np.float32)
    taught[:cfg["symbols"]] = usual_inverse(*g["e_taught"]["forecast"], FLOOR)
    sleep["e_taught"] = taught
    sleep["values"], sleep["scenes"] = values.numpy().astype(np.uint8), scenes.numpy()
    norms = {f"W{l}": float(s["W"][l].float().norm()) for l in (top - 1, top)}
    norms["eW_forecast"] = float(s["eW"]["forecast"].float().norm())
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"cfg": {**cfg, "night_fade": 1.0, "chat_dreams": 160}, "standing": s["standing"], "norms": norms,
                "memories": int(min(count, len(values))),
                "files": {"chat.bin": write(target / "chat.bin", chat), "sleep.bin": write(target / "sleep.bin", sleep)}}
    (target / "manifest.json").write_text(json.dumps(manifest))
    print({k: round(v["bytes"] / 1e6, 1) for k, v in manifest["files"].items()}, "MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
