// Fallback for browsers without WebGPU: Carbon can chat (slowly) but cannot sleep.
import { toFloats } from "./half.js";

const WIDTH = 2048, HEADS = 64, LAYERS = 6, G = 1 / Math.sqrt(LAYERS), EPS = 1e-5, LEAK = 0.01;

function times(m, x, outs, bias) {
  const y = new Float32Array(outs);
  for (let o = 0; o < outs; o++) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let k = o * WIDTH, i = 0; i < WIDTH; i += 4, k += 4) {
      a += m[k] * x[i]; b += m[k + 1] * x[i + 1]; c += m[k + 2] * x[i + 2]; d += m[k + 3] * x[i + 3];
    }
    y[o] = a + b + c + d + (bias ? bias[o] : 0);
  }
  return y;
}

function rates(v) {
  let mean = 0, power = 0;
  for (const x of v) mean += x / WIDTH;
  for (const x of v) power += (x - mean) ** 2 / WIDTH;
  const s = 1 / Math.sqrt(power + EPS);
  return v.map((x) => { const n = (x - mean) * s; return n > 0 ? n : LEAK * n; });
}

export class CpuNet {
  constructor(chat) {
    this.canSleep = false;
    this.W = Array.from({ length: LAYERS }, (_, l) => toFloats(chat[`W${l}`]));
    this.b = Array.from({ length: LAYERS }, (_, l) => chat[`b${l}`]);
    this.heads = [[chat.eW_forecast, chat.eb_forecast], [chat.eW_actor, chat.eb_actor], [chat.project, null]]
      .map(([w, b]) => [toFloats(w), b]);
  }
  one(x) {
    let r = rates(times(this.W[0], x, WIDTH, this.b[0]));
    for (let l = 1; l < LAYERS; l++) {
      const n = rates(times(this.W[l], r, WIDTH, this.b[l]));
      r = r.map((v, i) => v + G * n[i]);
    }
    return this.heads.map(([w, b]) => times(w, r, HEADS, b));
  }
  async forward(x, rows) {
    const out = [0, 1, 2].map(() => new Float32Array(rows * HEADS));
    for (let r = 0; r < rows; r++) {
      this.one(x.subarray(r * WIDTH, (r + 1) * WIDTH)).forEach((h, i) => out[i].set(h, r * HEADS));
      if (r % 4 === 3) await new Promise((done) => setTimeout(done));      // let the page breathe
    }
    return { logits: out[0], actor: out[1], key: out[2] };
  }
  importLayer() {}
}
