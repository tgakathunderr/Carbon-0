// Carbon's word and letter-group memories use fixed random codes that PyTorch draws from a seed. This redraws
// exactly the same numbers (mt19937 + PyTorch's normal_fill) so 170 MB of random numbers need not be downloaded.
const N = 624, M = 397;

class Twister {
  constructor(seed) {
    this.s = new Uint32Array(N);
    this.s[0] = seed >>> 0;
    for (let i = 1; i < N; i++) {
      const p = this.s[i - 1] ^ (this.s[i - 1] >>> 30);
      this.s[i] = (Math.imul(1812433253, p) + i) >>> 0;
    }
  }
  twist() {
    const s = this.s;
    for (let i = 0; i < N; i++) {
      const y = (s[i] & 0x80000000) | (s[(i + 1) % N] & 0x7fffffff);
      s[i] = s[(i + M) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
  }
}

function temper(y) {
  y ^= y >>> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >>> 18;
  return y >>> 0;
}

const TWISTS_PER_MARK = 64;

/** Rows of torch.randn(rows, dim, generator=seed) / sqrt(dim), worked out only when asked for. */
export class RandomCodes {
  constructor(seed, rows, dim) {
    this.dim = dim; this.rows = rows; this.cache = new Map(); this.marks = [];
    const t = new Twister(seed), total = Math.ceil((rows * dim) / N);
    for (let k = 0; k < total; k++) {
      if (k % TWISTS_PER_MARK === 0) this.marks.push(t.s.slice());
      t.twist();
    }
  }
  row(r) {
    const hit = this.cache.get(r);
    if (hit) return hit;
    const { dim } = this, first = r * dim, u = new Float64Array(dim);
    let block = Math.floor(first / N);
    const t = new Twister(0);
    t.s.set(this.marks[Math.floor(block / TWISTS_PER_MARK)]);
    for (let k = 0; k <= block % TWISTS_PER_MARK; k++) t.twist();
    for (let i = 0; i < dim; i++) {
      const b = Math.floor((first + i) / N);
      if (b !== block) { t.twist(); block = b; }
      u[i] = (temper(t.s[(first + i) % N]) & 0xffffff) / 16777216;
    }
    const out = new Float32Array(dim), scale = 1 / Math.sqrt(dim);
    for (let b = 0; b < dim; b += 16) {
      for (let j = 0; j < 8; j++) {
        const radius = Math.sqrt(-2 * Math.log(1 - u[b + j])), theta = 2 * Math.PI * u[b + j + 8];
        out[b + j] = radius * Math.cos(theta) * scale;
        out[b + j + 8] = radius * Math.sin(theta) * scale;
      }
    }
    this.cache.set(r, out);
    return out;
  }
}
