// 16-bit floats, for browsers without Float16Array.
const f = new Float32Array(1), u = new Uint32Array(f.buffer);

function decode(h) {
  const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 31) return m ? NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

export const HALF = Float32Array.from({ length: 65536 }, (_, h) => decode(h));

export function toFloats(halves) {
  const out = new Float32Array(halves.length);
  for (let i = 0; i < out.length; i++) out[i] = HALF[halves[i]];
  return out;
}

/** Nearest half, ties to even (as PyTorch rounds). */
export function toHalf(x) {
  f[0] = x;
  const b = u[0], sign = (b >>> 16) & 0x8000, a = b & 0x7fffffff;
  if (a >= 0x477ff000) return sign | (a > 0x7f800000 ? 0x7e00 : 0x7c00);
  if (a < 0x38800000) {
    const q = Math.abs(x) * 2 ** 24, low = Math.floor(q), rest = q - low;
    return sign | (low + (rest > 0.5 || (rest === 0.5 && low & 1) ? 1 : 0));
  }
  const base = (a - 0x38000000) >>> 13, rest = a & 0x1fff;
  return sign | (base + (rest > 0x1000 || (rest === 0x1000 && base & 1) ? 1 : 0));
}

export function toHalves(floats) {
  const out = new Uint16Array(floats.length);
  for (let i = 0; i < out.length; i++) out[i] = toHalf(floats[i]);
  return out;
}
