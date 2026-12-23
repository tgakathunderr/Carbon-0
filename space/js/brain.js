// BIB-3 around the cortex: senses, working memory, letter and word traces, the hippocampus, and sleep.
import { RandomCodes } from "./codes.js";
import { HALF, toFloats, toHalf } from "./half.js";

const WIDTH = 2048, HEADS = 64;
const BOUND_EVERY = 20;
export const ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789.,?!':;-\"()";
export const INDEX = Object.fromEntries([...ALPHABET].map((c, i) => [c, i]));
const IN_WORD = [...ALPHABET].map((c) => /[a-z0-9']/.test(c));
const WORD_IDS = 16777213;

/** This conversation's moments, one-shot. */
export class Recent {
  constructor(cfg, size = 512) {
    Object.assign(this, { cfg, size, count: 0, keys: new Float32Array(size * cfg.key), values: new Uint8Array(size) });
  }
  store(key, value) {
    const at = this.count % this.size;
    this.keys.set(key, at * this.cfg.key); this.values[at] = value; this.count++;
  }
  copy() {
    return Object.assign(Object.create(Recent.prototype), this, { keys: this.keys.slice(), values: this.values.slice() });
  }
}

/** What you told it, kept as whole moments for sleep. */
class Yours {
  constructor(cfg, scene) {
    this.kept = cfg.user_kept; this.scene = scene; this.count = 0;
    this.moments = [];                     // { key, value, scene (16-bit), surprise }
    this.keyDim = cfg.key;
  }
  store(moment) { this.moments[this.count % this.kept] = moment; this.count++; }
}

function closeness(query, keys, n, dim) {
  const m = new Float32Array(n);
  for (let i = 0, k = 0; i < n; i++) { let s = 0; for (let d = 0; d < dim; d++, k++) s += keys[k] * query[d]; m[i] = s; }
  return m;
}

export class Brain {
  constructor(net, chat, manifest) {
    const { cfg } = manifest;
    Object.assign(this, { net, cfg, manifest, standing: { lasting: manifest.standing[0], recent: manifest.standing[1] } });
    this.perm = chat.perm; this.entry = toFloats(chat.entry);
    this.loop = toFloats(chat.loop);
    this.hold = Float32Array.from({ length: cfg.held }, (_, i) => (cfg.longest * i) / (cfg.held - 1));
    this.gain = this.hold.map((h) => Math.sqrt((1 + h) / (1 - h)));
    this.lexCodes = new RandomCodes(12345, cfg.lex_table, cfg.lex_dim);
    this.wordCodes = new RandomCodes(54321, cfg.word_table, cfg.word_dim);
    const w = Array.from({ length: cfg.word_slots + 1 }, (_, k) => cfg.word_decay ** k), norm = Math.hypot(...w);
    this.wordWeight = w.map((x) => x / norm);
    this.sceneSize = cfg.window + cfg.felt + cfg.held + cfg.lex_dim + cfg.word_dim;
    this.importance = 1; this.night = null; this.yours = new Yours(cfg, this.sceneSize);
  }

  freshState() {
    const { cfg } = this;
    return { syms: new Array(cfg.window).fill(0), spoke: new Array(cfg.felt).fill(0), held: new Float32Array(cfg.held),
      lex: new Float32Array(cfg.lex_dim), word: new Float32Array(cfg.word_dim), ids: new Array(cfg.word_slots + 1).fill(0) };
  }

  /** The state after one more symbol. */
  hearSymbol(s, sym, spoke) {
    const { cfg } = this, v = cfg.symbols, n = cfg.held;
    const syms = [sym, ...s.syms.slice(0, -1)], felt = [spoke ? 1 : 0, ...s.spoke.slice(0, -1)];
    const drive = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let sum = this.entry[i * (v + 1) + sym] + (spoke ? this.entry[i * (v + 1) + v] : 0);
      for (let j = 0, k = i * n; j < n; j++, k++) sum += s.held[j] * this.loop[k];
      drive[i] = sum;
    }
    const held = s.held.map((x, i) => this.hold[i] * x + (1 - this.hold[i]) * Math.tanh(drive[i]));
    const h3 = syms[0] + v * syms[1] + v * v * syms[2], h4 = h3 + v ** 3 * syms[3];
    const a = this.lexCodes.row((h3 * 2654435761) % cfg.lex_table), b = this.lexCodes.row((h4 * 40503 + 7) % cfg.lex_table);
    const lex = s.lex.map((x, i) => cfg.lex_decay * x + a[i] + b[i]);
    const ended = !IN_WORD[sym] && s.ids[0] > 0;
    const past = ended ? s.ids.slice(0, -1) : s.ids.slice(1);
    const ids = [IN_WORD[sym] ? (s.ids[0] * 53 + sym + 1) % WORD_IDS : 0, ...past];
    return { syms, spoke: felt, held, lex, ids, word: this.wordVector(ids) };
  }

  wordVector(ids) {
    const D = this.cfg.word_dim, out = new Float32Array(D);
    ids.forEach((id, slot) => {
      if (!id) return;
      const code = this.wordCodes.row(id % this.cfg.word_table), w = this.wordWeight[slot];
      for (let d = 0; d < D; d++) out[d] += w * code[this.perm[slot * D + d]];
    });
    return out;
  }

  scene(s) {
    const out = new Float32Array(this.sceneSize), { cfg } = this;
    out.set(s.syms, 0); out.set(s.spoke, cfg.window);
    let at = cfg.window + cfg.felt;
    for (const part of [s.held, s.lex, s.word]) { out.set(part, at); at += part.length; }
    return out;
  }

  /** Writes what the cortex senses in a scene into row `row` of x. `value(i)` reads the i-th number of the scene. */
  sense(x, row, value) {
    const { cfg } = this, v = cfg.symbols, base = row * WIDTH, first = cfg.window * v, start = cfg.window + cfg.felt;
    x.fill(0, base, base + WIDTH);
    for (let i = 0; i < cfg.window; i++) x[base + i * v + value(i)] = 1;
    for (let i = 0; i < cfg.felt; i++) x[base + first + i] = value(cfg.window + i);
    const to = base + first + cfg.felt, lexScale = Math.sqrt(1 - cfg.lex_decay ** 2), afterLex = cfg.held + cfg.lex_dim;
    for (let i = 0, n = afterLex + cfg.word_dim; i < n; i++) {
      x[to + i] = value(start + i) * (i < cfg.held ? this.gain[i] : i < afterLex ? lexScale : 1);
    }
  }

  /** What the cortex makes of each state: odds for the next symbol, the actor's leaning, and a memory key. */
  async think(states) {
    const { cfg } = this, n = states.length, x = new Float32Array(n * WIDTH), scenes = states.map((s) => this.scene(s));
    scenes.forEach((sc, r) => this.sense(x, r, (i) => sc[i]));
    const { logits, actor, key } = await this.net.forward(x, n);
    return scenes.map((scene, r) => {
      const z = logits.subarray(r * HEADS, r * HEADS + cfg.symbols), top = Math.max(...z);
      const e = Float32Array.from(z, (q) => Math.exp(q - top)), sum = e.reduce((a, b) => a + b, 0);
      const k = key.slice(r * HEADS, (r + 1) * HEADS), size = Math.hypot(...k) + 1e-9;
      return { scene, odds: e.map((q) => q / sum), actor: actor.slice(r * HEADS, r * HEADS + cfg.symbols), key: k.map((q) => q / size) };
    });
  }

  remember(moment, sym) {
    const surprise = -Math.log(moment.odds[sym] + 1e-9) * this.importance;
    this.yours.store({ key: moment.key, value: sym, scene: Uint16Array.from(moment.scene, toHalf), surprise });
  }

  /** The closest of your lasting memories: odds for the next symbol, and how familiar this moment feels. */
  recallYours(key) {
    const { cfg, yours } = this, odds = new Float32Array(cfg.symbols), list = yours.moments;
    if (!list.length) return { odds, familiar: 0 };
    const m = list.map(({ key: k }) => { let s = 0; for (let d = 0; d < cfg.key; d++) s += k[d] * key[d]; return s; });
    const top = m.map((_, i) => i).sort((a, b) => m[b] - m[a]).slice(0, cfg.rivals), best = m[top[0]];
    const w = top.map((i) => Math.exp(cfg.sharpness * (m[i] - best))), sum = w.reduce((a, b) => a + b, 0);
    top.forEach((i, j) => { odds[list[i].value] += w[j] / sum; });
    return { odds, familiar: Math.min(1, Math.exp(-cfg.chat_certainty * (1 - best))) };
  }

  recallRecent(recent, key) {
    const { cfg } = this, odds = new Float32Array(cfg.symbols), n = Math.min(recent.count, recent.size);
    if (!n) return { odds, familiar: 0 };
    const m = closeness(key, recent.keys, n, cfg.key), best = m.reduce((a, b) => Math.max(a, b), -Infinity);
    const w = m.map((x) => Math.exp(cfg.sharpness * (x - best))), sum = w.reduce((a, b) => a + b, 0);
    w.forEach((x, i) => { odds[recent.values[i]] += x / sum; });
    return { odds, familiar: Math.min(1, Math.exp(-cfg.chat_certainty * (1 - best))) };
  }

  prepareSleep(night) { this.night = night; this.net.prepareSleep(night); }

  canDream() { return this.yours.moments.length > 16; }

  /** Dreams: your moments, favouring the surprising ones, relived beside the brain's general memories. */
  async sleep({ dreams = this.cfg.chat_dreams, onDream = () => {}, pick = null } = {}) {
    const { cfg, yours, night, net } = this, list = yours.moments, n = list.length;
    if (!this.canDream()) return false;
    const batch = Math.min(cfg.dream_batch, n), general = Math.floor(batch * cfg.interleave), S = this.sceneSize;
    const reach = new Float64Array(n);
    list.forEach((m, i) => { reach[i] = (i ? reach[i - 1] : 0) + m.surprise + 0.05; });
    const draw = () => {
      const target = Math.random() * reach[n - 1]; let lo = 0, hi = n - 1;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (reach[mid] > target) hi = mid; else lo = mid + 1; }
      return lo;
    };
    const x = new Float32Array((batch + general) * WIDTH);
    for (let d = 0; d < dreams; d++) {
      const mine = pick ? pick[d].yours : Array.from({ length: batch }, draw);
      const old = pick ? pick[d].core : Array.from({ length: general }, () => Math.floor(Math.random() * this.manifest.memories));
      mine.forEach((slot, r) => { const sc = list[slot].scene; this.sense(x, r, (i) => HALF[sc[i]]); });
      old.forEach((slot, r) => { const at = slot * S; this.sense(x, batch + r, (i) => HALF[night.scenes[at + i]]); });
      await net.dream(x, [...mine.map((s) => list[s].value), ...old.map((s) => night.values[s])]);
      if ((d + 1) % BOUND_EVERY === 0) await net.bound();
      onDream(d + 1, dreams);
    }
    await net.wake();
    return true;
  }

  forget() {
    this.yours = new Yours(this.cfg, this.sceneSize); this.importance = 1;
    this.net.importLayer(null);
  }
}
