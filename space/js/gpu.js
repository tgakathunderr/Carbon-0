// Carbon's cortex on the visitor's graphics chip: a forward sweep for talking, local learning for sleeping.
import * as S from "./shaders.js";

const { WIDTH, HEADS, TILE } = S;
const LAYERS = 6, TOP = LAYERS - 1, LEARNED = [TOP - 1, TOP];     // your layer covers the top two layers
const CAPACITY = 384;                                             // rows (moments) in one batch
const FEW = 8;                                                    // below this many rows, skip the tiling
const NOTHING_NEXT = 0xffffffff;
const RESIDUAL = 1 / Math.sqrt(LAYERS);

export async function findGpu() {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  return adapter ? adapter.requestDevice() : null;
}

export class GpuNet {
  constructor(device, chat, manifest) {
    this.device = device; this.manifest = manifest; this.pipes = new Map(); this.canSleep = false;
    const U = GPUBufferUsage;
    this.usage = U.STORAGE | U.COPY_DST | U.COPY_SRC;
    this.W = Array.from({ length: LAYERS }, (_, l) => this.filled(chat[`W${l}`]));
    this.b = Array.from({ length: LAYERS }, (_, l) => this.filled(chat[`b${l}`]));
    this.eW = this.filled(chat.eW_forecast); this.actor = this.filled(chat.eW_actor); this.project = this.filled(chat.project);
    this.eb = chat.eb_forecast.slice(); this.ebBuffer = this.filled(chat.eb_forecast); this.actorBias = chat.eb_actor.slice();
    this.none = this.empty(WIDTH);
    this.yours = { W: {}, b: {} };
    for (const l of LEARNED) { this.yours.W[l] = this.empty(WIDTH * WIDTH); this.yours.b[l] = this.empty(WIDTH); }
    this.yours.eW = this.empty(HEADS * WIDTH); this.yours.eb = this.empty(HEADS);
    this.yourEb = new Float32Array(HEADS);
    this.rate = Array.from({ length: LAYERS + 1 }, () => this.empty(CAPACITY * WIDTH));   // rate[0] is what it senses
    this.drive = Array.from({ length: LAYERS }, () => this.empty(CAPACITY * WIDTH));
    this.heads = Array.from({ length: 3 }, () => this.empty(CAPACITY * HEADS));           // forecast, actor, memory key
    this.staging = device.createBuffer({ size: 3 * CAPACITY * HEADS * 4, usage: U.MAP_READ | U.COPY_DST });
  }

  empty(floats) { return this.device.createBuffer({ size: floats * 4, usage: this.usage }); }
  filled(data) {
    const b = this.device.createBuffer({ size: data.byteLength, usage: this.usage });
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  pipe(code, outs) {
    const id = `${outs}|${code}`;
    if (!this.pipes.has(id)) {
      const module = this.device.createShaderModule({ code });
      this.pipes.set(id, this.device.createComputePipeline({
        layout: "auto", compute: { module, entryPoint: "main", constants: outs ? { OUTS: outs } : {} } }));
    }
    return this.pipes.get(id);
  }

  run(pass, code, outs, buffers, groups) {
    const p = this.pipe(code, outs);
    pass.setPipeline(p);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: p.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    pass.dispatchWorkgroups(...groups);
  }

  multiply(pass, x, core, out, outs, rows, yours) {
    const buffers = yours ? [x, core, out, yours] : [x, core, out];
    if (rows < FEW) this.run(pass, S.talkPass(!!yours), outs, buffers, [outs / 64, rows]);
    else this.run(pass, S.dreamForward(!!yours), outs, buffers, [outs / TILE, Math.ceil(rows / TILE)]);
  }

  sweep(pass, rows) {
    for (let l = 0; l < LAYERS; l++) {
      this.multiply(pass, this.rate[l], this.W[l], this.drive[l], WIDTH, rows, this.yours.W[l]);
      const buffers = [this.drive[l], this.rate[l + 1], this.b[l], this.yours.b[l] ?? this.none];
      this.run(pass, S.ratePass(l === 0, RESIDUAL), 0, l ? [...buffers, this.rate[l]] : buffers, [rows]);
    }
    this.multiply(pass, this.rate[LAYERS], this.eW, this.heads[0], HEADS, rows, this.yours.eW);
  }

  /** Senses `rows` moments (each 2048 numbers). Returns raw forecast, actor and memory-key rows. */
  async forward(x, rows) {
    const { device } = this;
    device.queue.writeBuffer(this.rate[0], 0, x, 0, rows * WIDTH);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    this.sweep(pass, rows);
    this.multiply(pass, this.rate[LAYERS], this.actor, this.heads[1], HEADS, rows);
    this.multiply(pass, this.rate[LAYERS], this.project, this.heads[2], HEADS, rows);
    pass.end();
    const size = rows * HEADS * 4;
    this.heads.forEach((h, i) => enc.copyBufferToBuffer(h, 0, this.staging, i * size, size));
    device.queue.submit([enc.finish()]);
    await this.staging.mapAsync(GPUMapMode.READ, 0, 3 * size);
    const all = new Float32Array(this.staging.getMappedRange(0, 3 * size).slice(0));
    this.staging.unmap();
    const n = rows * HEADS, logits = all.subarray(0, n), actor = all.subarray(n, 2 * n);
    for (let i = 0; i < n; i++) { logits[i] += this.eb[i % HEADS] + this.yourEb[i % HEADS]; actor[i] += this.actorBias[i % HEADS]; }
    return { logits, actor, key: all.subarray(2 * n) };
  }

  prepareSleep(night) {
    this.B = this.filled(night[`B${TOP}`]); this.eB = this.filled(night.eB_forecast);
    this.yours.B = this.empty(WIDTH * WIDTH); this.yours.eB = this.empty(HEADS * WIDTH);
    this.usual = { eHeard: this.filled(night.e_heard), eTaught: this.filled(night.e_taught), heard: {}, taught: {} };
    for (const l of LEARNED) { this.usual.heard[l] = this.filled(night[`heard${l}`]); this.usual.taught[l] = this.filled(night[`taught${l}`]); }
    this.error = this.empty(CAPACITY * HEADS); this.next = this.empty(CAPACITY);
    this.stream = this.empty(CAPACITY * WIDTH); this.delta = this.empty(CAPACITY * WIDTH);
    this.post = this.empty(CAPACITY * WIDTH); this.pre = this.empty(CAPACITY * WIDTH);
    this.power = this.empty(WIDTH);
    this.step = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.copyFeedback();
    this.canSleep = true;
  }

  setStep(size, rows) {
    const data = new ArrayBuffer(16);
    new Float32Array(data)[0] = size; new Uint32Array(data)[1] = rows;
    this.device.queue.writeBuffer(this.step, 0, data);
  }

  learnAt(pass, post, usualPost, pre, usualPre, outs, rows, weights, threshold) {
    this.run(pass, S.usualSize, outs, [post, usualPost, this.post], [outs / 64, rows]);
    this.run(pass, S.usualSize, WIDTH, [pre, usualPre, this.pre], [WIDTH / 64, rows]);
    this.run(pass, S.localStep, outs, [this.step, this.post, this.pre, weights], [WIDTH / TILE, outs / TILE]);
    this.run(pass, S.localThreshold, outs, [this.step, this.post, threshold], [outs / 64]);
  }

  /** One dream: these moments lived again, and each synapse of your layer changed by its own local rule. */
  async dream(x, next) {
    const real = next.length, rows = Math.ceil(real / TILE) * TILE, { device, yours, usual } = this;
    const coming = new Uint32Array(rows).fill(NOTHING_NEXT); coming.set(next);
    const padded = new Float32Array(rows * WIDTH); padded.set(x.subarray(0, real * WIDTH));
    device.queue.writeBuffer(this.rate[0], 0, padded);
    device.queue.writeBuffer(this.next, 0, coming);
    this.setStep(this.manifest.cfg.user_rate / real, rows);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    this.sweep(pass, rows);
    this.run(pass, S.surpriseError(this.manifest.cfg.symbols), 0, [this.heads[0], this.next, this.ebBuffer, yours.eb, this.error], [rows]);
    this.run(pass, S.feedback(false), HEADS, [this.error, this.eB, this.stream, yours.eB], [WIDTH / TILE, rows / TILE]);
    this.learnAt(pass, this.error, usual.eTaught, this.rate[LAYERS], usual.eHeard, HEADS, rows, yours.eW, yours.eb);
    for (const l of [...LEARNED].reverse()) {
      this.run(pass, S.rateBack(RESIDUAL), 0, [this.drive[l], this.stream, this.delta], [rows]);
      if (l === TOP) this.run(pass, S.feedback(true), WIDTH, [this.delta, this.B, this.stream, yours.B], [WIDTH / TILE, rows / TILE]);
      this.learnAt(pass, this.delta, usual.taught[l], this.rate[l], usual.heard[l], WIDTH, rows, yours.W[l], yours.b[l]);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  async read(buffer, floats) {
    const out = this.device.createBuffer({ size: floats * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, out, 0, floats * 4);
    this.device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(out.getMappedRange().slice(0));
    out.destroy();
    return data;
  }

  async size(matrix, outs) {
    const enc = this.device.createCommandEncoder(), pass = enc.beginComputePass();
    this.run(pass, S.rowPower, 0, [matrix, this.power], [outs / 64]);
    pass.end(); this.device.queue.submit([enc.finish()]);
    return Math.sqrt((await this.read(this.power, outs)).reduce((a, b) => a + b, 0));
  }

  /** Bounded plasticity: your layer stays a small share of the core, and feedback follows its forward partner. */
  async bound() {
    const { norms, cfg } = this.manifest;
    const parts = [...LEARNED.map((l) => [this.yours.W[l], WIDTH, norms[`W${l}`]]), [this.yours.eW, HEADS, norms.eW_forecast]];
    for (const [matrix, outs, core] of parts) {
      const limit = cfg.user_bound * core + 1e-6, size = await this.size(matrix, outs);
      if (!Number.isFinite(size)) throw new Error("Learning went wrong on this graphics chip, so tonight was not saved.");
      if (size <= limit) continue;
      this.setStep(limit / size, 0);
      const enc = this.device.createCommandEncoder(), pass = enc.beginComputePass();
      this.run(pass, S.shrink, 0, [this.step, matrix], [WIDTH / 256, outs]);
      pass.end(); this.device.queue.submit([enc.finish()]);
    }
    this.copyFeedback();
  }

  copyFeedback() {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.yours.W[TOP], 0, this.yours.B, 0, WIDTH * WIDTH * 4);
    enc.copyBufferToBuffer(this.yours.eW, 0, this.yours.eB, 0, HEADS * WIDTH * 4);
    this.device.queue.submit([enc.finish()]);
  }

  layerParts() {
    return [...LEARNED.flatMap((l) => [[`W${l}`, this.yours.W[l], WIDTH * WIDTH], [`b${l}`, this.yours.b[l], WIDTH]]),
      ["eW", this.yours.eW, HEADS * WIDTH], ["eb", this.yours.eb, HEADS]];
  }

  async exportLayer() {
    const out = {};
    for (const [name, buffer, floats] of this.layerParts()) out[name] = await this.read(buffer, floats);
    return out;
  }

  importLayer(layer) {
    for (const [name, buffer, floats] of this.layerParts()) {
      this.device.queue.writeBuffer(buffer, 0, layer ? layer[name] : new Float32Array(floats));
    }
    this.yourEb = layer ? layer.eb.slice() : new Float32Array(HEADS);
    if (this.canSleep) this.copyFeedback();
  }

  async wake() { this.yourEb = await this.read(this.yours.eb, HEADS); }
}
