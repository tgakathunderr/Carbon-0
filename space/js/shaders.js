// WebGPU programs for Carbon's cortex. Every matrix is 2048 wide; rows of a batch are moments.
export const WIDTH = 2048, HEADS = 64, TILE = 32;

const half4 = "fn half4(v: vec2<u32>) -> vec4<f32> { return vec4(unpack2x16float(v.x), unpack2x16float(v.y)); }";
const coreAt = (yours) => yours
  ? "fn M(i: u32) -> vec4<f32> { return half4(core[i]) + yours[i]; }"
  : "fn M(i: u32) -> vec4<f32> { return half4(core[i]); }";

/** out[row, o] = x[row] . M[o]  -- for the few rows of a chat. */
export const talkPass = (yours) => `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> core: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${yours ? "@group(0) @binding(3) var<storage, read> yours: array<vec4<f32>>;" : ""}
override OUTS: u32;
${half4}
${coreAt(yours)}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let a = id.y * ${WIDTH / 4}u; let b = id.x * ${WIDTH / 4}u;
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < ${WIDTH / 4}u; k++) { s += x[a + k] * M(b + k); }
  out[id.y * OUTS + id.x] = dot(s, vec4(1.0));
}`;

/** The same product, in cached tiles, for the hundreds of rows of a dream. */
export const dreamForward = (yours) => `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> core: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
${yours ? "@group(0) @binding(3) var<storage, read> yours: array<vec4<f32>>;" : ""}
override OUTS: u32;
${half4}
${coreAt(yours)}
var<workgroup> P: array<vec4<f32>, 256>;
var<workgroup> Q: array<vec4<f32>, 256>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {
  let r0 = g.y * 32u; let c0 = g.x * 32u;
  let r = (me / 8u) * 4u; let c = (me % 8u) * 4u;
  var acc: array<vec4<f32>, 4>;
  for (var k0 = 0u; k0 < ${WIDTH / 4}u; k0 += 8u) {
    for (var j = 0u; j < 4u; j++) {
      let i = me * 4u + j; let row = i / 8u; let k = i % 8u;
      P[i] = x[(r0 + row) * ${WIDTH / 4}u + k0 + k];
      Q[i] = M((c0 + row) * ${WIDTH / 4}u + k0 + k);
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
      let q0 = Q[c * 8u + k]; let q1 = Q[(c + 1u) * 8u + k]; let q2 = Q[(c + 2u) * 8u + k]; let q3 = Q[(c + 3u) * 8u + k];
      for (var a = 0u; a < 4u; a++) {
        let p = P[(r + a) * 8u + k];
        acc[a] += vec4(dot(p, q0), dot(p, q1), dot(p, q2), dot(p, q3));
      }
    }
    workgroupBarrier();
  }
  for (var a = 0u; a < 4u; a++) { out[((r0 + r + a) * OUTS + c0 + c) / 4u] = acc[a]; }
}`;

/** Error sent down the feedback synapses: out[row, i] (+=) sum_o err[row, o] M[o, i]. */
export const feedback = (add) => `
@group(0) @binding(0) var<storage, read> err: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> core: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> yours: array<vec4<f32>>;
override OUTS: u32;
${half4}
${coreAt(true)}
var<workgroup> P: array<vec4<f32>, 256>;
var<workgroup> Q: array<vec4<f32>, 256>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {
  let r0 = g.y * 32u; let c0 = g.x * 8u;
  let r = (me / 8u) * 4u; let c = me % 8u;
  var acc: array<vec4<f32>, 4>;
  for (var k0 = 0u; k0 < OUTS; k0 += 32u) {
    for (var j = 0u; j < 4u; j++) {
      let i = me * 4u + j; let row = i / 8u; let k = i % 8u;
      P[i] = err[((r0 + row) * OUTS + k0) / 4u + k];
      Q[i] = M((k0 + row) * ${WIDTH / 4}u + c0 + k);
    }
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let q = Q[k * 8u + c];
      for (var a = 0u; a < 4u; a++) { acc[a] += P[(r + a) * 8u + k / 4u][k % 4u] * q; }
    }
    workgroupBarrier();
  }
  for (var a = 0u; a < 4u; a++) {
    let at = (r0 + r + a) * ${WIDTH / 4}u + c0 + c;
    out[at] = ${add ? "out[at] + " : ""}acc[a];
  }
}`;

const STEP = "struct Step { size: f32, rows: u32, a: u32, b: u32 }; @group(0) @binding(0) var<uniform> step: Step;";

/** One local step: each of your synapses changes by (its post-neuron's error) x (its pre-neuron's rate). */
export const localStep = `
${STEP}
@group(0) @binding(1) var<storage, read> post: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pre: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> yours: array<vec4<f32>>;
override OUTS: u32;
var<workgroup> P: array<vec4<f32>, 256>;
var<workgroup> Q: array<vec4<f32>, 256>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {
  let o0 = g.y * 32u; let c0 = g.x * 8u;
  let r = me / 8u; let c = me % 8u;
  var acc: array<vec4<f32>, 4>;
  for (var m0 = 0u; m0 < step.rows; m0 += 32u) {
    for (var j = 0u; j < 4u; j++) {
      let i = me * 4u + j; let row = m0 + i / 8u; let k = i % 8u;
      P[i] = post[(row * OUTS + o0) / 4u + k];
      Q[i] = pre[row * ${WIDTH / 4}u + c0 + k];
    }
    workgroupBarrier();
    for (var m = 0u; m < 32u; m++) {
      let p = P[m * 8u + r]; let q = Q[m * 8u + c];
      acc[0] += p.x * q; acc[1] += p.y * q; acc[2] += p.z * q; acc[3] += p.w * q;
    }
    workgroupBarrier();
  }
  for (var a = 0u; a < 4u; a++) {
    let at = (o0 + r * 4u + a) * ${WIDTH / 4}u + c0 + c;
    yours[at] += step.size * acc[a];
  }
}`;

/** Thresholds: yours[o] += size * mean over rows of post[row, o] (the size already holds 1/rows). */
export const localThreshold = `
${STEP}
@group(0) @binding(1) var<storage, read> post: array<f32>;
@group(0) @binding(2) var<storage, read_write> yours: array<f32>;
override OUTS: u32;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= OUTS) { return; }
  var s = 0.0;
  for (var r = 0u; r < step.rows; r++) { s += post[r * OUTS + id.x]; }
  yours[id.x] += step.size * s;
}`;

const ROW_SUM = `
var<workgroup> part: array<vec2<f32>, 64>;
var<workgroup> total: vec2<f32>;
fn gather(me: u32, mine: vec2<f32>) -> vec2<f32> {
  part[me] = mine; workgroupBarrier();
  if (me == 0u) { var s = vec2<f32>(0.0); for (var i = 0u; i < 64u; i++) { s += part[i]; } total = s / ${WIDTH}.0; }
  return workgroupUniformLoad(&total);
}`;
const LANES = WIDTH / 4 / 64;

/** Drives -> rates: each moment is centred and scaled, negative values leak; residual on all but the first layer. */
export const ratePass = (first, gain) => `
@group(0) @binding(0) var<storage, read_write> drive: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> rate: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> yourBias: array<vec4<f32>>;
${first ? "" : "@group(0) @binding(4) var<storage, read> below: array<vec4<f32>>;"}
${ROW_SUM}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {
  let row = g.x * ${WIDTH / 4}u; var v: array<vec4<f32>, ${LANES}>; var s = 0.0;
  for (var j = 0u; j < ${LANES}u; j++) {
    let i = me * ${LANES}u + j; v[j] = drive[row + i] + bias[i] + yourBias[i]; drive[row + i] = v[j]; s += dot(v[j], vec4(1.0));
  }
  let mean = gather(me, vec2(s, 0.0)).x; s = 0.0;
  for (var j = 0u; j < ${LANES}u; j++) { v[j] -= mean; s += dot(v[j], v[j]); }
  let scale = inverseSqrt(gather(me, vec2(s, 0.0)).x + 1e-5);
  for (var j = 0u; j < ${LANES}u; j++) {
    let n = v[j] * scale; let y = select(0.01 * n, n, n > vec4(0.0)); let i = row + me * ${LANES}u + j;
    rate[i] = ${first ? "y" : `below[i] + ${gain} * y`};
  }
}`;

/** The error at a layer's rates, brought back through the same scaling to its drives. */
export const rateBack = (gain) => `
@group(0) @binding(0) var<storage, read> drive: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> stream: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> delta: array<vec4<f32>>;
${ROW_SUM}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) me: u32) {
  let row = g.x * ${WIDTH / 4}u; var v: array<vec4<f32>, ${LANES}>; var t: array<vec4<f32>, ${LANES}>; var s = 0.0;
  for (var j = 0u; j < ${LANES}u; j++) { v[j] = drive[row + me * ${LANES}u + j]; s += dot(v[j], vec4(1.0)); }
  let mean = gather(me, vec2(s, 0.0)).x; s = 0.0;
  for (var j = 0u; j < ${LANES}u; j++) { v[j] -= mean; s += dot(v[j], v[j]); }
  let scale = sqrt(gather(me, vec2(s, 0.0)).x + 1e-5); var both = vec2(0.0);
  for (var j = 0u; j < ${LANES}u; j++) {
    v[j] /= scale;
    t[j] = ${gain} * stream[row + me * ${LANES}u + j] * select(vec4(0.01), vec4(1.0), v[j] > vec4(0.0));
    both += vec2(dot(t[j], vec4(1.0)), dot(t[j], v[j]));
  }
  let m = gather(me, both);
  for (var j = 0u; j < ${LANES}u; j++) { delta[row + me * ${LANES}u + j] = (t[j] - m.x - v[j] * m.y) / scale; }
}`;

/** Brings values to their neuron's usual size, clamped so nothing shouts. */
export const usualSize = `
@group(0) @binding(0) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> usual: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
override OUTS: u32;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.y * OUTS / 4u + id.x;
  out[i] = clamp(v[i] * usual[id.x], vec4(-10.0), vec4(10.0));
}`;

/** Logits -> what came next minus what it expected. Padding rows (no next symbol) carry no error. */
export const surpriseError = (symbols) => `
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> next: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> yourBias: array<f32>;
@group(0) @binding(4) var<storage, read_write> error: array<f32>;
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) g: vec3<u32>) {
  let row = g.x * ${HEADS}u; let right = next[g.x]; var z: array<f32, ${symbols}>; var top = -1e30; var sum = 0.0;
  for (var i = 0u; i < ${symbols}u; i++) { z[i] = logits[row + i] + bias[i] + yourBias[i]; top = max(top, z[i]); }
  for (var i = 0u; i < ${symbols}u; i++) { z[i] = exp(z[i] - top); sum += z[i]; }
  for (var i = 0u; i < ${HEADS}u; i++) {
    var e = 0.0;
    if (i < ${symbols}u && right < ${symbols}u) { e = select(0.0, 1.0, i == right) - z[i] / sum; }
    error[row + i] = e;
  }
}`;

/** Sum of squares of each row, for the size limit on your layer. */
export const rowPower = `
@group(0) @binding(0) var<storage, read> m: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  var s = 0.0;
  if (id.x * ${WIDTH / 4}u >= arrayLength(&m)) { return; }
  for (var k = 0u; k < ${WIDTH / 4}u; k++) { let v = m[id.x * ${WIDTH / 4}u + k]; s += dot(v, v); }
  out[id.x] = s;
}`;

export const shrink = `
${STEP}
@group(0) @binding(1) var<storage, read_write> m: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.y * ${WIDTH / 4}u + id.x;
  if (i < arrayLength(&m)) { m[i] *= step.size; }
}`;
