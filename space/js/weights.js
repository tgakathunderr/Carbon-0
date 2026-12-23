// Streams the weight files, reporting progress, and hands back typed views on them.
const CACHE = "carbon0-weights-1";       // change the number when the weight files change
const VIEWS = { float16: Uint16Array, float32: Float32Array, int32: Int32Array, uint8: Uint8Array };

export async function loadManifest(root) {
  const r = await fetch(`${root}/manifest.json`);
  if (!r.ok) throw new Error(`Could not load the model description (${r.status}).`);
  return r.json();
}

const views = (buffer, arrays) => Object.fromEntries(Object.entries(arrays).map(([k, { offset, shape, type }]) =>
  [k, new VIEWS[type](buffer, offset, shape.reduce((a, b) => a * b, 1))]));

/** The host's file links change on every visit, so the browser's own cache never hits: keep the files ourselves. */
async function kept(name, bytes) {
  try {
    const hit = await (await caches.open(CACHE)).match(name), buffer = await hit?.arrayBuffer();
    return buffer?.byteLength === bytes ? buffer : null;
  } catch (e) { console.warn("No stored copy:", e); return null; }
}

async function keep(name, data) {
  try { await (await caches.open(CACHE)).put(name, new Response(data)); } catch (e) { console.warn("Could not store a copy:", e); }
}

async function download(url, name, bytes, onBytes) {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`Could not download ${name} (${r.status}).`);
  const all = new Uint8Array(bytes), reader = r.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > bytes) throw new Error(`${name} is larger than expected.`);
    all.set(value, at); at += value.length; onBytes(at, bytes);
  }
  if (at !== bytes) throw new Error(`${name} stopped at ${at} of ${bytes} bytes. Please try again.`);
  return all.buffer;
}

export async function loadFile(root, name, manifest, onBytes = () => {}) {
  const { bytes, arrays } = manifest.files[name], stored = await kept(name, bytes);
  if (stored) { onBytes(bytes, bytes); return views(stored, arrays); }
  const buffer = await download(`${root}/${name}`, name, bytes, onBytes);
  await keep(name, buffer);
  return views(buffer, arrays);
}
