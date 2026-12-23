// Keeps your Carbon (your layer, your memories) in this browser, so it still knows you next time.
import { toFloats, toHalves } from "./half.js";

const DB = "carbon0", TABLE = "yours", KEY = "me", VERSION = 1;

function open() {
  return new Promise((ok, no) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => r.result.createObjectStore(TABLE);
    r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
  });
}

async function run(mode, work) {
  const db = await open();
  try {
    return await new Promise((ok, no) => {
      const tx = db.transaction(TABLE, mode), r = work(tx.objectStore(TABLE));
      tx.oncomplete = () => ok(r.result); tx.onerror = tx.onabort = () => no(tx.error);
    });
  } finally { db.close(); }
}

export async function saveYours(talker, nights) {
  const { brain } = talker, layer = await brain.net.exportLayer();
  const halves = Object.fromEntries(Object.entries(layer).map(([k, v]) => [k, toHalves(v)]));
  await run("readwrite", (t) => t.put({ layer: halves, moments: brain.yours.moments, count: brain.yours.count, text: talker.yoursText, nights }, KEY));
}

/** Returns how many nights the saved Carbon has slept, or 0 if there is none. */
export async function loadYours(talker) {
  const saved = await run("readonly", (t) => t.get(KEY));
  if (!saved) return 0;
  const { brain } = talker;
  brain.net.importLayer(Object.fromEntries(Object.entries(saved.layer).map(([k, v]) => [k, toFloats(v)])));
  brain.yours.moments = saved.moments; brain.yours.count = saved.count; talker.yoursText = saved.text;
  return saved.nights;
}

export const deleteYours = () => run("readwrite", (t) => t.delete(KEY));
