import { loadFile, loadManifest } from "./weights.js";
import { findGpu, GpuNet } from "./gpu.js";
import { CpuNet } from "./cpu.js";
import { Brain } from "./brain.js";
import { Talker, clean } from "./talker.js";
import { deleteYours, loadYours, saveYours } from "./store.js";
import { $, el, setProgress, showCarbon, showEvent, showThinking, showYou } from "./view.js";

const WEIGHTS = "weights", MB = 1e6;
const COLOURS = ["green", "blue", "red", "yellow", "purple", "orange", "black", "white", "pink", "brown", "grey"];
const CONFIRM_MS = 5000;
const TOLD = 3;                                  // times a fact is told in the guided test
const OTHER_CHAT = ["it's sunny here.", "i'm listening to music."];
const CHIPS = ["hi! how are you?", "a zorblet is green.", "what colour is a zorblet?", "who are you?"];
const CONTROLS = ["say", "send", "fresh", "forget", "rules", "word", "colour"];

const app = { talker: null, nights: 0, busy: false, sleepReady: false };

function refresh() {
  for (const id of CONTROLS) $(id).disabled = app.busy;
  for (const b of $("chips").children) b.disabled = app.busy;
  $("sleep").disabled = app.busy || !app.sleepReady || !app.talker?.brain.canDream();
  $("runTest").disabled = app.busy || !app.sleepReady;
  $("day").textContent = `Day ${app.nights + 1}`;
}

/** Runs one thing at a time, and says so plainly if it fails. */
async function doing(work, focus = true) {
  if (app.busy) return;
  app.busy = true; refresh();
  try { await work(); } catch (e) {
    console.error(e); showEvent(`Something went wrong: ${e.message} Reload the page to try again.`);
  } finally {
    app.busy = false; refresh();
    if (focus && matchMedia("(pointer: fine)").matches) $("say").focus();
  }
}

async function exchange(text, learned) {
  showYou(text);
  const waiting = showThinking();
  try {
    const { reply, source } = await app.talker.turn(text);
    showCarbon(reply, source, learned?.(reply));
    return reply;
  } finally { waiting.remove(); }
}

const replayed = () => app.talker.yoursText.split("\n").filter(Boolean);

async function sleepNow() {
  const lines = replayed(), started = performance.now();
  $("night").hidden = false; setProgress($("nightBar"), 0); $("nightText").textContent = "Falling asleep";
  try {
    const slept = await app.talker.sleep({ onDream: (n, all) => {
      setProgress($("nightBar"), n / all);
      const left = Math.round(((performance.now() - started) / n) * (all - n) / 1000);
      $("nightText").textContent = `Dream ${n} of ${all}. About ${left} seconds left.`;
      if (n % 8 === 1) $("dream").textContent = lines[Math.floor(Math.random() * lines.length)] ?? "";
    } });
    if (!slept) return false;
  } finally { $("night").hidden = true; $("dream").textContent = ""; }
  app.nights++;
  showEvent(`Carbon slept. Day ${app.nights + 1}, new chat`);
  try { await saveYours(app.talker, app.nights); $("sleepNote").textContent = "What it learned is kept in this browser."; }
  catch (e) { console.warn(e); $("sleepNote").textContent = "This browser would not store what it learned, so it lasts until you close the page."; }
  return true;
}

function setRules(on) { $("rules").checked = on; app.talker.rules = on; }

async function guidedTest() {
  const word = clean($("word").value).replace(/[^a-z]/g, ""), colour = $("colour").value, { talker } = app;
  if (word.length < 3) { $("word").focus(); return; }
  const ask = `what colour is a ${word}?`;
  setRules(false);
  showEvent("Memory rules off. A new chat, and one new fact");
  await talker.pause();
  for (let i = 0; i < TOLD; i++) await exchange(`a ${word} is ${colour}.`);
  for (const line of OTHER_CHAT) await exchange(line);
  if (!(await sleepNow())) return;
  const right = (reply) => reply.includes(colour);
  const reply = await exchange(ask, (r) => (right(r) ? "Written by the model after one sleep, with memory rules off" : null));
  showEvent(right(reply) ? "It got it right. The memory rules are still off" : `It missed: the answer was ${colour}. In our test, 69% of facts came back`);
}

async function startOver() {
  await app.talker.forget(); await deleteYours().catch(console.warn);
  app.nights = 0; $("log").replaceChildren(); $("sleepNote").textContent = "";
  showEvent("A fresh Carbon. It knows nothing about you");
}

/** Asks on the button itself: pages inside a frame (as on Hugging Face) can't open a confirm box. */
function askFirst(button, question, action) {
  const label = button.textContent; let timer = null;
  const settle = () => { clearTimeout(timer); timer = null; button.textContent = label; };
  button.onclick = () => {
    if (timer) { settle(); action(); return; }
    button.textContent = question; timer = setTimeout(settle, CONFIRM_MS);
  };
}

async function getReadyToSleep(manifest) {
  const note = $("sleepNote");
  if (!app.talker.brain.net.prepareSleep) {
    note.textContent = "This browser can't use your graphics chip (WebGPU), so Carbon can chat slowly but can't sleep. Try a recent Chrome, Edge or Safari on a computer.";
    return;
  }
  try {
    const night = await loadFile(WEIGHTS, "sleep.bin", manifest, (got, all) => {
      note.textContent = `Getting ready to sleep: ${Math.round((100 * got) / all)}%`;
    });
    app.talker.brain.prepareSleep(night); app.sleepReady = true;
    note.textContent = "A night takes about a minute on a laptop.";
  } catch (e) { console.error(e); note.textContent = `Sleep isn't available: ${e.message}`; }
  refresh();
}

async function makeNet(chat, manifest) {
  const device = await findGpu().catch((e) => { console.warn(e); return null; });
  if (!device) return new CpuNet(chat);
  device.lost.then(({ reason, message }) => {
    if (reason === "destroyed") return;
    console.error(message); $("night").hidden = true; app.busy = true; refresh();
    showEvent("Your graphics chip stopped responding. Reload the page to wake Carbon again");
  });
  return new GpuNet(device, chat, manifest);
}

async function wake() {
  $("wake").hidden = true; $("size").hidden = true; $("loading").hidden = false;
  $("loadText").textContent = "Starting the download";
  try {
    const manifest = await loadManifest(WEIGHTS);
    const chat = await loadFile(WEIGHTS, "chat.bin", manifest, (got, all) => {
      setProgress($("bar"), got / all); $("loadText").textContent = `${Math.round(got / MB)} of ${Math.round(all / MB)} MB. You can chat while the rest arrives.`;
    });
    $("loadText").textContent = "Waking up";
    await new Promise((done) => setTimeout(done, 30));       // let the text show before the heavy start
    app.talker = new Talker(new Brain(await makeNet(chat, manifest), chat, manifest));
    await app.talker.start();
    if (app.talker.brain.net.exportLayer) app.nights = await loadYours(app.talker).catch((e) => { console.warn(e); return 0; });
    $("intro").hidden = true; $("room").hidden = false;
    showEvent(app.nights ? `Welcome back. Carbon has slept ${app.nights} ${app.nights === 1 ? "night" : "nights"} with you` : "Carbon is awake. It knows nothing about you yet");
    refresh(); getReadyToSleep(manifest);
  } catch (e) {
    console.error(e);
    $("loading").hidden = true; $("wake").hidden = false; $("size").hidden = false;
    $("wake").textContent = "Try again"; $("size").textContent = `Carbon 0 could not start. ${e.message}`;
  }
}

$("colour").append(...COLOURS.map((c) => el("option", { value: c, text: c })));
$("chips").append(...CHIPS.map((text) => el("button", { type: "button", text, onclick: () => doing(() => exchange(text)) })));
$("wake").onclick = wake; $("wake").disabled = false;      // off in the HTML, so an early click is not lost
$("form").onsubmit = (e) => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (!text || app.busy) return;
  if (!clean(text)) { showEvent("Carbon only knows English letters, numbers and simple punctuation"); return; }
  $("say").value = ""; doing(() => exchange(text));
};
$("sleep").onclick = () => doing(sleepNow);
$("fresh").onclick = () => doing(async () => { await app.talker.pause(); showEvent("New chat"); });
askFirst($("forget"), "Erase what it learned?", () => doing(startOver));
$("rules").onchange = (e) => { app.talker.rules = e.target.checked; showEvent(e.target.checked ? "Memory rules on" : "Memory rules off"); };
$("test").onsubmit = (e) => { e.preventDefault(); if (app.sleepReady) doing(guidedTest, false); };
