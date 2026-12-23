// Carbon in conversation: it hears you symbol by symbol, tries a few replies in its head, and says the best one.
import { INDEX, ALPHABET, Recent } from "./brain.js";
import { answerStart, copyVoice, echoVoice, IMPORTANT, newWords, pastOf, PERSONAL_Q, selfAnswer } from "./rules.js";

const HEAT = 0.4, ECHO = 0.8, ACTOR = 0.3, DRAFTS = 4, UNSURE = -0.5, LONGEST_REPLY = 100, CONTEXT = 64;
const DONT_KNOW = "i don't know yet. can you tell me?";
const NOT_SURE = "i'm not sure. i don't know that yet. can you tell me?";

const mix = (odds, letters, weight) => {
  if (!letters.length || !weight) return odds;
  const out = odds.map((p) => (1 - weight) * p);
  for (const c of letters) out[INDEX[c]] += weight / letters.length;
  return out;
};

export const clean = (text) => [...text.trim().toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"')]
  .filter((c) => c in INDEX).join("").trim();

export class Talker {
  constructor(brain) {
    this.brain = brain; this.rules = true; this.yoursText = "";
    this.now = { senses: brain.freshState(), recent: new Recent(brain.cfg), context: "", last: null };
    this.newWords = [];
  }

  async start() { await this.hear("\n", false); }

  /** Carbon takes in these symbols (yours, or its own as it says them). Returns the bits of surprise at each. */
  async hear(text, learn, spoke = false) {
    const { brain, now } = this, syms = [...text].filter((c) => c in INDEX).map((c) => INDEX[c]);
    if (!syms.length) return [];
    const states = [];
    for (const s of syms) states.push(brain.hearSymbol(states.at(-1) ?? now.senses, s, spoke));
    const thoughts = await brain.think(states), surprise = [];
    syms.forEach((s, i) => {
      if (now.last) {
        now.recent.store(now.last.key, s);
        surprise.push(-Math.log2(now.last.odds[s] + 1e-12));
        if (learn) brain.remember(now.last, s);
      }
      now.last = thoughts[i];
    });
    now.senses = states.at(-1);
    now.context = (now.context + syms.map((s) => ALPHABET[s]).join("")).slice(-CONTEXT);
    return surprise;
  }

  /** Its voices: the forecast, what you told it (your memory) and this chat, each as loud as it is familiar. */
  voices(at) {
    const { brain } = this, { lasting, recent } = brain.standing;
    const old = brain.recallYours(at.last.key), chat = brain.recallRecent(at.recent, at.last.key);
    const a = lasting * old.familiar, r = recent * chat.familiar;
    return at.last.odds.map((p, i) => (1 - r) * ((1 - a) * p + a * old.odds[i]) + r * chat.odds[i]);
  }

  choose(draft, start, past) {
    let heard = this.voices(draft);
    if (this.rules) {
      if (start) { const e = echoVoice(past, draft.context); heard = mix(heard, e.next, ECHO * e.weight); }
      const c = copyVoice(this.newWords, draft.context, draft.copying);
      heard = mix(heard, c.next, c.weight); draft.copying = c.copying; draft.copied ||= c.next.length > 0;
    }
    const i = draft.text.length;
    if (i < start.length) return [INDEX[start[i]], heard];
    const z = heard.map((p, k) => Math.log(p + 1e-9) / HEAT + ACTOR * draft.last.actor[k]), top = Math.max(...z);
    const w = z.map((q) => Math.exp(q - top));
    let left = Math.random() * w.reduce((a, b) => a + b, 0), sym = 0;
    while (sym < w.length - 1 && (left -= w[sym]) > 0) sym++;
    return [sym, heard];
  }

  /** Several replies tried side by side in its head; nothing is stored. The one its voices back most wins. */
  async imagine(start, past) {
    const { brain, now } = this;
    const drafts = Array.from({ length: DRAFTS }, () => ({ ...now, recent: now.recent.copy(), text: "", logp: 0, copying: null, copied: false, done: false }));
    for (let i = 0; i < LONGEST_REPLY; i++) {
      const open = drafts.filter((d) => !d.done);
      if (!open.length) break;
      for (const d of open) {
        const [sym, heard] = this.choose(d, start, past), c = ALPHABET[sym];
        d.logp += Math.log(heard[sym] + 1e-9); d.text += c; d.context = (d.context + c).slice(-CONTEXT);
        d.recent.store(d.last.key, sym); d.senses = brain.hearSymbol(d.senses, sym, true);
        d.done = c === "\n" || (start !== "" && i >= start.length - 1 && ".!?".includes(c));
      }
      const thoughts = await brain.think(open.map((d) => d.senses));
      open.forEach((d, k) => { d.last = thoughts[k]; });
    }
    const score = (d) => d.logp / Math.max(d.text.length, 1) - (d.text.endsWith("\n") ? 0 : 1);
    return drafts.map((d) => ({ text: d.text, copied: d.copied, score: score(d) })).reduce((a, b) => (b.score > a.score ? b : a));
  }

  /** What it will say, and where that came from: "model", "model+copy", "saved" (looked up) or "fixed" (hand-written). */
  async compose(msg) {
    const past = this.rules ? pastOf(this.yoursText) : "", start = this.rules ? answerStart(past, this.now.context) : "";
    const self = selfAnswer(msg);
    if (self && !start) return { text: self, source: "fixed" };
    if (this.rules && !start && PERSONAL_Q.test(msg)) return { text: DONT_KNOW, source: "fixed" };
    const best = await this.imagine(start, past);
    if (this.rules && !start && best.score < UNSURE) return { text: NOT_SURE, source: "fixed" };
    return { text: best.text, source: start ? "saved" : best.copied ? "model+copy" : "model" };
  }

  async turn(text, { learn = true } = {}) {
    const msg = clean(text), { brain } = this;
    if (!msg) return null;
    brain.importance = 1 + Number(this.yoursText.split("\n").includes(msg)) + Number(IMPORTANT.test(msg));
    if (learn) this.yoursText += `${msg}\n`;
    const surprise = await this.hear(`u: ${msg}\n`, learn);
    this.newWords = newWords(msg, surprise);
    brain.importance = 1;
    await this.hear("b: ", learn);
    const { text: reply, source } = await this.compose(msg), said = reply.replace(/\n$/, "");
    await this.hear(`${said}\n`, learn, true);
    return { reply: said.trim(), source };
  }

  /** The chat is over: what comes next does not follow from it. */
  async pause() { this.now.recent.count = 0; await this.hear("\n", false); }

  async sleep(options) { await this.pause(); return this.brain.sleep(options); }

  async forget() {
    await this.pause();
    this.brain.forget(); this.yoursText = ""; this.newWords = [];
    this.now.recent.count = 0;
    await this.hear("\n", false);
  }
}
