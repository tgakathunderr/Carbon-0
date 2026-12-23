// The hand-written parts of Carbon's chat, ported from carbon0_chat.py. None of this is learning.
const FLIP = [[/\bi'm\b/g, "you're"], [/\bi am\b/g, "you are"], [/\bmy\b/g, "your"], [/\bmine\b/g, "yours"],
  [/\bmyself\b/g, "yourself"], [/\bme\b/g, "you"], [/\bi\b/g, "you"]];
export const PERSONAL_Q = /^(what|who|where|when|which|how old)\b.*(\bmy\b|\bdid i\b|\bdo i (love|like|hate|have)\b|\bam i\b)/;
export const IMPORTANT = new RegExp("\\b(remember|important|never forget|don't forget|love|hate|died|passed away|birthday|" +
  "got the job|married|broke up|exam|scared|afraid|allergic|my name)\\b");
const GENERIC = new Set(("what who where when which how is are was were my i me you your a an the do does did go went on in at " +
  "to of called colour color have has it its this that and or").split(" "));
const ABOUT_ITSELF = /^\s*(i|i'm|im|i've|i'll|i'd|my|me|we|our)\b/;
const LONGEST = 12, SHORTEST = 5;
const COPY_NEW = 0.9, COPY_START = 0.5;

// One change from carbon0_chat.py: there, two of these lines say "i learn while we talk". Tests show it learns asleep.
const SELF = [
  [/\bare you (a |an )?(human|person|real|robot|bot|ai|machine|alive)\b/, "no, i'm carbon, a small ai. but i like talking with you."],
  [/\bwho (made|built|created|trained) you\b|\bwhere are you from\b/, "unikai lab made me. i'm carbon, a small ai."],
  [/\bwhat can you do\b/, "i can chat, and i remember what you tell me. i learn when i sleep."],
  [/\b(who|what) are you\b|\bwhat('s| is) your name\b|\bintroduce yourself\b/, "i'm carbon, a small ai from unikai lab. i learn when i sleep."],
];

export const selfAnswer = (msg) => SELF.find(([pattern]) => pattern.test(msg))?.[1] ?? null;

const replyIn = (context) => { const k = context.lastIndexOf("b: "); return k >= 0 ? context.slice(k + 3) : ""; };

/** What you told it before this message (not your questions), one line per message. */
export function pastOf(text) {
  const last = text.replace(/\n+$/, "").lastIndexOf("\n");
  const past = last >= 0 ? text.slice(0, last + 1) : "";
  return past.split("\n").filter((l) => l && !l.trimEnd().endsWith("?")).map((l) => `${l}\n`).join("");
}

/** Words in your message it found hard to predict, with the one or two words that came before each. */
export function newWords(msg, surprise) {
  const text = `u: ${msg}\n`, out = [];
  for (const m of text.matchAll(/[a-z0-9']+/g)) {
    const a = m.index, b = a + m[0].length;
    if (b - a < 3 || a < 3) continue;
    const mean = surprise.slice(a + 1, b).reduce((x, y) => x + y, 0) / Math.max(b - a - 1, 1);
    if (mean > 2) out.push([m[0], text.slice(3, a).match(/([a-z0-9']+ ){1,2}$/)?.[0] ?? ""]);
  }
  return out;
}

/** Copying: finishes a new word the way you said it. Returns the letters it offers, their weight, and the word in hand. */
export function copyVoice(words, context, copying) {
  if (!words.length) return { next: [], weight: 0, copying };
  const reply = replyIn(context), part = reply.match(/[a-z0-9']*$/)[0], next = [];
  let hand = part ? copying : null, weight = 0;
  for (const [word, before] of words) {
    const started = hand === word || part.length >= 3;
    if (part && started && word.startsWith(part) && word.length > part.length) {
      next.push(word[part.length]); weight = COPY_NEW; hand = word;
    } else if (!part && before && reply.endsWith(before) && !next.length) {
      next.push(word[0]); weight = Math.max(weight, COPY_START); hand = word;
    }
  }
  return { next, weight, copying: hand };
}

/** Recall by the letters themselves: what followed this stretch of the reply when you said it. */
export function echoVoice(past, context) {
  const reply = replyIn(context);
  if (!past || ABOUT_ITSELF.test(reply.split(/[.!?]\s*/).at(-1))) return { next: [], weight: 0 };
  for (let L = Math.min(LONGEST, reply.length); L >= SHORTEST; L--) {
    const key = reply.slice(-L), next = [];
    for (let i = past.indexOf(key); i !== -1 && next.length < 64; i = past.indexOf(key, i + 1)) {
      if (i + L < past.length) next.push(past[i + L]);
    }
    if (next.length) return { next, weight: Math.min(1, (L - 3) / 4) };
  }
  return { next: [], weight: 0 };
}

const lastBefore = (text, mark, end) => { const i = text.slice(0, end).lastIndexOf(mark); return i; };

/** If your question names something you told it, the saved sentence, turned to Carbon's point of view. */
export function answerStart(past, context) {
  if (!past) return "";
  let q = context.slice(0, context.lastIndexOf("b: ")).replace(/\n+$/, "");
  if (q.includes("u: ")) q = q.slice(q.lastIndexOf("u: ") + 3);
  if (!q.trimEnd().endsWith("?")) return "";
  q = q.replace(/[?!. ]+$/, "");
  for (let L = Math.min(LONGEST, q.length); L > 5; L--) {
    for (let a = q.length - L; a >= 0; a--) {
      const key = q.slice(a, a + L);
      if (!/^\w/.test(key) || (a && /[a-z0-9]/.test(q[a - 1]))) continue;
      if (!(key.match(/[a-z0-9']+/g) ?? []).some((w) => !GENERIC.has(w))) continue;
      const i = past.indexOf(key);
      if (i === -1) continue;
      const cut = Math.max(...[". ", "! ", ", ", "\n", "? "].map((m) => lastBefore(past, m, i)));
      const begin = cut === -1 ? 0 : cut + (past[cut] === "\n" ? 1 : 2);
      const ends = [".", "!", "\n"].map((m) => past.indexOf(m, i + L)).filter((e) => e !== -1);
      const fact = `${past.slice(begin, ends.length ? Math.min(...ends) : past.length).trimEnd()}.`;
      return FLIP.reduce((s, [pattern, to]) => s.replace(pattern, to), fact);
    }
  }
  return "";
}
