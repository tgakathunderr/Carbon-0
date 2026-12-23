// Compares the JavaScript port with numbers from the original Python model (tests/make_reference.py).
//   node tests/node_parity.mjs rules|codes|chat
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { RandomCodes } from "../js/codes.js";
import { HALF, toHalf } from "../js/half.js";
import { Brain, INDEX, Recent } from "../js/brain.js";
import { CpuNet } from "../js/cpu.js";
import { Talker, clean } from "../js/talker.js";
import * as rules from "../js/rules.js";
import { compareHearing, worst } from "./compare.js";

const at = (p) => new URL(p, import.meta.url), json = (p) => JSON.parse(readFileSync(at(p), "utf8"));
const odds = (letters) => { if (!letters.length) return null; const o = new Array(49).fill(0); letters.forEach((c) => { o[INDEX[c]] += 1 / letters.length; }); return o; };
const VIEWS = { float16: Uint16Array, float32: Float32Array, int32: Int32Array, uint8: Uint8Array };

const checks = {
  rules() {
    const cases = json("./rules.json"), used = { start: 0, copy: 0, echo: 0, self: 0 };
    for (const c of cases) {
      assert.equal(rules.pastOf(c.text), c.past);
      const start = rules.answerStart(c.past, `u: ${c.q}\nb: `.slice(-64));
      assert.equal(start, c.start); used.start += !!start;
      assert.equal(rules.selfAnswer(c.q) !== null, c.self !== null); used.self += c.self !== null;
      assert.equal(rules.PERSONAL_Q.test(c.q), c.personal); assert.equal(rules.IMPORTANT.test(c.q), c.important);
      const copy = rules.copyVoice(c.words, c.context, c.was), echo = rules.echoVoice(c.past, c.context);
      assert.equal(copy.copying, c.copying, JSON.stringify(c));
      for (const [mine, theirs, name] of [[copy, c.copy, "copy"], [echo, c.echo, "echo"]]) {
        assert.equal(mine.next.length > 0, theirs[0] !== null); used[name] += theirs[0] !== null;
        if (theirs[0]) { assert.ok(worst(odds(mine.next), theirs[0]) < 1e-6); assert.ok(Math.abs(mine.weight - theirs[1]) < 1e-9); }
      }
    }
    assert.ok(Object.values(used).every((n) => n > 10), JSON.stringify(used));
    assert.equal(clean('  Hi, it’s 5% — ok? é '), "hi, it's 5  ok?");
    console.log(`rules: ${cases.length} situations identical`, used);
  },
  codes() {
    for (let h = 0; h < 65536; h++) if (Number.isFinite(HALF[h]) && h !== 0x8000) assert.equal(toHalf(HALF[h]), h);
    const { codes } = json("./reference.json");
    for (const [name, seed, rows, dim] of [["lex", 12345, 32768, 256], ["word", 54321, 65536, 512]]) {
      const mine = new RandomCodes(seed, rows, dim);
      const gap = Math.max(...Object.entries(codes[name]).map(([r, v]) => worst(mine.row(+r), v)));
      assert.ok(gap < 1e-6, `${name} ${gap}`); console.log(`${name} codes: largest gap ${gap.toExponential(1)}`);
    }
  },
  async chat() {
    const manifest = json("../weights/manifest.json"), file = readFileSync(at("../weights/chat.bin"));
    const chat = Object.fromEntries(Object.entries(manifest.files["chat.bin"].arrays).map(([k, { offset, shape, type }]) =>
      [k, new VIEWS[type](file.buffer.slice(file.byteOffset + offset, file.byteOffset + offset + shape.reduce((a, b) => a * b, 1) * VIEWS[type].BYTES_PER_ELEMENT))]));
    const talker = new Talker(new Brain(new CpuNet(chat), chat, manifest)), ref = json("./reference.json");
    await talker.start();
    const short = { ...ref, lines: ref.lines.slice(0, 2), hear: ref.hear.slice(0, 2) };
    console.log("cpu chat, largest gaps:", await compareHearing(talker, short));
  },
};
await checks[process.argv[2]]();
