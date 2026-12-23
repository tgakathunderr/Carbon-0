export const worst = (a, b) => { let m = 0; for (let i = 0; i < b.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

/** Plays the reference conversation and returns the largest gap to the Python model; throws if any is too big. */
export async function compareHearing(talker, ref, limits = { odds: 2e-3, key: 2e-3, heard: 3e-3, actor: 5e-3, surprise: 3e-2 }) {
  const gaps = Object.fromEntries(Object.keys(limits).map((k) => [k, 0]));
  const check = (want) => {
    const { last } = talker.now;
    for (const [k, mine] of [["odds", last.odds], ["key", last.key], ["actor", last.actor], ["heard", talker.voices(talker.now)]]) {
      gaps[k] = Math.max(gaps[k], worst(mine, want[k]));
    }
  };
  const { newWords } = await import("../js/rules.js");
  for (const [i, line] of ref.lines.entries()) {
    const want = ref.hear[i], surprise = await talker.hear(`u: ${line}\n`, true);
    check(want); gaps.surprise = Math.max(gaps.surprise, worst(surprise, want.surprise));
    if (JSON.stringify(newWords(line, surprise)) !== JSON.stringify(want.words)) throw new Error(`new words differ in "${line}"`);
    await talker.hear("b: ", true); await talker.hear("ok, that is nice.\n", true, true); check(want.after);
  }
  for (const [k, limit] of Object.entries(limits)) if (!(gaps[k] < limit)) throw new Error(`${k} differs by ${gaps[k]}`);
  return gaps;
}
