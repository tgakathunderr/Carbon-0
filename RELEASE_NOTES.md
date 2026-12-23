# Carbon 0 v1.0: release notes
22 December 2026 · UnikAI Lab

## What it is
A language model built on the BIB-3 brain architecture. Trained with local rules only, no backpropagation.
After pretraining the base is frozen; each user's Carbon learns new facts during sleep.

- **Talk to it in your browser:** https://huggingface.co/spaces/UnikAILab/Carbon-0 (the first visit downloads 134 MB; sleep needs WebGPU)
- **Weights:** https://huggingface.co/UnikAILab/Carbon-0
- **Paper:** https://github.com/tgakathunderr/Carbon-0/blob/master/paper/carbon0_paper.pdf

## Files
- `carbon0_device.pt` (170 MB, on Hugging Face): frozen base weights
- `carbon0_base.pt` (938 MB, on Hugging Face): the same model in full training form, for further training
- `carbon0_chat.py`: chat program (CPU). `--pure` switches off the hand-written memory rules
- `MODEL_CARD.md`, `paper/` (PDF, text and LaTeX source), `CITATION.cff`, `LICENSE` (Apache 2.0)
- `space/`: the browser version (JavaScript and WebGPU)
- `notebooks/`, `src/`, `results/logs/`: everything needed to rebuild and re-evaluate it

## Headline numbers
- Memory rules off, fact told 3x, one sleep, new chat: **69%** said in its own words (control 4%), **92%** by
  multiple choice (control 8%). Source check: carried by the weights (7/12 weights only vs 1/12 memory only).
- One night of learning takes 37.5 s on 4 cloud CPU threads, against 128.3 s for fine-tuning all layers of a same-size
  Transformer: about 3.4x faster.
- It needs 201 MB of extra memory, against 1,609 MB for all layers (about 8x less) and 642 MB for the top two layers
  (about 3x less). Fine-tuning the top two layers one text window at a time needs 171 MB, slightly less than Carbon 0.
- **Correction, 23 December 2026:** these notes first said 2.8 MB and about 550x less. That was wrong: the first test missed
  most of the memory Carbon 0 used. `src/night_cost.py` is the corrected test.
- Damage to general chat: +0.024 bits after 5 days (Transformer +0.044 with all layers fine-tuned, +0.022 with
  only its top two). In the 69% test above, one night cost +0.051 bits.

## Known limits
Needs repetition; small tests (48 own-words questions, 12 for each of four kinds of fact); mixes up facts told together; fades over weeks
(~22% at 40 days vs ~70% for the Transformer); no learning during a chat without sleep; rough language
(1.118 vs 0.808 bits per character); one training seed.

## Changes in the chat program since the evaluation
- Sleep uses 160 dreams (the evaluated setting; was 80).
- New `--pure` switch.
- Includes the copy fix and fixed identity answers added after training (these are rules, not learning).
