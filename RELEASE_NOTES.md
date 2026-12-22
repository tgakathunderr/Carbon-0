# Carbon 0 v1.0: release notes
22 December 2026 · UnikAI Lab

## What it is
A language model built on the BIB-3 brain architecture. Trained with local rules only, no backpropagation.
After pretraining the base is frozen; each user's Carbon learns new facts during sleep.

## Files
- `carbon0_device.pt` (170 MB): frozen base weights
- `carbon0_base.pt` (938 MB): the same model in full training form, for further training
- `carbon0_chat.py`: chat program (CPU). `--pure` switches off the hand-written memory rules
- `MODEL_CARD.md`, `paper/carbon0_paper.md`, `CITATION.cff`, `LICENSE` (Apache 2.0)
- `notebooks/`, `src/`, `results/logs/`: everything needed to rebuild and re-evaluate it

## Headline numbers
- Memory rules off, fact told 3x, one sleep, new chat: **69%** said in its own words (control 4%), **92%** by
  multiple choice (control 8%). Source check: carried by the weights (7/12 weights only vs 1/12 memory only).
- One night of learning: 37.5 s and 2.8 MB extra (fine-tuning all layers of a same-size
  Transformer: 128.3 s, 1.55 GB extra). About 550x less extra memory and 3.4x faster.
- Damage to general chat: +0.024 bits after 5 days (Transformer +0.044 with all layers fine-tuned, +0.022 with
  only its top two).

## Known limits
Needs repetition; own-words recall shown on one kind of fact; mixes up facts told together; fades over weeks
(~22% at 40 days vs ~70% for the Transformer); no learning during a chat without sleep; rough language
(1.118 vs 0.808 bits per character); one training seed.

## Changes in the chat program since the evaluation
- Sleep uses 160 dreams (the evaluated setting; was 80).
- New `--pure` switch.
- Includes the copy fix and fixed identity answers added after training (these are rules, not learning).
