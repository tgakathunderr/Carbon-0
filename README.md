# Carbon 0

**A language model that keeps learning after it's deployed: it sleeps, replays what you told it that day, and updates its own weights, with no backpropagation.**

**[Talk to Carbon 0 in your browser](https://huggingface.co/spaces/UnikAILab/Carbon-0)**. It runs on your own device, so what
you type is not sent anywhere. The first visit downloads 134 MB, and sleep needs a recent browser with WebGPU.

Made by UnikAI Lab. Built on the [BIB-3 brain architecture](https://github.com/tgakathunderr/BIB-3).

Carbon 0 is trained with local learning rules only: no backpropagation at any stage. After pretraining its base is
frozen; each user gets a small personal layer that learns during sleep. With every hand-written memory rule
switched off, Carbon 0 is told a made-up fact three times, sleeps once, and in a new chat says it back in its own
words 69% of the time, from its weights.

```
you: a vrispo is brown.         (x3, among other chat)
/sleep
/new
you: what colour is a vrispo?
carbon: a vrispo is brown.      (memory rules off)
```
This answer is from the [test log](results/logs/12-22d_learning_while_chatting.txt). It does not always work: in the same test,
"what colour is a thwespo?" got "a xlulb is yellow", the other fact told that day.

## Why it matters

Normally a model's weights are fixed once it ships, and what a chatbot remembers about you is text saved next to it and
read back in. Carbon 0 tests another way, where the model itself changes a little each night, cheaply.

| What changed | Measured |
|---|---|
| **New facts end up in the model's own weights** | For facts told three times, one sleep takes own-words recall from 4% to **69%**, with the memory rules off |
| **Learning needs very little extra memory** | 2.8 MB per night, against 1,550.8 MB for fine-tuning all layers of a same-size Transformer: about **550x less** |
| **Learning is quick on an ordinary CPU** | 37.5 s per night on 4 threads, against 128.3 s: about **3.4x faster** |
| **No backpropagation, at any stage** | Pretraining and nightly learning both use local rules only |

If this scales, an assistant could learn its user on the user's own device, with no GPU and nothing uploaded. Carbon 0
does not show that yet: it is small, it forgets over weeks, and it was measured on a cloud CPU, not a phone. The Transformer
also keeps facts better and writes better (see the results and limits below).

## Quick start

```bash
pip install torch numpy
python carbon0_chat.py carbon0_device.pt yourname --pure
```
On Windows, run `mkdir \tmp` once first (the program writes a temporary file there while loading), or set `TMPDIR` to a
folder that exists.

Weights: `carbon0_device.pt` (170 MB) on [Hugging Face](https://huggingface.co/UnikAILab/Carbon-0). Drop `--pure` for the product chat, which adds
hand-written memory rules (see the model card).

## Key results

| | Carbon 0 | Same-size Transformer (all layers fine-tuned, with replay) |
|---|---|---|
| Told 3x, after one sleep, says the fact in its own words (rules off) | 69% (control 4%) | not tested |
| Told once, after one night, says the fact in its own words (rules off) | 4% | 6% (27% with a note lookup) |
| Told 3x, after one sleep, picks it among 11 options | 92% (control 8%) | not tested |
| Facts kept over 5 days (multiple choice) | 75% | 96% |
| Facts kept over 40 days | about 22% | about 70% |
| Damage to general chat after learning | +0.024 bits | +0.044 bits |
| One night of learning, 4 CPU threads | 37.5 s, 2.8 MB extra | 128.3 s, 1550.8 MB extra |
| Bits per character, held-out dialogue | 1.118 | 0.808 |

A Transformer that fine-tunes only its top two layers does about as little damage as Carbon 0 (+0.022 bits) and keeps more
over 5 days (90%). The cost of its night was not measured, so the cost comparison is with all-layer fine-tuning only.

The memory figures are the *extra* memory used while learning. They leave out Carbon's personal layer, which is set up
beforehand (about 186 MB in this code), and the Transformer's own weights (about 97 MB). The whole test process used 2.9 GB
for Carbon 0 and 3.4 GB for the Transformer.

Full tables, method and limits: `MODEL_CARD.md` and the paper ([PDF](paper/carbon0_paper.pdf), [text](paper/carbon0_paper.md)).

## Repository

| Path | What |
|---|---|
| `carbon0_chat.py` | Run Carbon 0 (CPU). `--pure` switches the memory rules off |
| `space/` | The browser version (JavaScript and WebGPU), with the tests that compare it with the Python original |
| `notebooks/` | Kaggle notebooks: dataset, training, evaluation, sleep and in-chat learning tests |
| `src/` | Source of the training and evaluation notebooks |
| `results/` | Logs of every run reported |
| `paper/` | Paper: PDF, text version and LaTeX source |

## Reproduce

1. Run `notebooks/1_build_dataset.ipynb` on Kaggle (CPU).
2. Run `notebooks/2_train_v10.ipynb` on a Kaggle GPU with the dataset attached (about 7.5 h: 6.2 h of training, then its tests).
3. Run `notebooks/3_evaluate_v10.ipynb` (GPU) and `notebooks/6_learning_while_chatting` (CPU).

## Limitations

Needs repetition (told once: 4% recall after sleep); small tests (48 own-words questions over four kinds of fact); mixes up
facts told together; fades over weeks; rough language; one training seed; compared with a Transformer, not with the same
network trained by backprop. Details in the model card.

## Licence

Code and weights: Apache 2.0. Training data keeps its own licences (all allow commercial use; see the model card).

## Citation

See `CITATION.cff`.
