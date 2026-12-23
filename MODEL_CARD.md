---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- backprop-free
- local-learning
- continual-learning
- bio-inspired
- sleep-consolidation
- character-level
- BIB-3
datasets:
- OpenAssistant/oasst2
- allenai/soda
- google/Synthetic-Persona-Chat
- roneneldan/TinyStories
---

# Carbon 0

**A language model that keeps learning after it's deployed: it sleeps, replays what you told it that day, and updates its own weights, with no backpropagation.**

**[Talk to Carbon 0 in your browser](https://huggingface.co/spaces/UnikAILab/Carbon-0)**. It runs on your own device, so what
you type is not sent anywhere. The first visit downloads 134 MB, and sleep needs a recent browser with WebGPU.

Carbon 0 is a small continual learning model from UnikAI Lab, built on the **BIB-3 brain architecture**. It is trained entirely with local learning rules: no backpropagation at any
stage. After pretraining, its base is frozen and each user gets a small personal layer that learns new facts
**while Carbon sleeps**.

The headline result: with every hand-written memory rule switched off, Carbon 0 is told a made-up fact three
times, sleeps once, and in a new chat says the fact back in its own words **69% of the time** (92% when choosing
among 11 answers). A source check shows this comes from its weights, not from stored text.

Carbon 0 is a research release. It is small, its language is rough, and the limits below are part of the result.

## Why it matters

Normally a model's weights are fixed once it ships, and what a chatbot remembers about you is text saved next to it and
read back in. Carbon 0 tests another way, where the model itself changes a little each night, on an ordinary CPU.

| What changed | Measured |
|---|---|
| **New facts end up in the model's own weights** | For facts told three times, one sleep takes own-words recall from 4% to **69%**, with the memory rules off |
| **Learning needs less extra memory** | 201 MB for a night, against 1,609 MB for fine-tuning all layers of a same-size Transformer (about **8x less**) and 642 MB for its top two layers (about **3x less**) |
| **Learning is quick on an ordinary CPU** | 37.5 s per night on 4 threads, against 128.3 s for all layers of that Transformer: about **3.4x faster** |
| **No backpropagation, at any stage** | Pretraining and nightly learning both use local rules only |

If this scales, an assistant could learn its user on the user's own device, with no GPU and nothing uploaded. Carbon 0
does not show that yet: it is small, it forgets over weeks, and it was measured on a cloud CPU and a laptop, not a phone. The Transformer
also keeps facts better and writes better (see the results and limits below).

## At a glance

| | |
|---|---|
| Developer | UnikAI Lab, Vihaan Agrawal |
| Architecture | BIB-3 brain architecture: local-credit cortex, hippocampus, sleep, memory voices |
| Size | 6 layers x 2048 neurons; 25.27M forward synapses, 47.67M in total (with feedback) |
| Input / output | English text, one character at a time (49 symbols) |
| Training | Local rules only, no backprop; about 6.2 h on one free Kaggle GPU |
| Training data | about 232M characters of openly licensed dialogue and simple text |
| Runs on | CPU (PyTorch); one night of learning takes 37.5 s on 4 threads of a cloud CPU, and about 201 MB of extra memory |
| Licence | Apache 2.0 (code and weights) |

## How it works

- **Cortex.** Six layers that learn from local signals only. Errors travel down through separate, learned
  feedback connections, not through backpropagation.
- **Word and letter memory.** A fading trace of recent letter groups and a memory of the last 8 words, so the
  model can follow a sentence.
- **Hippocampus.** Stores the moments of each conversation.
- **Sleep.** Replays the day's moments, mixed with general conversation, and moves them into the user's personal
  layer.
- **Life stages.** Childhood (general text) -> school (lessons) -> practice (reward learning) -> frozen base ->
  one life per user, with its own bounded personal layer and memory.

## Results

All tests use made-up words, so Carbon cannot know the answers in advance. "Multiple choice" means the right
answer is ranked against 10 others by the model's own prediction (chance is about 9%). "Own words" means Carbon
answers freely and the reply must contain the right value.

### Learning new facts in sleep, recalled in its own words (memory rules off)
Each fact told 3 times, 4 lines of other chat, one night's sleep, asked in a new chat. 48 questions: 12 each about the
colours of made-up things, names, likes and events. The score for each kind was not logged.

| condition | own words | multiple choice | damage to general chat |
|---|---|---|---|
| no learning (control) | 4% | 8% | +0.000 bits |
| **one night's sleep** | **69%** | **92%** | **+0.051 bits** |

Source check (12 of the colour questions): after sleep, with stored moments switched off, 7/12 right; with only stored moments
(personal layer reset), 1/12. The recall comes from the weights.

Example (memory rules off): *"what colour is a vrispo?"* -> *"a vrispo is brown."*
A miss from the same test: *"what colour is a thwespo?"* (told: green) -> *"a xlulb is yellow."*, the other fact told that day.

**The Transformer in its own words.** It has not been run on this told-3-times test. In an earlier test with each fact told
once (48 questions), it answered 6% in a new chat after a night of fine-tuning, and 27% with a simple lookup over its saved
notes. Carbon 0, also told once with the memory rules off, answered 4% after sleep (24 questions). So told once, neither
learns facts reliably this way, and the 69% is not a win over the Transformer.

### Keeping facts, compared with a Transformer of the same size
Chat and saved text wiped before asking, so only weights can answer. Multiple choice. Both models were tuned first (Carbon's
sleep setting from 4 options, the Transformer's learning rate from 5), and some colour facts used for tuning are also in these tests.

| test | Carbon 0 | Transformer (24.14M, fine-tuned each night with replay) |
|---|---|---|
| colour bound to the right thing / swapped | 98% / 2% | 95% / 5% |
| name | 83% | 100% |
| likes | 97% | 100% |
| event | 67% | 100% |
| facts over 5 days | 75% | 96% |
| facts over 15 days (60 questions) | 42% | not measured |
| facts over 40 days (kept, by age 0-9 / 10-19 / 20-29 / 30-39 days) | 17.5 / 15 / 32.5 / 25% | 60 / 70 / 72.5 / 70% |
| damage to general chat after 5 days / 40 days | +0.024 / +0.030 bits | +0.044 / +0.052 bits |
| one night of learning (4 cloud CPU threads) | 37.5 s | 128.3 s |
| extra memory for one night (retest) | 201 MB | 1,609 MB |

A Transformer that fine-tunes only its top two layers does about as little damage as Carbon 0 (+0.022 bits) and keeps more
over 5 days (90%). The cost of its night is below.

**What a night costs.** Each model ran one night alone in its own process, on 4 threads of a laptop CPU
([log](https://github.com/tgakathunderr/Carbon-0/blob/master/results/logs/12-23_night_cost_retest.txt), [script](https://github.com/tgakathunderr/Carbon-0/blob/master/src/night_cost.py)):

| One night | Extra memory | Time |
|---|---|---|
| Carbon 0 | 201 MB | 77 s |
| Transformer, top two layers | 642 MB | 171 s |
| Transformer, all layers | 1,609 MB | 316 s |
| Transformer, top two layers, one text window at a time | 171 MB | 189 s |

So careful fine-tuning of the top two layers can use slightly less memory than Carbon 0. *Extra* memory means what the
process used beyond what it held just before the night. It leaves out Carbon's personal layer, which is set up beforehand
(about 186 MB in this code), and the Transformer's own weights (about 97 MB).

**Correction, 23 December 2026.** Earlier versions said a night took 2.8 MB, about 550x less than the Transformer. That was
wrong. The first test ran every model in one process and counted only how much the process grew, which missed most of the
memory Carbon 0 used. The times and recall results are not affected.

### Learning during a chat, without sleep (memory rules off)
The weights change as Carbon hears you, but this gives no recall in its own words, and every learning rate tried
damaged general chat beyond the +0.05-bit limit (best: 46% multiple choice, 6% own words, +0.087 bits).
Carbon 0 learns in sleep, not mid-conversation. (Learning while awake with replay was not tested.)

### Language
Bits per character on held-out SODA dialogue (lower is better): Carbon 0 **1.118**, Transformer **0.808**.

## Hand-written parts (read this)

The default chat (`carbon0_chat.py`) includes rules that are **not** learning:
- a recall rule that finds your words in the saved chat and repeats the sentence with "my" turned into "your";
- copying of new words letter by letter;
- fixed answers to "who are you / who made you / what can you do / are you human";
- "i don't know yet. can you tell me?" for personal questions when nothing matches.

These make the product feel reliable. **Carbon's own-words results above were measured with the memory rules off.** The
comparison with the Transformer was run with them on, but its scores come from the model's own predictions, which the rules
do not enter. Run `python carbon0_chat.py carbon0_device.pt yourname --pure` to switch the memory rules
off and talk to what the weights learned. The fixed identity answers stay on in `--pure`. One of them says "i learn while we
talk"; that line is hand-written, and the tests show Carbon 0 learns in sleep, not during the chat.

## Files

| File | What it is |
|---|---|
| `carbon0_device.pt` (170 MB) | Carbon 0: the weights every result was measured on |
| `carbon0_base.pt` (938 MB) | The same model in its full training form, for anyone who wants to keep training it |
| `carbon0_chat.py` | Chat program (CPU) |

## Use

Paper: [PDF](https://github.com/tgakathunderr/Carbon-0/blob/master/paper/carbon0_paper.pdf)

Code, notebooks and logs: [https://github.com/tgakathunderr/Carbon-0](https://github.com/tgakathunderr/Carbon-0)


```bash
pip install torch numpy
python carbon0_chat.py carbon0_device.pt yourname          # product chat (with memory rules)
python carbon0_chat.py carbon0_device.pt yourname --pure   # memory rules off
```
On Windows, run `mkdir \tmp` once first (the program writes a temporary file there while loading), or set `TMPDIR` to a
folder that exists.

Commands: `/sleep` (learn today's chat), `/new` (new chat), `/forget` (fresh Carbon), `/quit`.
Each user's Carbon is saved in `~/.carbon0/<name>.pt`.

## Limitations

- **Needs repetition.** Told 3 times, 69% recall after sleep. In an earlier test where facts were told once
  (mixed kinds of fact, 24 questions), recall after sleep was 4%.
- **Small tests.** The own-words test has 48 questions, 12 for each of four kinds of fact. The source check has 12, all
  about colours.
- **Mixes up facts told together.** In the logged replies of the told-3-times tests, every miss gave the
  other fact told that day.
- **Fades over weeks.** The personal layer has a size cap; once full, each night shrinks the whole layer. We think
  that is why stored facts fade, but have not proved it. A fix is designed but not yet tested.
- **Damage sits at the limit** (+0.051 bits per night in the own-words test).
- **Rough language.** Replies often wander, especially right after being told a fact.
- **Evidence limits.** One training seed. The comparison model is a Transformer, not Carbon's own network trained
  with backprop. The Transformer's own-words test used facts told once, not 3 times. Costs were measured on a Kaggle CPU and a laptop, not a phone.
- Not for factual questions, advice, or any safety-relevant use.

## Training data

| Source | Share | Licence |
|---|---|---|
| Topical-Chat (Amazon) | dialogue, ~65% together | CDLA-Sharing-1.0 |
| OpenAssistant OASST2 | dialogue | Apache 2.0 |
| SODA (generated by GPT-3.5) | dialogue | CC BY 4.0 |
| Synthetic-Persona-Chat (Google; LLM-generated) | dialogue | CC BY 4.0 |
| Simple English Wikipedia | simple text, ~30% together | CC BY-SA 4.0 / GFDL |
| TinyStories (generated by GPT-3.5/4) | simple text | CDLA-Sharing-1.0 |
| Lessons written for Carbon 0 | ~5% | UnikAI Lab |

Every source allows commercial use. 1% of each source was held out for scoring. Several sources were generated by
other language models.

## Citation

```bibtex
@misc{agrawal2026carbon0,
  title  = {Carbon 0: A Backprop-Free Language Model That Learns New Facts in Sleep},
  author = {Agrawal, Vihaan},
  year   = {2026},
  publisher = {UnikAI Lab},
  note   = {Model built on the BIB-3 brain architecture, https://github.com/tgakathunderr/BIB-3}
}
```
