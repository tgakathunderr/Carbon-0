# Carbon 0: A Backprop-Free Language Model That Learns New Facts in Sleep

**Vihaan Agrawal**, UnikAI Lab
Draft, December 2026 (corrected 23 December)

## Abstract

Language models learn in a training run and are then frozen; what they appear to remember about a user is held in
the prompt or in an external store, not in their weights. We present Carbon 0, a 25M-forward-synapse conversational
model built on the BIB-3 brain architecture and trained entirely with local learning rules, without
backpropagation at any stage. After pretraining, Carbon 0's base is frozen and each user receives a small, bounded
personal layer that is updated only during sleep, by replaying the day's stored moments mixed with general
conversation. With all hand-written memory rules disabled, Carbon 0 is told a made-up fact three times, sleeps
once, and, in a new conversation, states the fact in its own words in 69% of 48 questions over four kinds of fact (control: 4%) and ranks
it first among 11 options in 92% (control: 8%). Disabling stored moments after sleep leaves recall largely intact
(7/12 vs 8/12), while disabling the personal layer removes it (1/12), which points to the weights as the source. One
night of learning takes 37.5 s on four CPU threads, against 128.3 s for nightly fine-tuning of all layers of a same-size
Transformer. In a separate retest it needs 201 MB of extra memory, against 1,609 MB for all layers and 642 MB for the top
two (171 MB when those are fed one window at a time). It damages general dialogue less (+0.024 vs +0.044 bits
per character; +0.022 when the Transformer fine-tunes only its top two layers). Carbon 0 keeps facts less well over weeks (about 22% vs 70% at 40 days), needs repetition, and its
language is weaker (1.118 vs 0.808 bits per character). Learning during conversation without sleep changes the
weights but yields no usable recall and damages the model. We release the model, code, notebooks and the logs of the
reported tests.

## 1. Introduction

Continual learning after pretraining, without forgetting what the model already knows, remains open for language
models. Deployed systems simulate memory with long contexts or retrieval; the weights do not change. Fine-tuning
does change them, but needs backpropagation, optimiser state and memory far beyond a phone, and risks damaging the
base model.

Brains take a different route: experience is stored quickly in the hippocampus and consolidated into cortex during
sleep, using local synaptic changes. Carbon 0 asks whether a language model built on that plan, and trained only
with local rules, can talk, and then learn new facts after pretraining, in its weights, on a CPU.

Our contributions:
1. A conversational language model trained end to end with local learning rules (no backpropagation), on about
   232M characters, in about 6.2 hours on one free cloud GPU.
2. A per-user life after pretraining: frozen base, bounded personal layer, hippocampal memory, nightly sleep.
3. Evidence that sleep writes new facts into the weights well enough for the model to state them in its own words
   in a new conversation, with all hand-written memory rules disabled, plus a source check that separates weights
   from stored memory.
4. A comparison with a same-size Transformer on retention, damage and cost, and a negative result for learning
   during conversation without sleep.
5. A public account of where the model fails, including an earlier overstatement of our own results (Section 6.4).

## 2. Related work

**Language models without backpropagation.** Direct feedback alignment trained Transformers on WikiText-103, with
parts still trained by backpropagation ([Launay 2020](https://doi.org/10.48550/arXiv.2006.12878)). Time-local
predictive learning reached small-scale language modelling ([Gordon 2019](https://doi.org/10.48550/arXiv.1912.01116)).
The closest work is CMP, a roughly 6.5M-parameter local-learning byte-level model trained on 15 domains in sequence with
much less forgetting than a Transformer, at a large cost in modelling quality and without dialogue
([Atmuri 2026](https://doi.org/10.48550/arXiv.2607.26523)). Carbon 0 differs in holding conversations, in learning
individual facts after pretraining, and in consolidating them through sleep.

**Sleep and consolidation.** Sleep-like replay with Hebbian plasticity reduces forgetting in image classifiers
([Tadros 2022](https://doi.org/10.1038/s41467-022-34938-7)). Complementary learning systems theory describes fast
hippocampal storage and slow cortical consolidation ([Kumaran 2016](https://doi.org/10.1016/j.tics.2016.05.004)).
Replay can explain much of the benefit reported for such systems
([Valencia Niño 2026](https://doi.org/10.3390/analytics5040053)); Carbon 0 also relies on replay, and we report it
as part of the method.

Two recent papers study sleep in language models directly. Behrouz et al. consolidate short-term memories into long-term
parameters by distillation and reinforcement learning, followed by a "dreaming" phase
([Behrouz 2026](https://doi.org/10.48550/arXiv.2606.03979)). Lee et al. turn recent context into persistent fast weights
through offline passes and a learned local rule, for long-horizon reasoning
([Lee 2026](https://doi.org/10.48550/arXiv.2605.26099)). Carbon 0 differs in using local rules for pretraining as well as
sleep, and in testing whether single facts told in conversation can be stated in a later one. We have not compared against
either method.

**Fast weights in language models.** The Dragon Hatchling uses Hebbian updates as working memory during inference,
but its parameters are trained by backpropagation and it leaves moving that memory into long-term weights to future
work ([Kosowski 2025](https://doi.org/10.48550/arXiv.2509.26507)).

## 3. Model

Carbon 0 uses the following parts of the BIB-3 brain architecture.

- **Cortex.** Six layers of 2048 rate neurons running in continuous time, one character per step. Each layer learns
  from a local error; errors are carried downward by a separate set of learned feedback synapses, not by the
  transpose of the forward weights, and no gradient is propagated. Per-neuron gains adapt locally. Read-outs
  predict the next symbol (forecast), choose actions (actor) and estimate value (critic).
- **Letter and word memory.** A fading sum of fixed random codes for recent 3- and 4-letter groups (256 dimensions,
  decay 0.85), and a memory of the last 8 words in separate slots (512 dimensions, decay 0.9). These let the cortex
  bind a word to what is said about it.
- **Hippocampus.** Stores (state, next symbol) pairs as moments; recalled moments act as a memory voice that can be
  mixed into speech, weighted by a learned standing and by familiarity.
- **Sleep.** Replays stored moments as dreams, interleaved with general conversation, and applies the cortex's local
  learning rule to the personal layer. Moments carry an importance weight (raised for repeated facts).
- **Dopamine.** An actor-critic used in a practice stage.

**Size.** 25.27M forward synapses; 47.67M including feedback and fixed connections. Alphabet of 49 symbols.

**Personal layer.** After pretraining, the base is frozen (checked by hash). Each user's Carbon adds a personal
layer on the top two cortical layers and the read-outs. Its size is capped at 15% of the base layer's norm; when an update exceeds
the cap, the whole personal layer is scaled back down.

## 4. Training

**Data.** About 232M characters: dialogue (about 65%: Topical-Chat, OASST2, SODA, Synthetic-Persona-Chat), simple
text (about 30%: Simple English Wikipedia, TinyStories) and lessons written for Carbon 0 (about 5%). All sources
allow commercial use. 1% of each source is held out.

**Life stages.** Childhood: next-symbol prediction on the corpus with local rules. School: lessons on facts, names,
questions and saying "I don't know". Practice: reward learning in conversation (it did not measurably help, see
Section 7). The result is frozen as the base. The three stages took about 6.2 hours on one Kaggle GPU; the whole run,
including its tests, took about 7.5 hours.

## 5. Evaluation

All facts use made-up words (for example "a thwespo is green"), so the model cannot know them in advance. There are four
kinds: colours of made-up things, names, likes and events. In the single-night tests they are taught in pairs of one kind.

- **Multiple choice.** The correct value is scored against 10 alternatives by the forecast alone (the model's own
  next-symbol probabilities, no memory voice); chance is about 9%.
- **Own words.** The model answers freely; a reply counts if it contains the correct value and not the other value
  told that day.
- **Damage.** Change in bits per character on held-out SODA dialogue, with the user's personal layer in place.
- **Memory rules off.** The shipped chat contains hand-written rules (Section 6.4). For all own-words results we
  report for Carbon 0 they are disabled: no sentence lookup in the saved chat, no letter copying, no forced "I don't know".
  The comparison in Section 6.2 was run with the rules on; its scores come from the forecast alone, which the rules do not
  enter, although they could shape Carbon's replies while facts were being told.
- **Comparison.** A character-level GPT-style Transformer (d=576, 6 layers, 8 heads, context 256, 24.14M parameters,
  AdamW) trained on the same data. Its "night" is 40 fine-tuning steps on the user's text with 50% general replay.
- **Tuning.** Carbon's sleep setting was chosen from 4 options on colour facts over 5 days (55-59%, within each other's
  error ranges), and each Transformer variant's learning rate from 5 values on a colour test. The tuning runs used the same
  seeds as the final tests, so some colour facts in Section 6.2 were also seen in tuning, for both models.

## 6. Results

### 6.1 New facts learned in sleep, recalled in its own words

There were 48 facts, 12 of each kind. Each was told 3 times, followed by 4 lines of other conversation; then one night's sleep (160 dreams); then
questions in a new conversation, memory rules off. The score for each kind of fact was not logged.

| condition | own words | multiple choice | damage |
|---|---|---|---|
| no learning (control) | 4% | 8% | +0.000 |
| one night's sleep | **69%** | **92%** | +0.051 |

**Source check** (12 of the colour questions). After sleep we asked each question three ways: as is (8/12 right); with stored
moments switched off, so only weights remain (7/12); and with the personal layer reset, so only stored moments
remain (1/12). The test is small, but it points to what sleep wrote into the weights.

The run logged its first eight replies, all about colours. Five were right, and all three misses gave the other fact told
alongside ("what colour is a thwilbo?" -> "a xlundo is white."), a binding error.

**The Transformer in its own words.** It has not been run on this told-3-times test. In an earlier test with each fact told
once (48 questions), it answered 4% later in the same chat, 2% in a new chat and 6% after a night of fine-tuning; with a
simple lookup over its saved notes, 23%, 21% and 27%. Carbon 0, also told once with memory rules off, answered 4% after
sleep (24 questions). Told once, neither model reliably states new facts from its weights, and the 69% should not be read
as an advantage over the Transformer.

### 6.2 Retention and comparison

Chat and saved text wiped before asking; multiple choice.

| test | Carbon 0 | Transformer |
|---|---|---|
| colour, right / swapped | 98 / 2% | 95 / 5% |
| name | 83% | 100% |
| likes | 97% | 100% |
| event | 67% | 100% |
| facts over 5 days | 75% | 96% |
| facts over 15 days (60 questions) | 42% | not measured |
| 40 days, kept by age 0-9 / 10-19 / 20-29 / 30-39 days | 17.5 / 15 / 32.5 / 25% | 60 / 70 / 72.5 / 70% |
| damage, 5 / 40 days | +0.024 / +0.030 | +0.044 / +0.052 |
| one night, 4 cloud CPU threads | 37.5 s | 128.3 s |
| extra memory for one night (retest) | 201 MB | 1,609 MB |

A Transformer fine-tuning only its top two layers damaged general dialogue about as little as Carbon 0 (+0.022);
without replay it damaged more (+0.083) and kept less (84% over 5 days).

**What a night costs.** We measured memory again with each model alone in its own process, on 4 threads of a laptop CPU, one
night each (`src/night_cost.py`):

| one night | extra memory | time |
|---|---|---|
| Carbon 0 | 201 MB | 77 s |
| Transformer, top two layers | 642 MB | 171 s |
| Transformer, all layers | 1,609 MB | 316 s |
| Transformer, top two layers, one window at a time | 171 MB | 189 s |

Carbon 0 needs about 8 times less extra memory than all-layer fine-tuning and about 3 times less than fine-tuning the top two
layers with the same batches. Adding up the gradients one window at a time gives the same updates in slightly less memory
than Carbon 0, so low memory is not an advantage over every form of fine-tuning.

*Correction, 23 December 2026.* Earlier versions of this paper reported 2.8 MB for Carbon 0 and a 550-fold difference. That
test ran every model in one process and counted only the growth of that process, which missed most of the memory Carbon 0
used. The times and recall results are not affected.

The memory figures are extra memory used during the night. They leave out Carbon's personal layer, which is allocated when a
user is created (about 186 MB in the released code, which reserves space for every layer), and the Transformer's own weights
(about 97 MB), which fine-tuning edits in place.

**Why Carbon 0 probably fades.** In an informal local check, whose log we did not keep, the personal layer reached its cap
within about five days. From then on every night's update scales down the whole layer, which weakens all stored facts
together. If so, old and new facts should fade alike, and they do: in the 15-day run it kept 42.5% of facts from the last
ten days and 40% of older ones. This is consistent with the cap being the cause but does not prove it. A different cap, for
example per neuron, is the direct test, and we have not completed it.

### 6.3 Learning during conversation, without sleep

With memory rules off, we let the personal layer learn from each heard symbol during the conversation.

| learning rate | own words | multiple choice | damage |
|---|---|---|---|
| 0 (control) | 4% | 8% | +0.000 |
| 1e-5 | 6% | 46% | +0.087 |
| 3e-5 | 4% | 54% | +0.172 |
| 1e-4 | 4% | 54% | +0.465 |
| 3e-4 | 2% | 35% | +1.315 |
| 1e-3 | 0% | 25% | +6.962 |

The weights do change (multiple choice well above chance), but own-words recall stays at control level and every
rate damages general dialogue beyond our +0.05-bit limit. In the form we tested, learning awake
does not give usable recall and sleep does. The awake updates had no replay of general conversation, so this does not
separate the effect of sleep from the effect of replay.

### 6.4 Hand-written rules, and a correction

The shipped chat program contains rules that are not learning: a recall rule that finds the user's words in the
saved chat and repeats the sentence with pronouns flipped; letter-by-letter copying of new words; fixed answers
about identity; and "I don't know yet" for unmatched personal questions. In our own earlier evaluation, an
in-conversation recall score of 100% came from the recall rule, and we initially read it as learning. With the
rules off, recall on the same kind of test was 4%. We report this because the rules are useful in a product and
misleading in a measurement. Every own-words result we claim for Carbon 0 is measured with them off, and the released
program has a `--pure` switch that disables them.

### 6.5 Language

On held-out SODA dialogue, Carbon 0 reaches 1.118 bits per character and the Transformer 0.808. Carbon 0's replies
are short and often wander, especially immediately after being told a fact.

## 7. Limitations

- **Repetition.** Facts were told 3 times. In an earlier test with facts told once (several kinds of fact, 24
  questions), own-words recall after sleep was 4%. How recall grows with repetition is not yet measured.
- **Small tests.** The own-words test has 48 questions, 12 for each of four kinds of fact, without a logged score per kind.
  The source check has 12, all about colours.
- **Damage** in the own-words test was just over our 0.05 limit (+0.051 bits per night).
- **Retention** over weeks is well below the Transformer's.
- **Evidence.** One training seed; the comparison is a Transformer rather than Carbon's own network trained with
  backprop; the Transformer's own-words test used facts told once, not 3 times; costs were measured on a cloud CPU and a laptop, not a phone.
- **Practice** (reward learning) did not measurably help in this version.

## 8. Conclusion

Carbon 0 shows that a language model trained without backpropagation can, after pretraining, learn new facts into
its weights during sleep and state them in its own words in a later conversation, in less time and
memory than fine-tuning every layer of a same-size Transformer. It also shows where this approach currently stops: it needs repetition, binds facts
told together imperfectly, fades over weeks, and did not gain usable recall from learning without sleep. Our
next model targets single-exposure learning and retention.

## Reproducibility

Model weights, chat program, Kaggle notebooks for data, training and evaluation, and the logs of the reported tests
are released at https://github.com/tgakathunderr/Carbon-0. Evaluation seeds are fixed in the notebooks.

## References

- Atmuri, Bhogarajula 2026. The Art of Not Forgetting: A Local Learning Architecture for Continual Learning. https://doi.org/10.48550/arXiv.2607.26523
- Behrouz, Hashemi, Javanmard, Mirrokni 2026. Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories. https://doi.org/10.48550/arXiv.2606.03979
- Gordon, Rawlinson, Ahmad 2019. Long Distance Relationships without Time Travel: Boosting the Performance of a Sparse Predictive Autoencoder in Sequence Modeling. https://doi.org/10.48550/arXiv.1912.01116
- Kosowski, Uznański, Chorowski, Stamirowska, Bartoszkiewicz 2025. The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain. https://doi.org/10.48550/arXiv.2509.26507
- Kumaran, Hassabis, McClelland 2016. What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated. Trends in Cognitive Sciences. https://doi.org/10.1016/j.tics.2016.05.004
- Launay, Poli, Boniface, Krzakala 2020. Direct Feedback Alignment Scales to Modern Deep Learning Tasks and Architectures. https://doi.org/10.48550/arXiv.2006.12878
- Lee, McLeish, Goldstein, Fanti 2026. Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference. https://doi.org/10.48550/arXiv.2605.26099
- Tadros, Krishnan, Ramyaa, Bazhenov 2022. Sleep-like Unsupervised Replay Reduces Catastrophic Forgetting in Artificial Neural Networks. Nature Communications. https://doi.org/10.1038/s41467-022-34938-7
- Valencia Niño 2026. Backpropagation-Free Continual Learning: A Unified Energy-Based Framework, Reproducible Benchmark, and Open Challenges. Analytics. https://doi.org/10.3390/analytics5040053
- BIB-3 brain architecture. https://github.com/tgakathunderr/BIB-3
