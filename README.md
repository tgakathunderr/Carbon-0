# Carbon 0

**A backprop-free language model that learns new facts in sleep.**
UnikAI Lab. Built on the [BIB-3 brain architecture](https://github.com/tgakathunderr/BIB-3).

Carbon 0 is trained with local learning rules only: no backpropagation at any stage. After pretraining its base is
frozen; each user gets a small personal layer that learns during sleep. With every hand-written memory rule
switched off, Carbon 0 is told a made-up fact three times, sleeps once, and in a new chat says it back in its own
words 69% of the time, from its weights.

```
you: a thwespo is green.        (x3)
/sleep
/new
you: what colour is a thwespo?
carbon: a thwespo is green.     (pure mode: memory rules off)
```

## Quick start

```bash
pip install torch numpy
python carbon0_chat.py carbon0_v10_device.pt yourname --pure
```
Weights: `carbon0_v10_device.pt` (170 MB) on [Hugging Face](https://huggingface.co/UnikAILab/Carbon-0). Drop `--pure` for the product chat, which adds
hand-written memory rules (see the model card).

## Key results

| | Carbon 0 | Same-size Transformer |
|---|---|---|
| Told 3x, after one sleep, says the fact in its own words (rules off) | 69% (control 4%) | not tested |
| Same, picks it among 11 options | 92% (control 8%) | not tested |
| Facts kept over 5 days (multiple choice) | 75% | 96% |
| Facts kept over 40 days | about 22% | about 70% |
| Damage to general chat after learning | +0.024 bits | +0.044 bits |
| One night of learning, 4 CPU threads | 37.5 s, 2.8 MB | 128.3 s, 1550.8 MB |
| Bits per character, held-out dialogue | 1.118 | 0.808 |

Full tables, method and limits: `MODEL_CARD.md` and `paper/carbon0_paper.md`.

## Repository

| Path | What |
|---|---|
| `carbon0_chat.py` | Run Carbon 0 (CPU). `--pure` switches the memory rules off |
| `notebooks/` | Kaggle notebooks: dataset, training, evaluation, sleep and in-chat learning tests |
| `src/` | Source of the training and evaluation notebooks |
| `results/` | Logs of every run reported |
| `paper/` | Paper draft |

## Reproduce

1. Run `notebooks/1_build_dataset.ipynb` on Kaggle (CPU).
2. Run `notebooks/2_train_v10.ipynb` on a Kaggle GPU with the dataset attached (about 7.5 h).
3. Run `notebooks/3_evaluate_v10.ipynb` (GPU) and `notebooks/6_learning_while_chatting` (CPU).

## Limitations

Needs repetition (told once: 4% recall after sleep); own-words recall tested on one kind of fact; mixes up facts
told together; fades over weeks; rough language; one training seed; compared with a Transformer, not with the same
network trained by backprop. Details in the model card.

## Licence

Code and weights: Apache 2.0. Training data keeps its own licences (all allow commercial use; see the model card).

## Citation

See `CITATION.cff`.
