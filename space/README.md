---
title: Talk to Carbon 0
emoji: 🌙
colorFrom: purple
colorTo: gray
sdk: static
app_file: index.html
fullWidth: true
pinned: true
license: apache-2.0
short_description: Chat with a model that learns while it sleeps
models:
- UnikAILab/Carbon-0
---

# Talk to Carbon 0

Chat with [Carbon 0](https://huggingface.co/UnikAILab/Carbon-0), a small language model that keeps learning after it's
deployed: it sleeps, replays what you told it, and updates its own weights, with no backpropagation.

It runs in your browser on your own graphics chip (WebGPU). What you type is not sent anywhere. What it learns is kept in
your browser until you press "Start over".

- **Memory rules on:** Carbon may look up your sentences and copy your words, like the default chat program.
- **Memory rules off:** the model answers on its own.
- Each reply says whether the model wrote it, it was looked up, or it is a hand-written line.
- Without WebGPU it can still chat, slowly, but it cannot sleep.

## How this port relates to the original

`js/` is a JavaScript and WebGPU version of `carbon0_chat.py`. `weights/` holds the same 16-bit weights as
`carbon0_device.pt`, laid out for the browser (made by `tools/export_weights.py`, which is in the GitHub repo with the
tests). Two hand-written replies were changed to say Carbon learns when it sleeps, because the tests show it does not
learn during the chat.

[Paper](https://github.com/tgakathunderr/Carbon-0/blob/master/paper/carbon0_paper.pdf) ·
[Code](https://github.com/tgakathunderr/Carbon-0) · [UnikAI Lab](https://www.unikai.in)
