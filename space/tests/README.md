# Checking the browser version against the Python original

First make the weight files: `python tools/export_weights.py carbon0_device.pt weights`

- `node tests/node_parity.mjs rules`, `codes`, `chat`: the hand-written rules, the seeded random codes, and chat without WebGPU.
- `tests/parity.html`: chat and sleep on the graphics chip, compared with numbers from Python.
- `tests/recall.html`: the paper's told-three-times test, with the same made-up facts and the memory rules off.

For the two pages, run `python -m http.server` in this folder's parent and open them in a browser with WebGPU.
`tests/make_reference.py` makes the reference numbers again.
