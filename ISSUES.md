# ISSUES

Running log of stubborn / non-obvious errors in this repo. Add entries via the
project convention: Symptom / Context / Root cause / Resolution / Prevention.

## Model load crashes: `TypeError: 'NoneType' object is not callable` (perth watermarker) — 2026-08-16

**Symptom:** `ChatterboxTTS.from_pretrained(...)` crashes at the very end of
loading with `self.watermarker = perth.PerthImplicitWatermarker()` →
`TypeError: 'NoneType' object is not callable`.
**Context:** First model load in this repo's uv-managed venv (Python 3.11,
chatterbox-tts 0.1.7, resemble-perth 1.0.1).
**Root cause:** Two layers deep. (1) `resemble-perth` imports the long-
deprecated `pkg_resources` module (`from pkg_resources import
resource_filename`) to locate its bundled watermark-model files.
`pkg_resources` ships with setuptools — but uv-created virtualenvs
intentionally do NOT install setuptools, so the import fails. (2) perth's
`__init__.py` swallows that ImportError and sets `PerthImplicitWatermarker =
None` as a fallback, so nothing breaks until Chatterbox tries to *call* it —
producing an unrelated-looking `NoneType` error far from the real cause.
Adding plain `setuptools` is not enough either: setuptools ≥ 81 (current is
84) **removed** `pkg_resources` entirely.
**Resolution:** `uv add "setuptools<81"` (pins 80.x, the last line that still
bundles `pkg_resources`). The pin is committed in `pyproject.toml`/`uv.lock`.
**Prevention:** If a library "mysteriously" has a `None` attribute, check for
a swallowed ImportError in its `__init__.py`. Keep the `setuptools<81` pin
until resemble-perth replaces `pkg_resources` with `importlib.resources`.

## Chatterbox checkpoints fail to load on Apple Silicon — 2026-08-16

**Symptom:** Loading the model on a Mac with the stock demo raises
`RuntimeError: Attempting to deserialize object on a CUDA device but
torch.cuda.is_available() is False`.
**Context:** `ChatterboxTTS.from_pretrained(...)` on macOS (M1 Pro), no CUDA.
**Root cause:** Resemble saved the pretrained checkpoints from CUDA tensors.
`torch.load` restores tensors to the device recorded in the checkpoint by
default, so on a machine without CUDA the deserialization itself fails before
the model ever reaches MPS.
**Resolution:** Patch `torch.load` to inject `map_location=torch.device("mps")`
(or `"cpu"`) before importing/loading the model, then call
`ChatterboxTTS.from_pretrained(device="mps")`. Implemented in `app.py` and
`batch_generate.py`; this is the official workaround from the Chatterbox README.
**Prevention:** Always load the model through this repo's scripts rather than
copy-pasting CUDA-oriented examples.
