# ISSUES

Running log of stubborn / non-obvious errors in this repo. Add entries via the
project convention: Symptom / Context / Root cause / Resolution / Prevention.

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
