# chatterbox-lab

A local voice-cloning TTS lab for **Chatterbox** (Resemble AI) on Apple Silicon (tested on M1 Pro, 16 GB, macOS). Everything runs on your machine — no cloud, no API keys.

> ⚠️ **Run only ONE TTS model at a time on this machine.** Chatterbox and F5-TTS (in `../f5-tts-lab`) each want several GB of RAM. On a 16 GB Mac, running both at once will swap or crash. Quit one UI (`Ctrl+C` in its terminal) before starting the other.

## What is Chatterbox?

[Chatterbox](https://github.com/resemble-ai/chatterbox) is Resemble AI's open-source zero-shot TTS model (0.5B, Llama-based). You give it a short **reference clip** — no transcript needed — and it speaks new text in that voice. It also embeds an inaudible [Perth watermark](https://github.com/resemble-ai/perth) in every generation.

**License:** **MIT** — code *and* weights. Free for commercial use.

**Good at:** expressiveness — it's the model with knobs. The **exaggeration** slider scales emotion intensity and **cfg_weight** controls pacing/delivery, so you can push a voice from flat narration to dramatic without changing the reference clip. Cloning needs only audio (no transcript).

**Weak at:** long-form stability — it was tuned for utterance-length text, so long paragraphs must be chunked (this repo does that automatically); occasional pacing runaway at high exaggeration; clone fidelity is generally a notch below F5-TTS for tricky voices.

## Setup (from a fresh clone)

Prereqs: [uv](https://docs.astral.sh/uv/) (`brew install uv`) and ~6 GB free disk (Python env + model weights).

```bash
cd chatterbox-lab
uv sync          # creates .venv with Python 3.11 and installs everything from uv.lock
```

`uv sync` installs PyTorch 2.6 with MPS (Apple GPU) support — the standard macOS arm64 wheels are MPS-enabled, no CUDA anywhere. (Chatterbox pins `torch==2.6.0`; that's expected, don't upgrade it.) The same command works on Linux too — see [Running on Linux](#running-on-linux-cpu-only).

**Why `setuptools<81` is a dependency:** Chatterbox's watermarker (`resemble-perth`) still imports the legacy `pkg_resources` module. uv-managed virtualenvs don't ship setuptools at all, and setuptools ≥ 81 removed `pkg_resources` — either way the model silently loses its watermarker class and crashes at load with `TypeError: 'NoneType' object is not callable`. Pinning `setuptools<81` restores `pkg_resources`. Don't remove or upgrade this pin until `resemble-perth` drops the `pkg_resources` import (details in `ISSUES.md`).

Verify the GPU is visible:

```bash
uv run python -c "import torch; print(torch.backends.mps.is_available())"
# must print: True
```

**Model weights** (~2 GB) download automatically on the first generation to `~/.cache/huggingface/` — they are *not* stored in this repo.

### Note: the MPS adaptation (why this repo has its own `app.py`)

The stock Resemble demo assumes CUDA, and Chatterbox's checkpoints were saved from CUDA tensors — loading them on a Mac fails with `RuntimeError: ... torch.cuda.is_available() is False`. This repo's `app.py` and `batch_generate.py` apply the official Mac workaround from the Chatterbox README: patch `torch.load` to force `map_location` onto `mps` (or CPU), then load with `ChatterboxTTS.from_pretrained(device="mps")`. `app.py` also adds sentence-aware chunking (`chunking.py`) so long scripts don't degrade. Nothing else is modified.

## Launch the web UI

```bash
./run.sh
```

Then open http://127.0.0.1:7861 in your browser (port 7861 so it never collides with F5's 7860). `Ctrl+C` stops it. The UI appears immediately; the **model loads on your first Generate click** (slow the first time — that's the ~2 GB download).

### The UI: three steps, then Generate

The app is organized as a left-to-right workflow — **1 · Pick a voice → 2 · Write the script → 3 · Shape the delivery → 🎧 Generate take**:

1. **Pick a voice.** The **Saved voice** dropdown lists every audio file in `./voices/` — drop a clip in, hit ↻, pick it, and a preview player appears so you can hear what you selected. This survives refreshes and restarts. `(built-in voice)` is Chatterbox's default speaker. The collapsed "one-off clip" section lets you upload/record without saving; it overrides the dropdown but is browser session state (a refresh clears it — save keepers into `voices/`).
2. **Write the script.** Long text is split on sentence boundaries into ≤280-char chunks (adjustable under Advanced) and joined with short pauses.
3. **Shape the delivery.** Pick a **preset** (Neutral / Expressive / Dramatic / Calm & slow) as a starting point — it positions the two sliders, which you can then fine-tune:
   - **Emotion intensity** (exaggeration, 0.25–2.0): 0.5 neutral, 0.7+ dramatic, extremes can destabilize pacing.
   - **Pace** (cfg_weight, 0–1): lower = slower and more deliberate. Drop it when you raise emotion — higher intensity naturally speeds speech up.
   - **Advanced:** Temperature (randomness between takes), Seed (0 = random; set a number to reproduce a take), Max characters per chunk.

**Every take is auto-saved** to `outputs/ui/` with a numbered filename (`take_001_hello-there.wav` …), so nothing is lost when you refresh the page — the status line under the player shows exactly where each take went and with what settings.

## How voice cloning works here

Chatterbox clones from **audio alone** — no transcript:

1. Put reference clips in `./voices/` (kept out of git). Ideal clip: **5–20 seconds, one speaker, no music/noise/reverb, WAV preferred.**
2. In the UI, upload the clip, then shape the delivery with the **exaggeration** and **cfg_weight** sliders — that's the workflow: clip picks the voice, sliders pick the performance.
3. Generate multiple takes (leave Seed at 0) and keep the best.

## Getting more voices

Chatterbox ships exactly **one** built-in speaker — there is no official voice pack. But a "voice" here is nothing more than a 5–20 s clean audio clip, so any decent speech recording becomes a new voice the moment you drop it into `voices/`:

- **[LibriVox](https://librivox.org/)** — thousands of public-domain audiobook narrators. Download a chapter, trim 10–15 clean seconds (QuickTime or `ffmpeg -i in.mp3 -ss 30 -t 12 out.wav`), done.
- **[VCTK corpus](https://datashare.ed.ac.uk/handle/10283/3443)** — 110 English speakers with varied accents, CC BY 4.0, already in short clean studio clips (ideal format for this).
- **Mozilla [Common Voice](https://commonvoice.mozilla.org/)** — huge CC0 crowd-sourced set, quality varies, lots of accents.
- **Your own recordings** — Voice Memos of yourself, or friends/family who've said yes.

One rule: **only clone voices you have the right to use** — your own, public-domain/CC-licensed recordings, or people who gave you permission. Don't clone celebrities or anyone who hasn't consented, even for experiments.

## Batch generation (CLI)

`batch_generate.py` turns a text file into one WAV per line (or per paragraph with `--split paragraph`), named `001_first-words.wav`, `002_...`:

```bash
uv run python batch_generate.py \
  --ref voices/me.wav \
  --text-file script.txt \
  --outdir outputs/take1 \
  --exaggeration 0.6 --cfg-weight 0.4
```

`--ref-text` is accepted (so commands copy-paste between this repo and f5-tts-lab) but ignored — Chatterbox doesn't need it. Other flags: `--split {line,paragraph}`, `--temperature`, `--seed`, `--max-chars`. Run `uv run python batch_generate.py --help` for everything.

## Running on Linux (CPU-only)

This repo is **not** macOS-specific — the same clone runs on Linux with zero code changes. `app.py` and `batch_generate.py` pick the device with `"mps" if available else "cpu"`, so on a Linux box without a GPU they run on CPU, and the `torch.load` `map_location` patch (see the MPS adaptation note above) maps the CUDA-saved checkpoints onto CPU there — it's needed on any machine without an NVIDIA GPU, not just Macs. Setup is identical: `uv sync`, then `./run.sh` or the batch script.

Two things to know:

- **CPU-only PyTorch wheels.** `pyproject.toml` routes `torch`/`torchaudio` to PyTorch's CPU-only index (`download.pytorch.org/whl/cpu`) on Linux. Without this, PyPI's default Linux wheels pull in ~3–5 GB of `nvidia-*-cu12` CUDA libraries that a GPU-less machine never uses. macOS resolution is unaffected. If you ever put this on a Linux box **with** an NVIDIA GPU, remove the `[tool.uv.sources]`/`[[tool.uv.index]]` blocks and re-run `uv lock`.
- **Speed and memory expectations.** On a laptop-class CPU (e.g. a ThinkPad T480), generation is very slow — expect tens of times slower than real time, i.e. minutes per sentence for this 0.5B autoregressive model. Fine for verifying the pipeline; do serious listening tests on faster hardware. The model wants ~3–4 GB of RAM, so on an 8 GB machine close everything else first.

## Troubleshooting

- **`torch.backends.mps.is_available()` is False** — on Linux this is *expected*; everything runs on CPU. On a Mac it means you're on an Intel Mac, an old macOS, or an x86 Python. Check `uv run python -c "import platform; print(platform.machine())"` prints `arm64`; if not, delete `.venv` and re-run `uv sync`. CPU still works, just much slower.
- **CUDA errors on load** (`torch.cuda.is_available() is False`) — you're running Chatterbox outside this repo's scripts. Use `app.py` / `batch_generate.py`, which patch `torch.load` for MPS (see the MPS adaptation note above).
- **Out of memory / Mac grinds to a halt (16 GB)** — close Chrome tabs, Docker, and anything heavy; **never run Chatterbox and F5-TTS at the same time**; generate shorter lines; lower the chunk size.
- **First generation hangs for minutes** — it's downloading ~2 GB of weights to `~/.cache/huggingface/`. Watch the terminal for progress. Later runs load from cache in seconds.
- **Audio artifacts (garbled words, racing/rushed speech, weird noises)** — regenerate the take (Seed 0 gives a fresh sample each time); pull exaggeration back toward 0.5 and cfg_weight toward 0.5; use a cleaner/shorter reference clip — noise and reverb in the reference are the #1 cause.

## Bake-off checklist (Chatterbox vs F5-TTS)

Use the **same inputs in both repos** so the comparison is fair:

1. Pick ONE reference clip (5–20 s, clean) and copy it into `voices/` of both repos.
2. Pick ONE test paragraph (~4–6 sentences; include a proper noun, a question, and an exclamation).
3. In each repo, generate **3 takes** of the same paragraph (UI or batch script with different seeds).
4. Judge the *typical* take, not the best one, on: voice similarity, naturalness/prosody, pronunciation of the proper noun, artifacts per take, and generation speed.
5. Remember: only one model running at a time — finish all Chatterbox takes, quit the UI, then switch repos.

## Notes

- Model cache: `~/.cache/huggingface/` (safe to delete to reclaim space; re-downloads on next run).
- Dependency management is uv-only: `uv sync`, `uv add <pkg>`, `uv run <cmd>`. `uv.lock` is committed.
- All output audio carries Resemble's inaudible Perth watermark by design.
