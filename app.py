#!/usr/bin/env python
"""Gradio demo for Chatterbox TTS, adapted for Apple Silicon (MPS).

The stock Resemble AI demo assumes CUDA; this app loads the model on "mps"
(falling back to CPU) and adds sentence-aware chunking so long scripts don't
degrade — Chatterbox is tuned for utterance-length inputs.
"""

import random
from pathlib import Path

import numpy as np
import torch

from chunking import DEFAULT_MAX_CHARS, chunk_text

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

VOICES_DIR = Path(__file__).parent / "voices"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
BUILTIN = "(built-in voice)"


def list_voices() -> list[str]:
    """Names of saved reference clips in voices/, plus the built-in default."""
    clips = sorted(p.name for p in VOICES_DIR.iterdir()
                   if p.suffix.lower() in AUDIO_EXTS) if VOICES_DIR.is_dir() else []
    return [BUILTIN] + clips

# Chatterbox's checkpoints were saved from CUDA tensors; on a Mac, torch.load
# must be forced to remap them onto MPS/CPU (official workaround from the
# Chatterbox README).
_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("map_location", torch.device(DEVICE))
    return _torch_load(*args, **kwargs)


torch.load = _patched_torch_load

MODEL = None  # loaded lazily so the UI comes up before the ~2 GB download


def get_model():
    global MODEL
    if MODEL is None:
        from chatterbox.tts import ChatterboxTTS

        print(f"Loading Chatterbox on {DEVICE} (first run downloads ~2 GB "
              "to ~/.cache/huggingface)...")
        MODEL = ChatterboxTTS.from_pretrained(device=DEVICE)
    return MODEL


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def generate(text, saved_voice, ref_audio, exaggeration, cfg_weight,
             temperature, seed, max_chars, progress=None):
    if not text or not text.strip():
        raise ValueError("Enter some text to synthesize.")
    # An uploaded/recorded clip wins; otherwise fall back to the saved voice
    # picked from voices/; otherwise the built-in default.
    if not ref_audio and saved_voice and saved_voice != BUILTIN:
        candidate = VOICES_DIR / saved_voice
        if not candidate.is_file():
            raise ValueError(
                f"Saved voice not found: {candidate}. Hit the refresh button "
                "next to the dropdown and pick again.")
        ref_audio = str(candidate)
    model = get_model()
    if seed:
        set_seed(int(seed))

    chunks = chunk_text(text, int(max_chars))
    pieces = []
    gap = torch.zeros(1, int(0.15 * model.sr))  # short pause between chunks
    for i, chunk in enumerate(chunks, 1):
        print(f"[{i}/{len(chunks)}] {chunk[:60]}...")
        wav = model.generate(
            chunk,
            audio_prompt_path=ref_audio or None,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
        pieces.append(wav.cpu())
        if i < len(chunks):
            pieces.append(gap)
    audio = torch.cat(pieces, dim=-1).squeeze(0).numpy()
    return model.sr, audio


def build_ui():
    import gradio as gr

    with gr.Blocks(title="Chatterbox TTS (MPS)") as demo:
        gr.Markdown(
            "# Chatterbox TTS — Apple Silicon\n"
            f"Running on **{DEVICE}**. The model loads on the first Generate "
            "click (first ever run downloads ~2 GB). Put reference clips in "
            "`voices/` — 5–20 s, clean, single speaker, WAV preferred."
        )
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(
                    label="Text to synthesize",
                    value="Hello there! This is Chatterbox running locally "
                          "on Apple Silicon.",
                    lines=6,
                )
                with gr.Row():
                    saved_voice = gr.Dropdown(
                        choices=list_voices(),
                        value=BUILTIN,
                        label="Saved voice (drop clips into voices/ — they "
                              "survive page refreshes)",
                        scale=4,
                    )
                    refresh_btn = gr.Button("↻", scale=0, min_width=40)
                ref_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="One-off reference clip (optional — overrides the "
                          "saved voice above)",
                )
                exaggeration = gr.Slider(
                    0.25, 2.0, step=0.05, value=0.5,
                    label="Exaggeration (emotion intensity; 0.5 neutral, "
                          "higher = more dramatic)",
                )
                cfg_weight = gr.Slider(
                    0.0, 1.0, step=0.05, value=0.5,
                    label="CFG weight / pace (lower = slower, more "
                          "deliberate delivery)",
                )
                with gr.Accordion("Advanced", open=False):
                    temperature = gr.Slider(0.05, 2.0, step=0.05, value=0.8,
                                            label="Temperature")
                    seed = gr.Number(value=0, precision=0,
                                     label="Seed (0 = random each take)")
                    max_chars = gr.Slider(
                        120, 400, step=20, value=DEFAULT_MAX_CHARS,
                        label="Max characters per chunk (long text is split "
                              "on sentences)",
                    )
                btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                audio_out = gr.Audio(label="Output")
        refresh_btn.click(
            lambda cur: gr.update(choices=list_voices(),
                                  value=cur if cur in list_voices() else BUILTIN),
            inputs=saved_voice,
            outputs=saved_voice,
        )
        btn.click(
            generate,
            inputs=[text, saved_voice, ref_audio, exaggeration, cfg_weight,
                    temperature, seed, max_chars],
            outputs=audio_out,
        )
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(server_name="127.0.0.1", server_port=7861)
