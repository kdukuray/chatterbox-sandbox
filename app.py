#!/usr/bin/env python
"""Gradio app for Chatterbox TTS, adapted for Apple Silicon (MPS).

The stock Resemble AI demo assumes CUDA; this app loads the model on "mps"
(falling back to CPU) and adds sentence-aware chunking so long scripts don't
degrade — Chatterbox is tuned for utterance-length inputs.

UI niceties on top of the stock demo: a persistent saved-voice dropdown fed
from ./voices/, voice preview, one-click delivery presets, and every take
auto-saved to ./outputs/ui/ so nothing is lost on page refresh.
"""

import random
import re
from pathlib import Path

import numpy as np
import torch

from chunking import DEFAULT_MAX_CHARS, chunk_text

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

ROOT = Path(__file__).parent
VOICES_DIR = ROOT / "voices"
TAKES_DIR = ROOT / "outputs" / "ui"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
BUILTIN = "(built-in voice)"

# preset name -> (exaggeration, cfg_weight)
PRESETS = {
    "Neutral": (0.5, 0.5),
    "Expressive": (0.7, 0.35),
    "Dramatic": (0.95, 0.3),
    "Calm & slow": (0.4, 0.6),
}


def list_voices() -> list[str]:
    """Names of saved reference clips in voices/, plus the built-in default."""
    clips = sorted(p.name for p in VOICES_DIR.iterdir()
                   if p.suffix.lower() in AUDIO_EXTS) if VOICES_DIR.is_dir() else []
    return [BUILTIN] + clips


def next_take_path(text: str) -> Path:
    TAKES_DIR.mkdir(parents=True, exist_ok=True)
    n = len(list(TAKES_DIR.glob("take_*.wav"))) + 1
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:24].rstrip("-")
    return TAKES_DIR / f"take_{n:03d}_{words or 'clip'}.wav"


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
             temperature, seed, max_chars):
    if not text or not text.strip():
        raise ValueError("Enter some text to synthesize (step 2).")
    # An uploaded/recorded clip wins; otherwise fall back to the saved voice
    # picked from voices/; otherwise the built-in default.
    voice_label = BUILTIN
    if ref_audio:
        voice_label = "one-off upload"
    elif saved_voice and saved_voice != BUILTIN:
        candidate = VOICES_DIR / saved_voice
        if not candidate.is_file():
            raise ValueError(
                f"Saved voice not found: {candidate}. Hit ↻ and pick again.")
        ref_audio = str(candidate)
        voice_label = saved_voice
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
    audio = torch.cat(pieces, dim=-1)

    import torchaudio
    take = next_take_path(text)
    torchaudio.save(str(take), audio, model.sr)
    secs = audio.shape[-1] / model.sr
    status = (f"✅ **{take.name}** · {secs:.1f}s · voice: {voice_label} · "
              f"emotion {exaggeration:.2f} / pace {cfg_weight:.2f} — saved to "
              f"`outputs/ui/` (kept across refreshes)")
    return (model.sr, audio.squeeze(0).numpy()), status


def build_ui():
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="violet",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(
        button_large_text_size="1.05rem",
    )
    css = """
    .gradio-container {max-width: 1080px !important; margin: 0 auto !important;}
    #header h1 {margin-bottom: 0.1em;}
    #header p {color: var(--body-text-color-subdued); margin-top: 0;}
    .step-label {font-weight: 600; font-size: 0.95rem;
                 color: var(--body-text-color-subdued);
                 letter-spacing: 0.04em; text-transform: uppercase;
                 margin: 0.4em 0 0.2em;}
    #generate-btn {height: 3.1em;}
    #status-line {min-height: 1.5em;}
    """

    def on_voice_change(name):
        """Show a preview player when a saved voice is selected."""
        if name and name != BUILTIN and (VOICES_DIR / name).is_file():
            return gr.update(value=str(VOICES_DIR / name), visible=True)
        return gr.update(value=None, visible=False)

    def on_refresh(cur):
        choices = list_voices()
        value = cur if cur in choices else BUILTIN
        return gr.update(choices=choices, value=value), on_voice_change(value)

    def on_preset(name):
        exg, cfg = PRESETS[name]
        return gr.update(value=exg), gr.update(value=cfg)

    with gr.Blocks(title="Chatterbox Voice Lab", theme=theme, css=css) as demo:
        with gr.Column(elem_id="header"):
            gr.Markdown(
                "# 🎙️ Chatterbox Voice Lab\n"
                f"Local voice cloning on **{DEVICE.upper()}** · model loads on "
                "your first Generate (first ever run downloads ~2 GB) · every "
                "take is auto-saved to `outputs/ui/`"
            )

        with gr.Row(equal_height=False):
            # ---------- left: the 3-step workflow ----------
            with gr.Column(scale=5):
                gr.Markdown("1 · Pick a voice", elem_classes="step-label")
                with gr.Group():
                    with gr.Row():
                        saved_voice = gr.Dropdown(
                            choices=list_voices(), value=BUILTIN,
                            label="Saved voice",
                            info="Files in voices/ — survives refreshes. "
                                 "Drop a new clip in, then hit ↻",
                            scale=5,
                        )
                        refresh_btn = gr.Button("↻", scale=0, min_width=44)
                    voice_preview = gr.Audio(
                        label="Voice preview", visible=False, interactive=False)
                    with gr.Accordion("…or use a one-off clip (overrides the "
                                      "dropdown)", open=False):
                        ref_audio = gr.Audio(
                            sources=["upload", "microphone"], type="filepath",
                            label="Upload or record 5–20 s, clean, one speaker")

                gr.Markdown("2 · Write the script", elem_classes="step-label")
                text = gr.Textbox(
                    show_label=False, container=False, lines=5,
                    placeholder="Type what the voice should say. Long text is "
                                "split on sentences automatically.",
                    value="Hello there! This is Chatterbox running locally on "
                          "Apple Silicon.",
                )

                gr.Markdown("3 · Shape the delivery", elem_classes="step-label")
                with gr.Group():
                    preset = gr.Radio(
                        list(PRESETS), value="Neutral", label="Preset",
                        info="A starting point — fine-tune with the sliders")
                    exaggeration = gr.Slider(
                        0.25, 2.0, step=0.05, value=0.5,
                        label="Emotion intensity",
                        info="0.5 = neutral · 0.7+ = dramatic · extremes can "
                             "get unstable")
                    cfg_weight = gr.Slider(
                        0.0, 1.0, step=0.05, value=0.5,
                        label="Pace",
                        info="Lower = slower, more deliberate. Drop it when "
                             "you raise emotion.")
                with gr.Accordion("Advanced", open=False):
                    temperature = gr.Slider(
                        0.05, 2.0, step=0.05, value=0.8, label="Temperature",
                        info="Sampling randomness between takes")
                    seed = gr.Number(
                        value=0, precision=0, label="Seed",
                        info="0 = every take is different; set a number to "
                             "reproduce a take")
                    max_chars = gr.Slider(
                        120, 400, step=20, value=DEFAULT_MAX_CHARS,
                        label="Max characters per chunk",
                        info="Long scripts are split on sentence boundaries")

            # ---------- right: results ----------
            with gr.Column(scale=4):
                gr.Markdown("Result", elem_classes="step-label")
                btn = gr.Button("🎧 Generate take", variant="primary",
                                elem_id="generate-btn")
                audio_out = gr.Audio(label="Latest take")
                status = gr.Markdown("", elem_id="status-line")
                gr.Markdown(
                    "💡 **Tips**\n"
                    "- Takes vary — generate 2–3 and keep the best "
                    "(all land in `outputs/ui/`).\n"
                    "- Rushed or garbled? Lower *Emotion intensity* toward "
                    "0.5 and raise *Pace* toward 0.5.\n"
                    "- The voice sounds off? Use a cleaner, shorter "
                    "reference clip — noise in, noise out.\n"
                    "- Only clone voices you have permission to use."
                )

        saved_voice.change(on_voice_change, saved_voice, voice_preview)
        refresh_btn.click(on_refresh, saved_voice, [saved_voice, voice_preview])
        preset.change(on_preset, preset, [exaggeration, cfg_weight])
        btn.click(
            generate,
            inputs=[text, saved_voice, ref_audio, exaggeration, cfg_weight,
                    temperature, seed, max_chars],
            outputs=[audio_out, status],
        )
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(server_name="127.0.0.1", server_port=7861)
