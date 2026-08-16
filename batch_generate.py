#!/usr/bin/env python
"""Batch-generate speech with Chatterbox TTS (voice cloning) from a text file.

Each line (or paragraph, with --split paragraph) of --text-file becomes one
output WAV in --outdir, named sequentially (001_first-words.wav, ...).
Long units are chunked on sentence boundaries and concatenated.

Unlike F5-TTS, Chatterbox does NOT need a transcript of the reference clip;
--ref-text is accepted for interface parity with f5-tts-lab but ignored.

Example:
    uv run python batch_generate.py \
        --ref voices/me.wav \
        --text-file script.txt \
        --outdir outputs/take1 \
        --exaggeration 0.6 --cfg-weight 0.4
"""

import argparse
import re
import sys
from pathlib import Path

from chunking import DEFAULT_MAX_CHARS, chunk_text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch voice-cloned TTS with Chatterbox.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ref", required=True,
                   help="Path to reference voice WAV (5-20s, clean, single speaker)")
    p.add_argument("--ref-text", default=None,
                   help="Ignored — Chatterbox needs no transcript (kept for parity with f5-tts-lab)")
    p.add_argument("--text-file", required=True,
                   help="Text script; each line (or paragraph) becomes one output WAV")
    p.add_argument("--outdir", default="outputs", help="Directory for generated WAVs")
    p.add_argument("--split", choices=["line", "paragraph"], default="line",
                   help="Treat each non-empty line, or each blank-line-separated paragraph, as one output")
    p.add_argument("--exaggeration", type=float, default=0.5,
                   help="Emotion intensity (0.25-2.0; 0.5 neutral)")
    p.add_argument("--cfg-weight", type=float, default=0.5,
                   help="Pace/adherence (0-1; lower = slower, more deliberate)")
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducible takes")
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                   help="Max characters per generated chunk within one output")
    return p.parse_args()


def read_units(path: Path, split: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if split == "paragraph":
        units = [" ".join(block.split()) for block in re.split(r"\n\s*\n", text)]
    else:
        units = [line.strip() for line in text.splitlines()]
    return [u for u in units if u]


def slug(text: str, max_len: int = 24) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "line"


def main() -> None:
    args = parse_args()

    ref = Path(args.ref)
    text_file = Path(args.text_file)
    if not ref.is_file():
        sys.exit(f"error: reference clip not found: {ref}")
    if not text_file.is_file():
        sys.exit(f"error: text file not found: {text_file}")
    if args.ref_text:
        print("note: --ref-text is ignored; Chatterbox clones from audio alone")

    units = read_units(text_file, args.split)
    if not units:
        sys.exit(f"error: no non-empty {args.split}s found in {text_file}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Heavy imports after arg validation so --help stays fast.
    import random

    import numpy as np
    import torch
    import torchaudio

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Remap CUDA-saved checkpoints onto MPS/CPU (official Mac workaround).
    _torch_load = torch.load

    def _patched_torch_load(*a, **kw):
        kw.setdefault("map_location", torch.device(device))
        return _torch_load(*a, **kw)

    torch.load = _patched_torch_load

    from chatterbox.tts import ChatterboxTTS

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)

    print(f"Loading Chatterbox on {device} (first run downloads ~2 GB to ~/.cache/huggingface)")
    model = ChatterboxTTS.from_pretrained(device=device)
    gap = torch.zeros(1, int(0.15 * model.sr))

    print(f"Generating {len(units)} clip(s) -> {outdir}/")
    for i, unit in enumerate(units, start=1):
        out_path = outdir / f"{i:03d}_{slug(unit)}.wav"
        chunks = chunk_text(unit, args.max_chars)
        print(f"[{i}/{len(units)}] {unit[:60]}{'...' if len(unit) > 60 else ''}"
              f" ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})")
        pieces = []
        for j, chunk in enumerate(chunks, start=1):
            wav = model.generate(
                chunk,
                audio_prompt_path=str(ref),
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
            )
            pieces.append(wav.cpu())
            if j < len(chunks):
                pieces.append(gap)
        torchaudio.save(str(out_path), torch.cat(pieces, dim=-1), model.sr)
        print(f"    saved {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
