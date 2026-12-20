"""Write one section of a finished song again with ACE-Step 1.5, keeping the rest of the recording.

Usage: python -m acemusic.repaint REQUEST.json. The engine lends the device to this process and
reloads its resident models afterwards. REQUEST holds models, source and out (.npy, 48 kHz stereo),
start and end in seconds, caption, lyrics, language, bpm, keyscale, timesignature and seed.
"""

import json
from pathlib import Path
import sys

import numpy as np

RATE = 48000
FADE = RATE // 20  # 50 ms crossfades at both seams
LONGEST = 600  # seconds, as for a new song
CONTEXT = 30  # seconds of the song either side that the model hears; the rest is untouched


def section(request, seconds):
    """Start–End inside the song, or past its end to extend it (up to LONGEST seconds in all)."""
    start, end = float(request["start"]), float(request["end"])
    if not 0 <= start < end <= max(seconds, LONGEST) or start > seconds:
        raise ValueError(f"Start must lie inside the song (0 to {seconds:.1f} s) and End at most {LONGEST} s")
    if end - start < 1:
        raise ValueError("The section must be at least 1 second long")
    return start, end


def splice(original, new, start, end):
    """The new take inside the section, the untouched recording outside, crossfaded at the seams."""
    first, last = round(start * RATE), round(end * RATE)
    weight = np.zeros(len(original), dtype=np.float32)
    weight[first:last] = 1
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)
    if first:
        left = max(0, first - FADE // 2)
        weight[left : left + FADE] = ramp[: len(weight[left : left + FADE])]
    if last < len(original):
        right = max(0, last - FADE // 2)
        weight[right : right + FADE] = ramp[::-1][: len(weight[right : right + FADE])]
    new = new[: len(original)]
    if len(new) < len(original):
        new = np.pad(new, ((0, len(original) - len(new)), (0, 0)))
    return (original * (1 - weight[:, None]) + new * weight[:, None]).astype(np.float32)


def window(seconds, start, end):
    """The stretch the model works on: the section and up to CONTEXT seconds either side.

    ACE-Step 1.5 holds the whole input on the GPU: a 5-minute song needed ~28 GB and spilled
    into shared memory on a 16 GB card (17 minutes for 15 seconds). A window keeps it small.
    """
    return max(0.0, start - CONTEXT), min(max(seconds, end), end + CONTEXT)


def level(original, new, start, end):
    """Gain that brings the model's take back to the original's level.

    The pipeline normalises its output, so the untouched context came back 1-3 dB quieter.
    Least squares over that context; 1 when there is less than a second of it.
    """
    length = min(len(original), len(new))
    keep = np.ones(length, dtype=bool)
    keep[round(start * RATE) : round(end * RATE)] = False
    if keep.sum() < RATE:
        return 1.0
    a, b = original[:length][keep], new[:length][keep]
    power = float(np.sum(b * b))
    return float(np.sum(a * b)) / power if power > 0 else 1.0


def main(path):
    request = json.loads(Path(path).read_text(encoding="utf-8"))
    original = np.load(request["source"])
    start, end = section(request, len(original) / RATE)
    # An End past the song extends it: the model continues from the music before Start.
    original = np.pad(original, ((0, max(0, round(end * RATE) - len(original))), (0, 0)))
    left, right = window(len(original) / RATE, start, end)
    offset = round(left * RATE)
    clip = original[offset : round(right * RATE)]

    import torch

    from .backend.step15.audio import load_audio, run_diffusion

    try:
        pipe, params = load_audio(Path(request["models"]), "turbo", None)
    except (FileNotFoundError, OSError) as error:
        raise RuntimeError(
            "ACE-Step 1.5 is not downloaded: run acemusic setup --model ace-step-1.5 --step-lm 0.6B --step-dit turbo"
        ) from error
    generator = torch.Generator(device="cpu").manual_seed(int(request.get("seed", 0)))
    source = torch.from_numpy(np.ascontiguousarray(clip.T))
    result = run_diffusion(
        pipe,
        params,
        None,
        task_type="repaint",
        src_audio=source,
        repainting_start=start - left,
        repainting_end=end - left,
        prompt=request.get("caption") or "",
        lyrics=request.get("lyrics") or "",
        vocal_language=request.get("language") or "unknown",
        bpm=request.get("bpm"),
        keyscale=request.get("keyscale"),
        timesignature=str(request["timesignature"]) if request.get("timesignature") else None,
        generator=generator,
        output_type="np",
    )
    new = result.audios[0].T.astype(np.float32)
    new *= level(clip, new, start - left, end - left)
    take = splice(clip, new, start - left, end - left)
    original[offset : offset + len(take)] = take
    np.save(request["out"], original)


if __name__ == "__main__":
    main(sys.argv[1])
