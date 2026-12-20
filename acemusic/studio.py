"""Stems for the studio: separation in its own environment, and a ZIP that opens in a DAW."""

import json
from math import gcd
import os
from pathlib import Path
import site
import subprocess
import sys
import venv
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile

RATE = 48000
STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")
# The separator and its models are MIT (code, Demucs) or community weights; see ESTUDIO.md.
# audio-separator imports audioread without declaring it; librosa stopped bringing it in at 1.1.
PACKAGES = ("audio-separator[cpu]==0.49.1", "audioread")
RUNNER = Path(__file__).with_name("stems_runner.py")


def environment_python(home):
    folder = Path(home) / "env"
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare(home):
    """Create the separator's environment once; it sees this runtime's PyTorch instead of a second copy."""
    python = environment_python(home)
    ready = Path(home) / "env" / "ready"
    # A new build installs a new runtime: an environment that points at the old one is rebuilt.
    paths = "\n".join(site.getsitepackages()) + "\n"
    if ready.exists() and ready.read_text(encoding="utf-8") == paths:
        return python
    venv.create(Path(home) / "env", with_pip=True, clear=True)
    purelib = subprocess.run(
        [str(python), "-X", "utf8", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    # The runtime's CUDA PyTorch, NumPy and SciPy stay importable; pip only adds what is missing.
    Path(purelib, "acemusic-runtime.pth").write_text(paths, encoding="utf-8")
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", *PACKAGES],
        check=True,
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    ready.write_text(paths, encoding="utf-8")
    return python


def _run(python, source, output, models):
    # UTF-8 both ways, so a path such as "Minhas músicas" survives the round trip on Windows.
    command = [str(python), "-I", "-X", "utf8", str(RUNNER), str(source), str(output), str(models)]
    text = {"capture_output": True, "text": True, "encoding": "utf-8", "check": False}
    # The return code is read below, so a failure is reported with the separator's own last line.
    result = subprocess.run(command, **text)
    if result.returncode and "out of memory" in result.stderr.lower():
        # The resident song model leaves little GPU memory; the CPU is slower but always fits.
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        result = subprocess.run(command, **text, env=cpu)
    sys.stderr.write(result.stderr[-20000:])
    if result.returncode:
        lines = [line for line in result.stderr.splitlines() if line.strip()]
        raise RuntimeError(f"Stem separation failed: {lines[-1] if lines else result.returncode}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def separate(audio, directory, home, run=_run):
    """Write one 48 kHz FLAC per stem, each as long as the song; together they sum to it."""
    stems = Path(directory) / "stems"
    if all((stems / f"{name}.flac").exists() for name in STEMS):
        return list(STEMS)
    work = stems / "work"
    work.mkdir(parents=True, exist_ok=True)
    source = work / "song.flac"
    # Model PCM can pass 1.0, and the separator rescales any stem that peaks over 0.9:
    # give it the song at -6 dBFS peak and undo that on the way back, so the stems still add up.
    scale = 0.5 / max(float(np.max(np.abs(audio))), 1e-9)
    soundfile.write(str(source), audio * scale, RATE, subtype="PCM_24")
    files = run(prepare(home), source, work, Path(home) / "models")
    rest = audio.astype("float32")
    for name in STEMS:
        if name == "other":
            # Whatever the models left out (vocal bleed, effects) goes here, so the six stems sum to the song.
            temporary = stems / "other.part.flac"
            soundfile.write(str(temporary), rest, RATE, subtype="PCM_24")
            temporary.replace(stems / "other.flac")
            continue
        # The separator works at 44.1 kHz; bring each stem back onto the song's timeline.
        data, rate = soundfile.read(files[name], dtype="float32", always_2d=True)
        if rate != RATE:
            common = gcd(RATE, rate)
            data = resample_poly(data, RATE // common, rate // common, axis=0).astype("float32")
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        fitted = np.zeros_like(audio, dtype="float32")
        fitted[: min(len(data), len(audio))] = data[: len(audio)] / scale
        rest = rest - fitted
        temporary = stems / f"{name}.part.flac"
        soundfile.write(str(temporary), fitted, RATE, subtype="PCM_24")
        temporary.replace(stems / f"{name}.flac")
    for path in work.iterdir():
        path.unlink()
    work.rmdir()
    return list(STEMS)


def _reaper_project(names, seconds, bpm):
    tracks = "".join(
        f"""  <TRACK
    NAME "{name}"
    <ITEM
      POSITION 0
      LENGTH {seconds:.6f}
      NAME "{name}"
      <SOURCE WAVE
        FILE "stems/{name}.wav"
      >
    >
  >
"""
        for name in names
    )
    return f'<REAPER_PROJECT 0.1 "6.0" 0\n  SAMPLERATE {RATE} 0 0\n  TEMPO {bpm or 120} 4 4\n{tracks}>\n'


def stems_zip(directory, destination, options, title):
    """Package the stems as 24-bit WAV with a Reaper project, the lyrics and the song's facts."""
    stems = Path(directory) / "stems"
    names = [name for name in STEMS if (stems / f"{name}.flac").exists()]
    if not names:
        raise ValueError("Separate the song into stems first")
    bpm = options.get("bpm")
    seconds = soundfile.info(str(stems / f"{names[0]}.flac")).duration
    facts = {key: options[key] for key in ("bpm", "keyscale", "timesignature") if options.get(key)}
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            data, _ = soundfile.read(str(stems / f"{name}.flac"), dtype="float32")
            temporary = stems / f"{name}.zip.wav"
            soundfile.write(str(temporary), data, RATE, subtype="PCM_24")
            archive.write(temporary, f"stems/{name}.wav")
            temporary.unlink()
        archive.writestr("project.rpp", _reaper_project(names, seconds, bpm))
        if options.get("lyrics"):
            archive.writestr("lyrics.txt", options["lyrics"])
        archive.writestr(
            "song.json", json.dumps(dict(facts, title=title, caption=options.get("caption", "")), indent=2)
        )
    return {"stems": names}
