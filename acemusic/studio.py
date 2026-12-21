"""The Studio's stems as a ZIP: float WAV, a Reaper project, the lyrics and the song's facts."""

import json
from pathlib import Path
import zipfile

import soundfile

from . import stems as stem_files

RATE = 48000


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


def stems_zip(directory, destination, names, scale, options, title):
    """Package the separated stems (Opus at a shared scale) back at the song's level."""
    folder = Path(directory) / "stems"
    names = [name for name in names if (folder / f"{name}.opus").is_file()]
    if not names:
        raise ValueError("Separate the song into stems first")
    seconds = 0.0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            pcm = stem_files.read(folder / f"{name}.opus", scale)
            seconds = max(seconds, len(pcm) / RATE)
            temporary = folder / f"{name}.zip.wav"
            # 32-bit float: a stem may peak above full scale, and the stems must still add up to the song.
            soundfile.write(str(temporary), pcm, RATE, subtype="FLOAT")
            archive.write(temporary, f"stems/{name}.wav")
            temporary.unlink()
        archive.writestr("project.rpp", _reaper_project(names, seconds, options.get("bpm")))
        if options.get("lyrics"):
            archive.writestr("lyrics.txt", options["lyrics"])
        facts = {key: options[key] for key in ("bpm", "keyscale", "timesignature") if options.get(key)}
        archive.writestr("song.json", json.dumps(dict(facts, title=title, caption=options.get("caption", "")), indent=2))
    return {"stems": names}
