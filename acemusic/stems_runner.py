"""Run in the separator's own environment: song -> vocals, drums, bass, guitar, piano, other.

Usage: python -I stems_runner.py SONG OUTPUT_DIR MODEL_DIR. Prints one JSON line: stem name -> file.
"""

import json
from pathlib import Path
import re
import sys

import soundfile
from audio_separator.separator import Separator

# Vocals: Mel-Band RoFormer (Kimberley Jensen). Instruments: HT-Demucs 6 stems (Meta, MIT).
VOCALS = "vocals_mel_band_roformer.ckpt"
INSTRUMENTS = "htdemucs_6s.yaml"


def stems(separator, model, source):
    separator.load_model(model_filename=model)
    found = {}
    for path in separator.separate(str(source)):
        name = re.search(r"_\(([^)]+)\)_", Path(path).name).group(1).lower()
        found[name] = Path(separator.output_dir) / Path(path).name
    return found


def main(source, output, models):
    separator = Separator(output_dir=output, model_file_dir=models, output_format="FLAC")
    first = stems(separator, VOCALS, source)
    vocals = first.pop("vocals")
    instrumental = next(iter(first.values()))
    second = stems(separator, INSTRUMENTS, instrumental)
    # Vocal bleed left in the instrumental goes to "other", so the six stems still sum to the song.
    other, rate = soundfile.read(second["other"], always_2d=True)
    bleed, _ = soundfile.read(second.pop("vocals"), always_2d=True)
    soundfile.write(second["other"], other + bleed[: len(other)], rate, subtype="PCM_24")
    result = {name: str(second[name]) for name in ("drums", "bass", "guitar", "piano", "other")}
    print(json.dumps(dict(result, vocals=str(vocals))))


if __name__ == "__main__":
    main(*sys.argv[1:4])
