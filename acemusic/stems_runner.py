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
        # The second pass keeps the first label: song_(Instrumental)_<model>_(Bass)_htdemucs_6s.flac
        name = re.findall(r"_\(([^)]+)\)_", Path(path).name)[-1].lower()
        found[name] = Path(separator.output_dir) / Path(path).name
    return found


def main(source, output, models):
    separator = Separator(output_dir=output, model_file_dir=models, output_format="FLAC")
    first = stems(separator, VOCALS, source)
    vocals = first.pop("vocals")
    instrumental = next(iter(first.values()))
    second = stems(separator, INSTRUMENTS, instrumental)
    # The caller rebuilds "other" as the song minus the five named stems, vocal bleed included.
    result = {name: str(second[name]) for name in ("drums", "bass", "guitar", "piano", "other")}
    print(json.dumps(dict(result, vocals=str(vocals))))


if __name__ == "__main__":
    main(*sys.argv[1:4])
