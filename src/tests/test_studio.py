"""The Studio's stems package for a DAW, and mastered exports meet their loudness and ceiling."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import soundfile

from acemusic import audio_output, stems, studio


class Studio(unittest.TestCase):
    def test_stems_package_for_a_daw_at_the_songs_level(self):
        rate = 48000
        wave = (1.2 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)).astype("float32")
        audio = np.column_stack((wave, wave))
        with TemporaryDirectory() as folder:
            written, scale = stems.write({"vocals": audio, "drums": audio * 0.5}, Path(folder) / "stems")
            self.assertLess(scale, 1.0)
            names = [stem["name"] for stem in written] + ["gone"]
            archive = Path(folder) / "stems.zip"
            studio.stems_zip(folder, archive, names, scale, {"bpm": 96, "lyrics": "[Verse]\nla"}, "Song")
            with zipfile.ZipFile(archive) as packed:
                files = sorted(name for name in packed.namelist() if name.startswith("stems/"))
                self.assertEqual(files, ["stems/drums.wav", "stems/vocals.wav"])
                project = packed.read("project.rpp").decode()
                self.assertIn('FILE "stems/vocals.wav"', project)
                self.assertIn("TEMPO 96 4 4", project)
                self.assertEqual(packed.read("lyrics.txt").decode(), "[Verse]\nla")
                packed.extract("stems/vocals.wav", Path(folder) / "out")
            data, actual = soundfile.read(Path(folder) / "out" / "stems" / "vocals.wav")
            self.assertEqual(actual, rate)
            # Above full scale again: the shared storage scale is undone and float WAV keeps it.
            self.assertGreater(np.max(np.abs(data)), 1.1)

    def test_master_reaches_the_target_under_the_ceiling(self):
        rate = audio_output.RATE
        wave = 0.05 * np.sin(2 * np.pi * 440 * np.arange(3 * rate) / rate)
        audio = np.column_stack((wave, wave)).astype("<f4")
        listening = audio_output.track_gain(audio)
        self.assertEqual(audio_output.master(audio, None), (listening, -0.01))
        gain, ceiling = audio_output.master(audio, -14.0)
        self.assertAlmostEqual(20 * np.log10(gain / listening), 2.0, places=6)
        loud = audio_output.processed_range(audio * 8, 0, len(audio), gain, ceiling)
        self.assertLessEqual(np.max(np.abs(loud)), 10 ** (-1 / 20) + 1e-6)
        with self.assertRaises(ValueError):
            audio_output.master(audio, 0.0)


if __name__ == "__main__":
    unittest.main()
