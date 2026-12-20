"""Stems land on the song's 48 kHz timeline, and mastered exports meet their loudness and ceiling."""

from pathlib import Path
import site
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import soundfile

from acemusic import audio_output, studio


class Studio(unittest.TestCase):
    def test_stems_match_the_song_and_package_for_a_daw(self):
        rate = 48000
        # A 0.9 peak: the separator hears it at 0.5, and the stems come back at 1.8 times its answer.
        song = (0.9 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)).astype("float32")
        audio = np.column_stack((song, song))

        def fake_separator(python, source, work, models):
            # The real separator answers at 44.1 kHz, a little short, mono for one stem.
            files = {}
            for index, name in enumerate(studio.STEMS):
                data = np.full((44000, 1 if name == "bass" else 2), index / 200, dtype="float32")
                files[name] = str(Path(work) / f"{name}.flac")
                soundfile.write(files[name], data, 44100)
            return files

        with TemporaryDirectory() as folder:
            home = Path(folder) / "stems-home"
            (home / "env").mkdir(parents=True)
            (home / "env" / "ready").write_text("\n".join(site.getsitepackages()) + "\n", encoding="utf-8")
            names = studio.separate(audio, folder, home, run=fake_separator)
            self.assertEqual(names, list(studio.STEMS))
            self.assertFalse((Path(folder) / "stems" / "work").exists())
            total = np.zeros_like(audio, dtype="float64")
            for index, name in enumerate(names):
                data, actual = soundfile.read(Path(folder) / "stems" / f"{name}.flac")
                self.assertEqual((actual, data.shape), (rate, audio.shape))
                if name != "other":
                    self.assertAlmostEqual(data[rate // 2, 1], 1.8 * index / 200, places=3)
                total += data
            # "other" takes whatever the named stems miss, so the six add back up to the song.
            self.assertLess(np.max(np.abs(total - audio)), 1e-4)
            # A second request reuses the stems without running the separator.
            self.assertEqual(studio.separate(audio, folder, home, run=None), names)

            archive = Path(folder) / "stems.zip"
            studio.stems_zip(folder, archive, {"bpm": 96, "lyrics": "[Verse]\nla", "caption": "pop"}, "Song")
            with zipfile.ZipFile(archive) as packed:
                self.assertIn("stems/drums.wav", packed.namelist())
                self.assertIn('FILE "stems/vocals.wav"', packed.read("project.rpp").decode())
                self.assertIn("TEMPO 96 4 4", packed.read("project.rpp").decode())
                self.assertEqual(packed.read("lyrics.txt").decode(), "[Verse]\nla")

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
