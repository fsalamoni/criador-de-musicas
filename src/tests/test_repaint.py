"""A rewritten section replaces only Start–End, with short crossfades at the seams."""

import unittest

import numpy as np

from acemusic import repaint


class Repaint(unittest.TestCase):
    def test_splice_keeps_the_recording_outside_the_section(self):
        rate = repaint.RATE
        original = np.zeros((10 * rate, 2), dtype=np.float32)
        new = np.ones((10 * rate - 100, 2), dtype=np.float32)  # the model may answer a little short
        out = repaint.splice(original, new, 2.0, 5.0)
        self.assertEqual(out.shape, original.shape)
        self.assertEqual(out[rate].tolist(), [0, 0])
        self.assertEqual(out[3 * rate].tolist(), [1, 1])
        self.assertEqual(out[7 * rate].tolist(), [0, 0])
        # The seams ramp instead of jumping.
        self.assertTrue(0 < out[2 * rate, 0] < 1)
        self.assertTrue(np.all(np.abs(np.diff(out[:, 0])) < 0.001))
        # A section that reaches the end keeps the new take to the last sample.
        self.assertEqual(repaint.splice(original, np.ones_like(original), 8.0, 10.0)[-1].tolist(), [1, 1])

    def test_section_must_lie_inside_the_song(self):
        self.assertEqual(repaint.section({"start": 1, "end": 4}, 10), (1.0, 4.0))
        # End past the song extends it, up to 600 s.
        self.assertEqual(repaint.section({"start": 8, "end": 40}, 10), (8.0, 40.0))
        for start, end in ((4, 2), (-1, 3), (11, 20), (2, 601), (2, 2.5)):
            with self.assertRaises(ValueError):
                repaint.section({"start": start, "end": end}, 10)


if __name__ == "__main__":
    unittest.main()
