from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robustness import LEVELS, conditions, degrade  # noqa: E402


def handwriting() -> np.ndarray:
    """White paper with a dark stroke, like a CVL string."""
    image = np.full((60, 240, 3), 245, np.uint8)
    image[20:40, 30:210] = (60, 60, 160)
    return image


class DegradeTest(unittest.TestCase):
    def test_every_condition_gives_a_colour_image(self) -> None:
        for kind, level in conditions():
            out = degrade(handwriting(), kind, level, seed=3)
            self.assertEqual(out.dtype, np.uint8, kind)
            self.assertEqual(out.ndim, 3, kind)
            self.assertEqual(out.shape[2], 3, kind)

    def test_the_same_seed_gives_the_same_image(self) -> None:
        for kind, level in conditions():
            a = degrade(handwriting(), kind, level, seed=11)
            b = degrade(handwriting(), kind, level, seed=11)
            np.testing.assert_array_equal(a, b, kind)

    def test_stronger_levels_change_the_image_more(self) -> None:
        clean = handwriting().astype(np.float32)
        for kind in LEVELS:
            if kind in ("rotate", "combined"):  # these change the size
                continue
            change = [np.abs(degrade(handwriting(), kind, level, seed=5) - clean).mean() for level in (1, 2, 3)]
            self.assertLess(change[0], change[2], kind)

    def test_clean_is_unchanged(self) -> None:
        np.testing.assert_array_equal(degrade(handwriting(), "clean", 0, seed=0), handwriting())


if __name__ == "__main__":
    unittest.main()
