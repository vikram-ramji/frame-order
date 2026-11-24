"""Recover the original order of shuffled video frames.

usage: python order.py [frames-dir]    (default /frames)

Prints the PNG names, one per line, in the recovered order.
"""
from __future__ import annotations

import os
import sys

from frame_order.pipeline import order_frames


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "/frames"
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".png"))
    if not names:
        return
    order = order_frames([os.path.join(folder, n) for n in names])
    assert sorted(order) == list(range(len(names)))
    sys.stdout.write("".join(names[i] + "\n" for i in order))


if __name__ == "__main__":
    main()
