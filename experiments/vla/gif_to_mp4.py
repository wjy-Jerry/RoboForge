"""Encode a recorded simulator GIF as an H.264 preview at 125/12 FPS."""

import argparse
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageSequence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gif", type=Path)
    parser.add_argument("mp4", type=Path)
    args = parser.parse_args()
    with Image.open(args.gif) as source, av.open(str(args.mp4), "w") as destination:
        stream = destination.add_stream("libx264", rate=Fraction(125, 12))
        stream.width, stream.height = source.size
        stream.pix_fmt = "yuv420p"
        for image in ImageSequence.Iterator(source):
            durations = round(image.info.get("duration", 96) / 96)
            for _ in range(max(1, durations)):
                frame = av.VideoFrame.from_image(image.convert("RGB"))
                for packet in stream.encode(frame):
                    destination.mux(packet)
        for packet in stream.encode():
            destination.mux(packet)
