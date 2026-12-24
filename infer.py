"""Animate a portrait with hair, eyeglasses, a beard or a hat from other photos."""
import argparse

import imageio
import torch
from PIL import Image

from durian.pipeline import Durian
from durian.preprocess import ATTRIBUTES, Preprocessor


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def write_video(path, frames, fps):
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", output_params=["-crf", "16"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--portrait", required=True, help="photo of the person to animate")
    for name in ATTRIBUTES:
        parser.add_argument(f"--{name}", help=f"photo of a person with the {name} to transfer")
    parser.add_argument("--driving", required=True, help="video of a face, or a .npz motion file")
    parser.add_argument("--output", default="output.mp4", help="video to write")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames of the driving video")
    parser.add_argument("--steps", type=int, default=20, help="denoising steps")
    parser.add_argument("--guidance", type=float, default=3.5, help="classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()

    attributes = {name: Image.open(path) for name in ATTRIBUTES if (path := getattr(args, name))}
    if not attributes:
        parser.error("give at least one of " + ", ".join(f"--{name}" for name in ATTRIBUTES))

    inputs = Preprocessor(args.device)(Image.open(args.portrait), attributes, args.driving, args.max_frames)
    if args.device == "cuda":
        torch.cuda.empty_cache()
    frames = Durian(args.device)(inputs, args.steps, args.guidance, args.seed)
    write_video(args.output, frames, inputs.fps)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
