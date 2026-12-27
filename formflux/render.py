"""python render.py rose [--still 9.5] [--preview]"""
import argparse
import importlib
import pathlib
import time

from PIL import Image

from engine.export import Mp4
from engine.renderer import HEIGHT, WIDTH, Studio

EPISODES = {"rose": "Rose", "butterfly": "Butterfly",
            "watch": "Watch", "cherry": "CherryTree",
            "astronaut": "Astronaut", "bouquet": "Bouquet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", choices=EPISODES)
    ap.add_argument("--still", type=float, nargs="+",
                    help="save PNG frames at these seconds instead")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    module = importlib.import_module(f"episodes.{args.episode}")
    studio = Studio(getattr(module, EPISODES[args.episode])())
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{studio.text.count:,} glyphs")
    if args.still:
        for t in args.still:
            frame = min(round(t * 30), studio.timeline.frames - 1)
            image = Image.frombytes("RGB", (WIDTH, HEIGHT),
                                    studio.render_frame(frame))
            image.save(out / f"{args.episode}_{t:05.2f}.png")
        return
    path = out / f"formflux_{args.episode}.mp4"
    video, start = Mp4(path, WIDTH, HEIGHT, 30), time.time()
    for frame in range(studio.timeline.frames):
        video.write(studio.render_frame(frame))
        if frame % 45 == 44:
            print(f"{frame + 1}/{studio.timeline.frames}"
                  f"  {time.time() - start:.0f}s", flush=True)
    video.close()
    print(path)


if __name__ == "__main__":
    main()
