import argparse
from pathlib import Path

from client import ComfyClient
from inpaint import MODELS, inpaint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--steps", type=int)
    common.add_argument("--cfg", type=float)

    run = commands.add_parser("run", parents=[common])
    run.add_argument("image")
    run.add_argument("mask")
    run.add_argument("prompt")
    run.add_argument("-m", "--model", choices=MODELS, default="sd15-inpaint")
    run.add_argument("-o", "--output", default="output.png")

    batch = commands.add_parser("batch", parents=[common])
    batch.add_argument("data", help="folder with images/ and masks/")
    batch.add_argument("prompt", help="{name} is replaced by the image name")
    batch.add_argument("-m", "--models", nargs="+", choices=MODELS, default=["sd15-inpaint"])
    batch.add_argument("-o", "--output", default="outputs")

    args = parser.parse_args()
    if args.command == "models":
        for name, config in MODELS.items():
            print(f"{name:15} {config['file']}")
        return

    if args.command == "run":
        jobs = [(args.model, args.image, args.mask, args.prompt, Path(args.output))]
    else:
        images = sorted(Path(args.data, "images").glob("*.png"))
        if not images:
            parser.error(f"no png images in {args.data}/images")
        jobs = [
            (model, image, Path(args.data, "masks", image.name),
             args.prompt.replace("{name}", image.stem), Path(args.output, model, image.name))
            for model in args.models
            for image in images
        ]

    client = ComfyClient(args.url)
    for model, image, mask, prompt, output in jobs:
        result = inpaint(client, model, image, mask, prompt, args.seed, args.steps, args.cfg)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save(output)
        print(output)


if __name__ == "__main__":
    main()
