import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def fit(size, target):
    scale = target / max(size)
    return tuple(max(16, round(side * scale / 16) * 16) for side in size)


def build(model, image, mask, prompt, seed, steps=None, cfg=None):
    config = MODELS[model]
    workflow = json.loads((HERE / "workflows" / f"{config['workflow']}.json").read_text())
    key = "unet_name" if config["workflow"] == "flux_fill" else "ckpt_name"
    workflow["model"]["inputs"][key] = config["file"]
    workflow["image"]["inputs"]["image"] = image
    workflow["mask"]["inputs"]["image"] = mask
    workflow["prompt"]["inputs"]["text"] = prompt
    sampler = workflow["sampler"]["inputs"]
    sampler["seed"] = seed
    sampler["steps"] = steps or sampler["steps"]
    sampler["cfg"] = cfg or config.get("cfg", sampler["cfg"])
    return workflow


def inpaint(client, model, image_path, mask_path, prompt, seed=0, steps=None, cfg=None):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        raise ValueError(f"image is {image.size} but mask is {mask.size}")
    size = fit(image.size, MODELS[model]["size"])
    image_name = client.upload(to_png(image.resize(size, Image.LANCZOS)))
    mask_name = client.upload(to_png(mask.resize(size, Image.NEAREST).convert("RGB")))
    data = client.run(build(model, image_name, mask_name, prompt, seed, steps, cfg))
    result = Image.open(io.BytesIO(data)).convert("RGB").resize(image.size, Image.LANCZOS)
    return Image.composite(result, image, mask)
