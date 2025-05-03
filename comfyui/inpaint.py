import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())


def build(model, image, mask, prompt, seed, steps=None, cfg=None):
    config = MODELS[model]
    workflow = json.loads((HERE / "workflows" / f"{config['workflow']}.json").read_text())
    workflow["model"]["inputs"]["ckpt_name"] = config["file"]
    workflow["image"]["inputs"]["image"] = image
    workflow["mask"]["inputs"]["image"] = mask
    workflow["prompt"]["inputs"]["text"] = prompt
    sampler = workflow["sampler"]["inputs"]
    sampler["seed"] = seed
    sampler["steps"] = steps or sampler["steps"]
    sampler["cfg"] = cfg or sampler["cfg"]
    return workflow
