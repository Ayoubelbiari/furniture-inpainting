# comfy-inpaint

Test open-source diffusion models on furniture inpainting from the command line, through the ComfyUI API.

## Usage

Start ComfyUI (`python main.py`, add `--lowvram` on small GPUs), then:

```bash
pip install -r requirements.txt
python cli.py models
python cli.py run chair.png chair_mask.png "blue plaid on a chair" -m sd15-inpaint -o chair_out.png
python cli.py batch ../data "blue plaid on a {name}" -m sd15-inpaint sd3.5-medium
```

White areas of the mask are repainted, the rest of the image is kept unchanged.

`models.json` lists the expected file names. Checkpoints go in ComfyUI's `models/checkpoints`.
FLUX Fill goes in `models/diffusion_models`, with `clip_l.safetensors` and `t5xxl_fp8_e4m3fn.safetensors`
in `models/text_encoders` and `ae.safetensors` in `models/vae`.
