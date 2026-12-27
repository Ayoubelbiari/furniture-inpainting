# Image inpainting benchmark

Comparison of inpainting models on furniture images.

Prompt: *blue plaid on a {chair / sofa / table}*

**Selected model: SD 3.5 Large.** See the [full report](docs/report.pdf).

## Results

| Model | Time (s) | VRAM (GB) | Price ($/image) | Visual quality |
|---|---|---|---|---|
| SD 3.5 Large | 9.8 | 24 | 0.065 | Good |
| FLUX.1 Fill Pro | 8.1 | 32 | 0.055 | Medium |
| Recraft V3 | 6.4 | 64 | 0.04 | Medium |
| DALL·E 3 | 45 | - | 0.08 - 0.12 | Medium |
| ControlNet interior design | 5 | ≤ 24 | - | Bad |

PSNR and SSIM scores are in [metrics.csv](experimentations/results/metrics.csv).

## Folders

- `data/`: test images and masks
- `experimentations/`: model outputs and evaluation script
- `comfyui/`: [CLI](comfyui/README.md) to run open-source models through ComfyUI
- `docs/`: report

## Run the evaluation

```bash
pip install -r requirements.txt
python experimentations/evaluate.py
```
