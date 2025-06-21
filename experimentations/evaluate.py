import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RESULTS = HERE / "results"
OBJECTS = ["chair", "sofa", "table"]
MODELS = [
    "sd3.5-large",
    "sd3.5-large-turbo",
    "sd3.5-medium",
    "flux-fill-pro",
    "flux-dev",
    "recraft-v3",
    "dalle3",
    "controlnet-interior-design",
]


def load(path):
    return Image.open(path).convert("RGB")


def score(original, output, keep):
    """PSNR and SSIM over the pixels where `keep` is True."""
    a, b = np.asarray(original), np.asarray(output)
    mse = np.mean((a[keep].astype(float) - b[keep]) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse else float("inf")
    _, ssim = structural_similarity(a, b, channel_axis=2, full=True)
    return psnr, ssim[keep].mean()


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    fig, axes = plt.subplots(len(OBJECTS), len(MODELS) + 1, figsize=(24, 8))
    for i, obj in enumerate(OBJECTS):
        original = load(DATA / "images" / f"{obj}.png")
        keep = np.asarray(Image.open(DATA / "masks" / f"{obj}.png").convert("L")) < 128
        axes[i, 0].imshow(original)
        for j, model in enumerate(MODELS, start=1):
            output = load(next((HERE / "outputs" / model).glob(f"{obj}.*")))
            axes[i, j].imshow(output)
            row = {
                "model": model,
                "object": obj,
                "size": "x".join(map(str, output.size)),
                "psnr": "",
                "ssim": "",
            }
            # Outputs with another size are not aligned with the original.
            if output.size == original.size:
                psnr, ssim = score(original, output, keep)
                row.update(psnr=f"{psnr:.2f}", ssim=f"{ssim:.4f}")
            rows.append(row)
    for ax, title in zip(axes[0], ["original"] + MODELS):
        ax.set_title(title, fontsize=11)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=90)

    rows.sort(key=lambda r: MODELS.index(r["model"]))
    with open(RESULTS / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
