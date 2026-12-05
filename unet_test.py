import csv
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from dataset import SeedDataset
from unet_model import UNET

MODEL_PATH = "./unet_seeds.pth"

IMAGE_DIR = Path("./unseen_real_images/test/images")
LABEL_DIR = Path("./unseen_real_images/test/labels")

SIZE = (640, 640)       # (height, width), same as training
EDGE_PX = 2             # same as training
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # interior probability
MIN_AREAS = [0, 5, 10, 20, 30, 50, 75, 100]   # smaller blobs are ignored (pixels at SIZE)
OUTPUT_CSV = "testing_unet.csv"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_ground_truth():
    """Returns {image path: seed count}. One label line = one seed."""
    truth, missing = {}, []
    for image in sorted(IMAGE_DIR.iterdir()):
        if image.suffix.lower() not in IMAGE_TYPES:
            continue
        label = LABEL_DIR / f"{image.stem}.txt"
        if not label.exists():
            missing.append(image.name)
            continue
        truth[image] = sum(1 for line in label.read_text().splitlines() if line.strip())

    if missing:
        print(f"Skipping {len(missing)} images with no label file, e.g. {missing[:3]}")
        print("(For an image with zero seeds, add an empty .txt file.)")
    if not truth:
        raise SystemExit("No labelled images found. Check IMAGE_DIR and LABEL_DIR.")
    return truth


def score(predicted, actual):
    errors = [p - a for p, a in zip(predicted, actual)]
    n = len(errors)
    return {
        "mae": sum(abs(e) for e in errors) / n,            # average miscount per image
        "bias": sum(errors) / n,                           # + overcounts, - undercounts
        "exact_pct": 100 * sum(e == 0 for e in errors) / n,
        "total_pred": sum(predicted),
        "total_true": sum(actual),
    }


def blob_areas(binary):
    """Pixel area of every separate blob."""
    labels, _ = ndimage.label(binary)
    return np.bincount(labels.ravel())[1:]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    truth = load_ground_truth()

    model = UNET(out_channels=3).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Reuse SeedDataset so loading and masks match training
    ds = SeedDataset(IMAGE_DIR, LABEL_DIR, size=SIZE, edge_px=EDGE_PX)
    ds.images = list(truth)
    print(f"Testing {len(ds)} images at size={SIZE} on {device}")

    counts = {(t, a): [] for t in THRESHOLDS for a in MIN_AREAS}
    inter, total = np.zeros(3), np.zeros(3)

    for i in range(len(ds)):
        image, mask = ds[i]
        with torch.no_grad():
            probs = model(image[None].to(device)).softmax(dim=1)[0].cpu()

        pred, mask = probs.argmax(dim=0).numpy(), mask.numpy()
        for c in range(3):
            inter[c] += ((pred == c) & (mask == c)).sum()
            total[c] += (pred == c).sum() + (mask == c).sum()

        interior = probs[1].numpy()
        for t in THRESHOLDS:
            areas = blob_areas(interior > t)
            for a in MIN_AREAS:
                counts[t, a].append(int((areas >= a).sum()))

    rows = [{"threshold": t, "min_area": a, **score(p, list(truth.values()))}
            for (t, a), p in counts.items()]
    # Lowest error first; ties go to more exact images, then less bias
    rows.sort(key=lambda r: (r["mae"], -r["exact_pct"], abs(r["bias"])))

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nTop 10 settings")
    print(f"{'thr':>5} {'area':>5} {'MAE':>7} {'bias':>7} {'exact':>7} {'pred/true':>13}")
    for r in rows[:10]:
        print(f"{r['threshold']:5.2f} {r['min_area']:5d} {r['mae']:7.2f} {r['bias']:+7.2f} "
              f"{r['exact_pct']:6.1f}% {r['total_pred']:>6}/{r['total_true']}")

    dice = (2 * inter + 1e-8) / (total + 1e-8)
    print(f"\nPixel Dice: background {dice[0]:.4f}, interior {dice[1]:.4f}, edge {dice[2]:.4f}")

    best = rows[0]
    print(f"\nBest: threshold={best['threshold']}, min_area={best['min_area']}")
    print(f"All results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()