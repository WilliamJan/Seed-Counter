import csv
import json
import tempfile
from pathlib import Path
import argparse

from ultralytics import YOLO

IMAGE_DIR = Path("./unseen_real_images/test/images")
LABEL_DIR = Path("./unseen_real_images/test/labels")

CONFS = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10 to 0.90
IOUS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
MAX_DET = 2000          # keep above the most seeds in any image
OUTPUT_CSV = "results.csv"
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


def write_data_yaml(model, folder):
    """Temporary dataset file that points validation at the unseen images."""
    images = json.dumps(IMAGE_DIR.resolve().as_posix())
    path = Path(folder) / "unseen.yaml"
    # JSON strings and dicts are also valid YAML
    path.write_text(f"train: {images}\nval: {images}\n"
                    f"names: {json.dumps(model.names)}\n")
    return str(path)


def map_scores(data_yaml, iou, imgsz, folder, model_path):
    """mAP50 and mAP50-95 at one NMS IoU (box, plus mask for segmentation models)."""
    # A fresh model keeps validation separate from the prediction runs.
    # conf is left at the low default, since mAP needs the whole confidence range.
    metrics = YOLO(model_path).val(
        data=data_yaml, split="val", imgsz=imgsz, iou=iou, max_det=MAX_DET,
        batch=1, plots=False, verbose=False, project=folder, name="val",
        exist_ok=True,
    )
    scores = {"box_map50": metrics.box.map50, "box_map50_95": metrics.box.map}
    if hasattr(metrics, "seg"):
        scores["mask_map50"] = metrics.seg.map50
        scores["mask_map50_95"] = metrics.seg.map
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    truth = load_ground_truth()
    model = YOLO(args.model.resolve())
    imgsz = model.overrides.get("imgsz", 640)              # same size as training
    print(f"Testing {len(truth)} images at imgsz={imgsz}")

    rows, map_rows = [], []
    temp = tempfile.TemporaryDirectory()
    data_yaml = write_data_yaml(model, temp.name)
    for iou in IOUS:
        print(f"Running IoU {iou:.2f}...")
        scores_per_image = []
        for image in truth:
            result = model.predict(
                str(image), conf=min(CONFS), iou=iou, imgsz=imgsz,
                max_det=MAX_DET, verbose=False,
            )[0]
            scores_per_image.append(result.boxes.conf.tolist())

        maps = map_scores(data_yaml, iou, imgsz, temp.name, str(args.model.resolve()))
        map_rows.append({"iou": iou, **maps})

        for conf in CONFS:
            predicted = [sum(s > conf for s in scores) for scores in scores_per_image]
            rows.append({"conf": conf, "iou": iou,
                         **score(predicted, list(truth.values())), **maps})
    temp.cleanup()

    # Lowest error first; ties go to more exact images, then less bias
    rows.sort(key=lambda r: (r["mae"], -r["exact_pct"], abs(r["bias"])))

    with open(args.out.resolve(), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nTop 10 settings")
    print(f"{'conf':>5} {'iou':>5} {'MAE':>7} {'bias':>7} {'exact':>7} {'pred/true':>13}")
    for r in rows[:10]:
        print(f"{r['conf']:5.2f} {r['iou']:5.2f} {r['mae']:7.2f} {r['bias']:+7.2f} "
              f"{r['exact_pct']:6.1f}% {r['total_pred']:>6}/{r['total_true']}")

    print("\nmAP by IoU (does not depend on your conf setting)")
    names = list(map_rows[0])[1:]
    print(f"{'iou':>5} " + " ".join(f"{n:>14}" for n in names))
    for r in map_rows:
        print(f"{r['iou']:5.2f} " + " ".join(f"{r[n]:14.4f}" for n in names))

    best = rows[0]
    print(f"\nBest: conf={best['conf']}, iou={best['iou']}")
    print(f"All results saved to {args.out}")


if __name__ == "__main__":
    main()