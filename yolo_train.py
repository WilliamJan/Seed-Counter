import argparse, shutil
from pathlib import Path
from ultralytics import YOLO

WEIGHTS = "yolo26s-seg.pt"
DEVICE = None
WORKERS = 4
NAME = "seeds"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imagesize", type=int, default=1024)
    args = parser.parse_args()

    data = args.data.resolve()
    yaml = data / "data.yaml"
    yaml.write_text(
        f"path: '{data.as_posix()}'\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n  0: seed\n")

    model = YOLO(WEIGHTS)
    model.train(
        data=str(data / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imagesize,
        batch=args.batch,
        device=DEVICE,
        workers=WORKERS,
        project="runs",
        name=NAME,
        patience=10,
        seed=42,
        flipud=0.5,
        fliplr=0.5,
    )

    shutil.copy(model.trainer.best, args.out)

if __name__ == "__main__":
    main()