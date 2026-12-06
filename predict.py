"""Run a YOLO26 segmentation model on every image in a folder and show results with OpenCV."""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
WINDOW = "predictions"

# Display settings
POLYGON_COLOR = (0, 0, 255)  # BGR order, not RGB (this is green)
POLYGON_ALPHA = 0          # fill opacity: 0 = outline only, 1 = solid
SHOW_LABEL = True  # draw class names
SHOW_CONF = True   # draw confidence scores
LABEL_SIZE = 0.8   # label text scale: smaller number = smaller text


def fit_to_screen(img, max_w, max_h):
    """Shrink large images so they fit in the window (never upscales)."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def draw(result):
    """Render predictions using the display settings above."""
    img = result.orig_img.copy()
    polygons = []
    if result.masks is not None:
        polygons = [p.astype("int32") for p in result.masks.xy]

    # Semi-transparent fill, then a solid outline
    overlay = img.copy()
    for poly in polygons:
        if len(poly):
            cv2.fillPoly(overlay, [poly], POLYGON_COLOR)
    img = cv2.addWeighted(overlay, POLYGON_ALPHA, img, 1 - POLYGON_ALPHA, 0)
    for poly in polygons:
        if len(poly):
            cv2.polylines(img, [poly], True, POLYGON_COLOR, 2, cv2.LINE_AA)

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls = int(box.cls[0])
        color = POLYGON_COLOR
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 0)

        parts = []
        if SHOW_LABEL:
            parts.append(result.names[cls])
        if SHOW_CONF:
            parts.append(f"{float(box.conf[0]):.2f}")
        if not parts:
            continue

        text = " ".join(parts)
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, round(LABEL_SIZE * 2))
        (tw, th), base = cv2.getTextSize(text, font, LABEL_SIZE, thickness)
        top = max(y1 - th - base, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw, top + th + base), color, -1)
        cv2.putText(img, text, (x1, top + th), font, LABEL_SIZE, (255, 255, 255), thickness, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="blender_runs/2/best.pt")
    parser.add_argument("--source", default="unseen")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=None, help="defaults to the model's own setting")
    parser.add_argument("--max-width", type=int, default=1600)
    parser.add_argument("--max-height", type=int, default=900)
    args = parser.parse_args()

    weights = Path(args.weights)
    source = Path(args.source)
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights.resolve()}")
    if not source.is_dir():
        raise SystemExit(f"Image folder not found: {source.resolve()}")

    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {source.resolve()}")

    model = YOLO(str(weights))
    predict_args = {"conf": args.conf, "retina_masks": True, "verbose": False}
    if args.imgsz:
        predict_args["imgsz"] = args.imgsz

    print("Keys: any key / d = next, a = previous, q / Esc = quit")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    cache = {}
    i = 0
    while 0 <= i < len(images):
        path = images[i]
        if i not in cache:
            result = model.predict(str(path), **predict_args)[0]
            count = len(result.boxes)
            view = fit_to_screen(draw(result), args.max_width, args.max_height)
            cache[i] = (view, count)
        view, count = cache[i]

        title = f"[{i + 1}/{len(images)}] {path.name} - {count} detections"
        print(title)
        cv2.imshow(WINDOW, view)
        cv2.setWindowTitle(WINDOW, title)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            i = max(i - 1, 0)
        else:
            i += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()