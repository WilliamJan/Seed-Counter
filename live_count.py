import argparse
import threading
import time
from pathlib import Path
import cv2
from yolo_model import build_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_URL = "http://192.168.2.111:8080/video"
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def newest_weights():
    found = list((BASE_DIR / "runs").rglob("best.pt"))
    if not found:
        raise SystemExit("No best.pt found under runs/. Pass one with --weights.")
    return max(found, key=lambda p: p.stat().st_mtime)
    #print(found)
    #return found[0]


class LatestFrame:
    """Reads the stream in a background thread and keeps only the newest frame.

    If the video were read inside the main loop, the model would be slower than the camera and
    frames would pile up in a buffer, so the picture would run seconds behind real life."""

    def __init__(self, url):
        self.url = url
        self.frame = None
        self.frame_id = 0
        self.lock = threading.Lock()
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stopped:
            cap = cv2.VideoCapture(self.url)
            if not cap.isOpened():
                print(f"Could not open {self.url}. Is DroidCam open on the phone? Retrying...")
                time.sleep(2)
                continue
            print("Connected to the stream.")
            while not self.stopped:
                ok, frame = cap.read()
                if not ok:
                    print("Lost the stream, reconnecting...")
                    break
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
            cap.release()
            time.sleep(1)

    def get(self):
        with self.lock:
            return self.frame, self.frame_id


def fit_to_screen(image, max_side):
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def draw_overlay(image, smooth_count, raw_count, conf, fps):
    cv2.rectangle(image, (0, 0), (image.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(image, f"Seeds: {smooth_count}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, f"now {raw_count}   conf {conf:.2f}   {fps:.1f} fps", (image.shape[1] - 330, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL, help="DroidCam stream address")
    parser.add_argument("--weights", default=None, help="default: newest best.pt under runs/")
    parser.add_argument("--conf", type=float, default=0.25, help="starting confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1024, help="use the same size you trained with")
    parser.add_argument("--device", default=None, help="0, cpu, ... (default: auto)")
    parser.add_argument("--smooth", type=int, default=7, help="frames used for the median count")
    parser.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                        help="rotate the frames if the phone sends them sideways")
    parser.add_argument("--display", type=int, default=900, help="longest side of the window in pixels")
    args = parser.parse_args()

    weights = Path(args.weights) if args.weights else newest_weights()
    print(f"Weights: {weights}")
    model = build_model(weights=str(weights))
    reader = LatestFrame(args.url)

    conf = args.conf
    last_id, fps, t_prev, shown = 0, 0.0, time.time(), None

    # For every frame
    while True:
        frame, frame_id = reader.get()

        if frame is not None and frame_id != last_id:
            last_id = frame_id

            # Predict current frame
            result = model.predict(frame, imgsz=args.imgsz, conf=conf, device=args.device, verbose=False)[0]
            count = str(len(result.boxes))

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
            t_prev = now

            shown = fit_to_screen(result.plot(boxes=False, labels=False), args.display)
            cv2.putText(shown, f"Prediction: {count}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255))
            cv2.putText(shown, f"FPS: {round(fps)}", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255))
            cv2.imshow("Live Seed Counter | q to exit", shown)


        # Keyboard Input
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    reader.stopped = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()