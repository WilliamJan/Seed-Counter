from ultralytics import YOLO


def build_model(size="s", weights=None):
    if weights is None:
        weights = f"yolo26{size}-seg.pt"
    return YOLO(weights)


if __name__ == "__main__":
    model = build_model("n")
    model.info()