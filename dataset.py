from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class SeedDataset(Dataset):
    def __init__(self, image_dir, label_dir, size=(640, 640), edge_px=2):
        self.images = sorted(Path(image_dir).glob("*.jpg"))
        self.labels = Path(label_dir)
        self.size = size
        self.edge_px = edge_px

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        h, w = self.size
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h))

        mask = np.zeros((h, w), np.uint8)
        label = self.labels / f"{path.stem}.txt"
        if label.exists():
            for line in label.read_text().splitlines():
                vals = line.split()
                if len(vals) < 7:
                    continue
                pts = np.array(vals[1:], np.float32).reshape(-1, 2)
                pts = np.round(pts * [w, h]).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
                cv2.polylines(mask, [pts], True, 2, self.edge_px)

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        return img, torch.from_numpy(mask).long()