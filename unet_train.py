import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SeedDataset
from unet_model import UNET

device = "cuda" if torch.cuda.is_available() else "cpu"

train_loader = DataLoader(SeedDataset("real_dataset/train/images", "real_dataset/train/labels"), batch_size=2, shuffle=True)
valid_loader = DataLoader(SeedDataset("real_dataset/valid/images", "real_dataset/valid/labels"), batch_size=2)
test_loader = DataLoader(SeedDataset("real_dataset/test/images", "real_dataset/test/labels"), batch_size=2)

model = UNET(out_channels=3).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


def evaluate(loader):
    model.eval()
    total = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            total += loss_fn(model(images), masks).item()
    return total / len(loader)


for epoch in range(50):
    model.train()
    total = 0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), masks)
        loss.backward()
        optimizer.step()
        total += loss.item()

    print(epoch + 1, "train:", total / len(train_loader), "valid:", evaluate(valid_loader))
    torch.save(model.state_dict(), "unet_seeds.pth")

print("test:", evaluate(test_loader))