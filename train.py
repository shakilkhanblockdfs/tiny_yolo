import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import glob

IMG_SIZE = 416

class TinyDataset(Dataset):
    def __init__(self):
        self.images = glob.glob("data/images/*.jpg")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label_path = img_path.replace("images", "labels").replace(".jpg", ".txt")

        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img = torch.tensor(list(img.getdata()), dtype=torch.float32).view(IMG_SIZE, IMG_SIZE, 3)
        img = img.permute(2, 0, 1) / 255.0

        with open(label_path) as f:
            _, xc, yc, w, h = map(float, f.readline().split())

        target = torch.tensor([xc, yc, w, h], dtype=torch.float32)
        return img, target

class TinyYOLO(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(32, 4)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.head(x))

dataset = TinyDataset()
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = TinyYOLO()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(30):
    total_loss = 0
    for imgs, targets in loader:
        preds = model(imgs)
        loss = loss_fn(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch}: loss={total_loss:.4f}")

torch.save(model.state_dict(), "tiny_yolo.pth")

