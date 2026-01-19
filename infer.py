import torch
from PIL import Image, ImageDraw
from train import TinyYOLO, IMG_SIZE

model = TinyYOLO()
model.load_state_dict(torch.load("tiny_yolo.pth"))
model.eval()

img = Image.open("data/images/img_1.jpg").resize((IMG_SIZE, IMG_SIZE))
tensor = torch.tensor(list(img.getdata()), dtype=torch.float32).view(IMG_SIZE, IMG_SIZE, 3)
tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0

with torch.no_grad():
    xc, yc, w, h = model(tensor)[0]

x1 = int((xc - w/2) * IMG_SIZE)
y1 = int((yc - h/2) * IMG_SIZE)
x2 = int((xc + w/2) * IMG_SIZE)
y2 = int((yc + h/2) * IMG_SIZE)

draw = ImageDraw.Draw(img)
draw.rectangle([x1, y1, x2, y2], outline="green", width=3)

img.show()

