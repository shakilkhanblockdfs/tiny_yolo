import os, random
from PIL import Image, ImageDraw

NUM_IMAGES =  100
IMG_SIZE = 416

os.makedirs("data/images", exist_ok=True)
os.makedirs("data/labels", exist_ok=True)

for i in range(NUM_IMAGES):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), "white")
    draw = ImageDraw.Draw(img)

    # Random rectangle (object)
    x1 = random.randint(50, 200)
    y1 = random.randint(50, 200)
    w = random.randint(60, 120)
    h = random.randint(60, 120)

    x2 = x1 + w
    y2 = y1 + h

    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

    # YOLO format (normalized)
    xc = (x1 + x2) / 2 / IMG_SIZE
    yc = (y1 + y2) / 2 / IMG_SIZE
    wn = w / IMG_SIZE
    hn = h / IMG_SIZE

    img.save(f"data/images/img_{i}.jpg")

    with open(f"data/labels/img_{i}.txt", "w") as f:
        f.write(f"0 {xc} {yc} {wn} {hn}\n")

print("Dataset generated.")

