import torch
from train import TinyYOLO, TinyDataset

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    return inter / (area1 + area2 - inter + 1e-6)

model = TinyYOLO()
model.load_state_dict(torch.load("tiny_yolo.pth"))
model.eval()

dataset = TinyDataset()
ious = []

for img, target in dataset:
    pred = model(img.unsqueeze(0))[0]
    px, py, pw, ph = pred
    tx, ty, tw, th = target

    pred_box = [
        px - pw/2, py - ph/2,
        px + pw/2, py + ph/2
    ]
    gt_box = [
        tx - tw/2, ty - th/2,
        tx + tw/2, ty + th/2
    ]

    ious.append(iou(pred_box, gt_box))

print("Mean IoU:", sum(ious)/len(ious))

