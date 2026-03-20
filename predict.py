"""
predict.py — Run inference on a single image or a folder of images.

Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --folder path/to/folder/ --top_k 3
"""

import argparse
import torch
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path

# Reuse the model definition from train.py
from train import CIFAR10CNN, CLASSES, DEVICE

WEIGHTS = "outputs/best_model.pth"

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])


def load_model(weights: str = WEIGHTS):
    model = CIFAR10CNN().to(DEVICE)
    model.load_state_dict(torch.load(weights, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def predict(model, image_path: str, top_k: int = 1):
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1)[0]
    top    = probs.topk(top_k)

    results = [(CLASSES[i], p.item()) for i, p in zip(top.indices, top.values)]
    return results


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 inference")
    parser.add_argument("--image",  type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, help="Path to a folder of images")
    parser.add_argument("--top_k",  type=int, default=3, help="Top-K predictions")
    parser.add_argument("--weights", type=str, default=WEIGHTS, help="Model weights path")
    args = parser.parse_args()

    model = load_model(args.weights)

    paths = []
    if args.image:
        paths = [args.image]
    elif args.folder:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        paths = [str(p) for p in Path(args.folder).iterdir() if p.suffix.lower() in exts]
    else:
        parser.error("Provide --image or --folder")

    for path in paths:
        preds = predict(model, path, top_k=args.top_k)
        print(f"\n📷  {path}")
        for rank, (cls, prob) in enumerate(preds, 1):
            bar = "█" * int(prob * 20)
            print(f"  {rank}. {cls:<8}  {prob:.2%}  {bar}")


if __name__ == "__main__":
    main()
