"""Run a freshness model on images, from a PyTorch checkpoint or an ONNX file.

    python tools/infer.py --weights checkpoints/afr_mcsa_net.pt --classes fresh rotten img1.jpg img2.jpg
    python tools/infer.py --onnx afr_mcsa_net.onnx --classes fresh rotten img1.jpg
"""
import argparse

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return arr.transpose(2, 0, 1)[None]


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--model", default="afr_mcsa_net")
    ap.add_argument("--weights")
    ap.add_argument("--onnx")
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        run = lambda x: sess.run(None, {"image": x})[0]
    else:
        import torch
        from edgevision.models import build_model
        model = build_model(args.model, num_classes=len(args.classes)).eval()
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
        run = lambda x: model(torch.from_numpy(x)).detach().numpy()

    for path in args.images:
        p = softmax(run(preprocess(path, args.size)))[0]
        i = int(p.argmax())
        print(f"{path}: {args.classes[i]} ({p[i]:.1%})")


if __name__ == "__main__":
    main()
