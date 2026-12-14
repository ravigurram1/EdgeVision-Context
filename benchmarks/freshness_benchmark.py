"""Benchmark AFR-MCSA-Net against VGG-11 and AlexNet on a fruit-freshness
image dataset laid out as ImageFolder:

    data/train/<class>/*.jpg     data/test/<class>/*.jpg

(e.g. the public "Fruits fresh and rotten for classification" dataset).

For each model it trains for --epochs, then reports test accuracy, macro F1,
parameter count, model size and mean CPU latency per image, and writes
benchmarks/freshness_results.csv.

    python benchmarks/freshness_benchmark.py --data data --epochs 15
    python benchmarks/freshness_benchmark.py --synthetic --epochs 1   # smoke test, no data
"""
import argparse
import csv
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from edgevision.models import build_model


def loaders(args):
    if args.synthetic:
        g = torch.Generator().manual_seed(0)
        x = torch.rand(64, 3, args.size, args.size, generator=g)
        y = torch.randint(0, 2, (64,), generator=g)
        ds = TensorDataset(x, y)
        return DataLoader(ds, batch_size=16, shuffle=True), DataLoader(ds, batch_size=16), 2
    from torchvision import datasets, transforms  # optional dependency
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr = transforms.Compose([transforms.RandomResizedCrop(args.size), transforms.RandomHorizontalFlip(),
                             transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
    te = transforms.Compose([transforms.Resize(int(args.size * 1.14)), transforms.CenterCrop(args.size),
                             transforms.ToTensor(), norm])
    train = datasets.ImageFolder(os.path.join(args.data, "train"), tr)
    test = datasets.ImageFolder(os.path.join(args.data, "test"), te)
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train, batch_size=args.batch, shuffle=True, **kw),
            DataLoader(test, batch_size=args.batch, **kw), len(train.classes))


def macro_f1(pred, true, k):
    f1s = []
    for c in range(k):
        tp = ((pred == c) & (true == c)).sum().item()
        fp = ((pred == c) & (true != c)).sum().item()
        fn = ((pred != c) & (true == c)).sum().item()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return sum(f1s) / k


@torch.no_grad()
def evaluate(model, loader, k, device):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        trues.append(y)
    p, t = torch.cat(preds), torch.cat(trues)
    return (p == t).float().mean().item(), macro_f1(p, t, k)


@torch.no_grad()
def cpu_latency_ms(model, size, runs=30):
    model = model.cpu().eval()
    x = torch.rand(1, 3, size, size)
    for _ in range(5):
        model(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    return (time.perf_counter() - t0) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--models", nargs="+", default=["afr_mcsa_net", "vgg11_bn", "alexnet"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-dir", default="checkpoints")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    train_loader, test_loader, k = loaders(args)
    os.makedirs(args.save_dir, exist_ok=True)

    rows = []
    for name in args.models:
        model = build_model(name, num_classes=k).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        for epoch in range(args.epochs):
            model.train()
            for x, y in train_loader:
                opt.zero_grad()
                loss_fn(model(x.to(device)), y.to(device)).backward()
                opt.step()
            sched.step()
            acc, f1 = evaluate(model, test_loader, k, device)
            print(f"{name} epoch {epoch + 1}/{args.epochs}: acc={acc:.4f} f1={f1:.4f}")
        ckpt = os.path.join(args.save_dir, f"{name}.pt")
        torch.save(model.state_dict(), ckpt)
        params = sum(p.numel() for p in model.parameters())
        rows.append({
            "model": name, "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
            "params_M": round(params / 1e6, 3), "size_MB": round(os.path.getsize(ckpt) / 2 ** 20, 2),
            "cpu_latency_ms": round(cpu_latency_ms(model, args.size), 2),
        })
        print(rows[-1])

    out = os.path.join(os.path.dirname(__file__), "freshness_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
