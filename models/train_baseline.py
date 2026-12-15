"""Phase 1: train the target ResNet-18 on CIFAR-10.

Colab (GPU):  python models/train_baseline.py --epochs 30
Laptop smoke test: python models/train_baseline.py --epochs 1 --smoke
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn
from common import make_model, get_loaders, get_device, accuracy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--out", default="weights/baseline.pt")
    p.add_argument("--smoke", action="store_true", help="use a few batches only")
    a = p.parse_args()

    dev = get_device()
    print("device:", dev)
    train_loader, test_loader = get_loaders(a.batch)
    model = make_model().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    steps = a.epochs * (5 if a.smoke else len(train_loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        for i, (x, y) in enumerate(train_loader):
            if a.smoke and i >= 5:
                break
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = accuracy(model, test_loader, dev, max_batches=2 if a.smoke else None)
        print(f"epoch {ep+1}/{a.epochs}  loss {loss.item():.3f}  "
              f"test acc {acc:.4f}  ({time.time()-t0:.0f}s)")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
