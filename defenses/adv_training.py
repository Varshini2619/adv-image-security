"""Phase 5: adversarial training (the defence that actually works).

mode "fgsm": fast adversarial training (FGSM + random start, Wong et al. 2020). ~2x cost of normal training.
mode "pgd" : PGD-k adversarial training (Madry et al. 2018). ~(k+1)x cost, usually the stronger baseline.

Kaggle/Colab:  python defenses/adv_training.py --mode fgsm --epochs 30 --out weights/adv_fgsm.pt
Smoke test:    python defenses/adv_training.py --epochs 1 --smoke
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn, torch.nn.functional as F
from common import make_model, get_loaders, get_device, accuracy


def input_grad(model, x_adv, y, scaler):
    """Gradient of the loss w.r.t. the input. Loss scaling avoids fp16 underflow (only the sign is used)."""
    x_adv.requires_grad_(True)
    with torch.autocast(device_type=x_adv.device.type, enabled=x_adv.device.type == "cuda"):
        loss = F.cross_entropy(model(x_adv), y)
    g, = torch.autograd.grad(scaler.scale(loss), x_adv)
    return g.detach()


def craft(model, x, y, eps, alpha, steps, scaler):
    """Random start + `steps` signed-gradient steps, projected into the eps-ball and the [0,1] pixel range."""
    delta = (torch.rand_like(x) * 2 - 1) * eps
    x_adv = (x + delta).clamp(0, 1)
    for _ in range(steps):
        g = input_grad(model, x_adv.clone(), y, scaler)
        x_adv = x_adv + alpha * g.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def robust_acc(model, x, y, eps, scaler, steps=10):
    """PGD-k accuracy on a fixed batch, used only to monitor training."""
    model.eval()
    xa = craft(model, x, y, eps, 2.5 * eps / steps, steps, scaler)
    with torch.no_grad():
        return (model(xa).argmax(1) == y).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fgsm", "pgd"], default="fgsm")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--eps", type=float, default=8 / 255)
    p.add_argument("--pgd_steps", type=int, default=7)
    p.add_argument("--out", default="weights/adv_fgsm.pt")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    dev = get_device()
    print("device:", dev, "| mode:", a.mode)
    train_loader, test_loader = get_loaders(a.batch)
    model = make_model().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    nb = 5 if a.smoke else len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    if a.mode == "fgsm":
        steps, alpha = 1, 1.25 * a.eps        # Wong et al.: step size 1.25*eps
    else:
        steps, alpha = a.pgd_steps, 2.5 * a.eps / a.pgd_steps

    xm, ym = next(iter(test_loader))           # fixed monitor batch
    xm, ym = xm[:500].to(dev), ym[:500].to(dev)

    for ep in range(a.epochs):
        t0 = time.time()
        for i, (x, y) in enumerate(train_loader):
            if i >= nb:
                break
            x, y = x.to(dev), y.to(dev)
            model.train()
            x_adv = craft(model, x, y, a.eps, alpha, steps, scaler)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(x_adv), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        clean = accuracy(model, test_loader, dev, max_batches=2 if a.smoke else None)
        msg = f"epoch {ep+1}/{a.epochs}  loss {loss.item():.3f}  clean {clean:.4f}"
        if (ep + 1) % 3 == 0 or ep == a.epochs - 1:
            msg += f"  PGD-10 (500 imgs) {robust_acc(model, xm, ym, a.eps, scaler):.4f}"
        print(msg + f"  ({time.time()-t0:.0f}s)")
        # Watch for catastrophic overfitting (FGSM-AT): PGD accuracy suddenly falling to ~0 while clean stays high.

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()