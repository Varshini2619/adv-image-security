"""Phase 2: white-box attacks (FGSM, PGD, DeepFool) on the baseline model.

Usage: python attacks/white_box.py --weights weights/baseline.pt --n 1000
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torchattacks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import make_model, get_loaders, get_device, CLASSES


def first_n(loader, n):
    xs, ys, got = [], [], 0
    for x, y in loader:
        xs.append(x); ys.append(y); got += len(y)
        if got >= n:
            break
    return torch.cat(xs)[:n], torch.cat(ys)[:n]


@torch.no_grad()
def acc(model, x, y, bs=250):
    model.eval()
    ok = 0
    for i in range(0, len(x), bs):
        ok += (model(x[i:i+bs]).argmax(1) == y[i:i+bs]).sum().item()
    return ok / len(x)


def run_attack(atk, x, y, bs=100):
    out = []
    for i in range(0, len(x), bs):
        out.append(atk(x[i:i+bs], y[i:i+bs]).detach())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/baseline.pt")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--n_deepfool", type=int, default=300, help="DeepFool is slow")
    p.add_argument("--eps", type=float, default=8 / 255)
    p.add_argument("--tag", default="", help="suffix for output files, e.g. adv_fgsm")
    a = p.parse_args()

    dev = get_device()
    model = make_model().to(dev)
    model.load_state_dict(torch.load(a.weights, map_location=dev))
    model.eval()

    _, test_loader = get_loaders(256)
    x, y = first_n(test_loader, a.n)
    x, y = x.to(dev), y.to(dev)

    results = {"eps": a.eps, "n": a.n, "clean": acc(model, x, y)}
    print("clean accuracy:", results["clean"])

    attacks = {
        "FGSM": torchattacks.FGSM(model, eps=a.eps),
        "PGD-10": torchattacks.PGD(model, eps=a.eps, alpha=2 / 255, steps=10, random_start=True),
        "PGD-50": torchattacks.PGD(model, eps=a.eps, alpha=1 / 255, steps=50, random_start=True),
    }
    adv_store = {}
    for name, atk in attacks.items():
        adv = run_attack(atk, x, y)
        adv_store[name] = adv
        linf = (adv - x).abs().amax(dim=(1, 2, 3)).max().item()
        results[name] = {"robust_acc": acc(model, adv, y), "max_linf": linf}
        print(f"{name}: robust accuracy {results[name]['robust_acc']:.4f}  (max Linf {linf*255:.1f}/255)")

    # DeepFool: minimum-perturbation attack, so report perturbation size instead of a fixed eps
    nd = min(a.n_deepfool, a.n)
    df = torchattacks.DeepFool(model, steps=50, overshoot=0.02)
    adv_df = run_attack(df, x[:nd], y[:nd], bs=50)
    l2 = (adv_df - x[:nd]).flatten(1).norm(dim=1).mean().item()
    linf = (adv_df - x[:nd]).abs().amax(dim=(1, 2, 3)).mean().item()
    results["DeepFool"] = {"n": nd, "robust_acc": acc(model, adv_df, y[:nd]),
                           "mean_l2": l2, "mean_linf": linf}
    print(f"DeepFool: robust accuracy {results['DeepFool']['robust_acc']:.4f}  "
          f"mean L2 {l2:.3f}  mean Linf {linf*255:.2f}/255")

    os.makedirs("results", exist_ok=True)
    sfx = f"_{a.tag}" if a.tag else ""
    with open(f"results/whitebox{sfx}.json", "w") as f:
        json.dump(results, f, indent=2)

    # Figure: original / adversarial / amplified difference for correctly-classified images
    adv = adv_store["PGD-10"]
    with torch.no_grad():
        p0, p1 = model(x).argmax(1), model(adv).argmax(1)
    idx = ((p0 == y) & (p1 != y)).nonzero().flatten()[:6].tolist()
    if idx:
        fig, ax = plt.subplots(3, len(idx), figsize=(2.2 * len(idx), 6.6))
        ax = ax.reshape(3, -1)
        for j, i in enumerate(idx):
            diff = (adv[i] - x[i]).cpu()
            ax[0, j].imshow(x[i].cpu().permute(1, 2, 0)); ax[0, j].set_title(CLASSES[p0[i]], fontsize=9)
            ax[1, j].imshow(adv[i].cpu().permute(1, 2, 0)); ax[1, j].set_title(CLASSES[p1[i]], fontsize=9, color="red")
            ax[2, j].imshow((diff / (2 * a.eps) + 0.5).clamp(0, 1).permute(1, 2, 0))
            for r in range(3):
                ax[r, j].axis("off")
        ax[0, 0].text(-0.1, 0.5, "original", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
        ax[1, 0].text(-0.1, 0.5, "PGD-10", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
        ax[2, 0].text(-0.1, 0.5, "difference", transform=ax[2, 0].transAxes, rotation=90, va="center", ha="right")
        plt.tight_layout()
        plt.savefig(f"results/examples{sfx}.png", dpi=150)
        print(f"saved results/examples{sfx}.png")


if __name__ == "__main__":
    main()