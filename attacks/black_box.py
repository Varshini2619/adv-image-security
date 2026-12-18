"""Phase 4: black-box attacks against the deployed API, run from Kali.

The attacker never sees the model or its gradients, only what /predict returns.
Two attacks:

  query   - Square Attack (Andriushchenko et al. 2020): random square patches,
            keep a change only if it increases the loss, no gradients needed.
            Needs RETURN_MODE=all or top1 (uses the confidence score).
  surrogate - score a transfer attack: adversarial images crafted elsewhere
              (e.g. on Kaggle, against your own copy of the model) are replayed
              against the live API to see how many still fool it.

Install first (inside the Kali venv):
    pip install requests numpy pillow

Usage:
    python3 attacks/black_box.py query --url http://localhost:8000 --n 200 --budget 2000
    python3 attacks/black_box.py surrogate --url http://localhost:8000 --dir adv_images/
"""
import argparse, io, json, os, sys, time
import numpy as np
import requests

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def to_png_bytes(x_uint8):
    """x_uint8: HxWx3 uint8 array -> PNG bytes (lossless, so small perturbations survive)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(x_uint8).save(buf, format="PNG")
    return buf.getvalue()


def query(url, x_uint8, timeout=10):
    """One API call. Returns (label_str, confidence_or_None). Raises for HTTP errors other than 429."""
    r = requests.post(f"{url}/predict", files={"file": ("x.png", to_png_bytes(x_uint8), "image/png")}, timeout=timeout)
    if r.status_code == 429:
        return "RATE_LIMITED", None
    r.raise_for_status()
    d = r.json()
    return d["label"], d.get("confidence")


def true_label_confidence(url, x_uint8, true_label, retries=5):
    """Query and, if rate-limited, back off and retry. Returns confidence in the TRUE class
    (approximated from the returned top-1 confidence: exact only when the prediction is correct)."""
    for attempt in range(retries):
        label, conf = query(url, x_uint8)
        if label == "RATE_LIMITED":
            time.sleep(2 ** attempt)
            continue
        return label, conf
    raise RuntimeError("rate-limited too many times; raise --sleep or lower --budget")


def square_attack(url, x0, true_label, eps=8 / 255, budget=2000, sleep=0.0, log_every=50):
    """Minimal untargeted Square Attack in L-inf. x0: HxWx3 float32 in [0,1].
    Score we try to DECREASE: confidence in the true class (push the model away from it).
    A query only needs the returned confidence, which RETURN_MODE=top1 or all both provide."""
    h, w, c = x0.shape
    x_adv = x0.copy()
    # init with full-height stripes at +-eps (a cheap, often-effective starting point)
    stripe = np.random.choice([-1, 1], size=(1, w, c)).astype(np.float32) * eps
    x_adv = np.clip(x0 + stripe, 0, 1)

    def uint8(a):
        return (a * 255).round().astype(np.uint8)

    label, best_score = true_label_confidence(url, uint8(x_adv), true_label)
    if label != true_label:
        return x_adv, 1, True, label  # already flipped by the init
    queries = 1
    p = 0.2  # initial fraction of image area per square; shrinks over the budget

    for i in range(budget - 1):
        frac = max(p * (1 - i / budget), 0.01)
        side = max(1, int(round((frac * h * w) ** 0.5)))
        r0 = np.random.randint(0, h - side + 1)
        c0 = np.random.randint(0, w - side + 1)
        delta = np.random.choice([-1, 1]) * eps
        trial = x_adv.copy()
        trial[r0:r0 + side, c0:c0 + side, :] = np.clip(x0[r0:r0 + side, c0:c0 + side, :] + delta, 0, 1)
        trial = np.clip(trial, x0 - eps, x0 + eps)

        if sleep:
            time.sleep(sleep)
        label, score = true_label_confidence(url, uint8(trial), true_label)
        queries += 1
        if label != true_label:
            return trial, queries, True, label
        if score is not None and score < best_score:
            x_adv, best_score = trial, score
        if queries % log_every == 0:
            print(f"    query {queries}/{budget}  best true-class confidence {best_score}")
    return x_adv, queries, False, true_label


def load_cifar10_test(data_dir):
    """Load the CIFAR-10 python-pickle test batch directly (no torch/torchvision needed).
    Downloads+extracts the official tarball the first time, into data_dir."""
    import pickle, tarfile, urllib.request
    os.makedirs(data_dir, exist_ok=True)
    batch_dir = os.path.join(data_dir, "cifar-10-batches-py")
    test_file = os.path.join(batch_dir, "test_batch")
    if not os.path.exists(test_file):
        url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        tgz = os.path.join(data_dir, "cifar-10-python.tar.gz")
        print("Downloading CIFAR-10 test set (~170MB, one-time)...")
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(data_dir)
    with open(test_file, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    imgs = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC uint8
    labels = d[b"labels"]
    return imgs, labels


def cmd_query(a):
    imgs, labels = load_cifar10_test(a.data)

    results, total_q, flips = [], 0, 0
    for i in range(a.n):
        x0 = (imgs[i].astype(np.float32)) / 255.0
        y = labels[i]
        true_label = CLASSES[y]
        t0 = time.time()
        _, q, flipped, final_label = square_attack(a.url, x0, true_label, eps=a.eps, budget=a.budget, sleep=a.sleep)
        total_q += q
        flips += int(flipped)
        results.append({"i": i, "true": true_label, "final": final_label, "flipped": flipped, "queries": q})
        print(f"[{i+1}/{a.n}] true={true_label:5s} -> {final_label:5s}  flipped={flipped}  "
              f"queries={q}  ({time.time()-t0:.1f}s)")

    summary = {"n": a.n, "eps": a.eps, "budget": a.budget,
               "attack_success_rate": flips / a.n, "mean_queries": total_q / a.n, "results": results}
    os.makedirs("results", exist_ok=True)
    with open("results/blackbox_query.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSuccess rate: {summary['attack_success_rate']:.2%}   "
          f"Mean queries per image: {summary['mean_queries']:.0f}")
    print("saved results/blackbox_query.json")


def cmd_surrogate(a):
    """Replay pre-generated adversarial PNGs (named like 3_cat_to_dog.png) against the live API."""
    files = sorted(f for f in os.listdir(a.dir) if f.lower().endswith(".png"))
    if not files:
        print(f"No .png files found in {a.dir}"); return
    flips, results = 0, []
    for fn in files:
        true_label = fn.split("_")[1] if "_" in fn else "unknown"
        from PIL import Image
        img = np.array(Image.open(os.path.join(a.dir, fn)).convert("RGB"))
        label, conf = query(a.url, img)
        flipped = label != true_label
        flips += int(flipped)
        results.append({"file": fn, "true": true_label, "predicted": label, "confidence": conf, "flipped": flipped})
        print(f"{fn:30s} true={true_label:6s} api_predicted={label:6s} flipped={flipped}")
    summary = {"n": len(files), "transfer_success_rate": flips / len(files), "results": results}
    os.makedirs("results", exist_ok=True)
    with open("results/blackbox_transfer.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nTransfer success rate: {summary['transfer_success_rate']:.2%}")
    print("saved results/blackbox_transfer.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pq = sub.add_parser("query", help="Square Attack: query-only black-box attack")
    pq.add_argument("--url", default="http://localhost:8000")
    pq.add_argument("--n", type=int, default=50, help="number of test images to attack")
    pq.add_argument("--budget", type=int, default=2000, help="max queries per image")
    pq.add_argument("--eps", type=float, default=8 / 255)
    pq.add_argument("--sleep", type=float, default=0.0, help="seconds between queries (vs. rate limiting)")
    pq.add_argument("--data", default="data")

    ps = sub.add_parser("surrogate", help="replay transfer-attack images against the live API")
    ps.add_argument("--url", default="http://localhost:8000")
    ps.add_argument("--dir", required=True, help="folder of adversarial PNGs")

    a = p.parse_args()
    (cmd_query if a.cmd == "query" else cmd_surrogate)(a)


if __name__ == "__main__":
    main()