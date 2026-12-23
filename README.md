# Adversarial Attack and Defense on Image Classifiers

Fooling and defending a CIFAR-10 image classifier: white-box and black-box
attacks, adversarial training, and an API-level defence, evaluated under both
an attacker with full model access and one who only sees a deployed service.

**Core question:** how much does the defence help, and what does it cost?

## Architecture

```
  Kaggle / Colab GPU          Linux host                 Kali (WSL2)
 ┌──────────────────┐   weights   ┌────────────────┐   HTTP    ┌──────────────────┐
 │ Train ResNet-18   │ ─────────▶ │ FastAPI service │ ◀──────▶ │ Attacker scripts  │
 │ White-box attacks │            │ /predict        │  query   │ nmap, Square      │
 │ Adversarial       │            │ /health         │  budget  │ Attack, transfer  │
 │   training        │            │ rate limiting   │          │ replay            │
 └──────────────────┘            └────────────────┘          └──────────────────┘
```

- **Training and white-box attacks** ran on a Kaggle T4 GPU (no local GPU available).
- **The model is served** as a FastAPI app on the Windows host (CPU only).
- **The attacker** runs from Kali under WSL2, with no access to the model's
  weights or gradients, only the HTTP API.

## Threat model

See `docs/THREAT_MODEL.md` for the full version. Summary:

| | |
|---|---|
| Goal | Untargeted evasion: make the model output any wrong label |
| Perturbation budget | L-infinity <= 8/255 per pixel (standard, visually imperceptible) |
| White-box scenario | Full model weights and gradients |
| Black-box scenario | Only `/predict`'s label + confidence, via the network |
| Query budget | 300-1000 queries per image (varies by experiment) |
| Out of scope | Data poisoning, physical-world attacks, host OS attacks |

## Results

### 1. Model-level defence: adversarial training (white-box attacker)

| Model | Clean accuracy | FGSM | PGD-10 | PGD-50 | DeepFool (mean L2 / Linf) |
|---|---|---|---|---|---|
| Baseline ResNet-18 | 93.25% | 4.8% | 0.0% | 0.0% | 0.17 / 5.7 of 255 |
| + FGSM adversarial training | 81.65% | 51.3% | 45.1% | 44.0% | 1.00 / 47.4 of 255 |

**Cost of the defence:** -11.6 points of clean accuracy, ~1.6x training time
per epoch. **Benefit:** PGD-50 robust accuracy goes from 0% to 44%, and the
minimum perturbation DeepFool needs to flip a label grows roughly 6-8x.

Attacks use eps = 8/255 on 1,000 test images (DeepFool: 300 images). Clean
accuracy is measured on the full 10,000-image test set. No gradient masking
observed: FGSM < PGD-10 ~= PGD-50 in all cases, the order a genuinely robust
model should show.

### 2. Same question, black-box attacker (Square Attack, no gradients)

A deployed FastAPI copy of each model, attacked from Kali with a query-only
Square Attack (random square patches, keep a change only if it lowers the
true-class confidence):

| Model | Attack success rate | Mean queries per image |
|---|---|---|
| Baseline (undefended) | 80.0% (n=20) | 424 |
| + FGSM adversarial training | 20.0% (n=20) | 820 |

The defence that was trained only against gradient-based perturbations also
cut the *query-only* attacker's success rate 4x, and nearly doubled the
number of queries needed on the images that did flip. This was not
guaranteed: not every defence transfers from the white-box to the black-box
setting, so this is a meaningful, separately-tested result rather than an
assumption.

### 3. API-level defence: rate limiting

Same defended model, now with `RATE_LIMIT_PER_MIN=60` and an attacker paced
to stay under the limit:

| Scenario | Success rate | Mean queries | Time per image |
|---|---|---|---|
| Defended model, no rate limit | 20.0% (n=20, budget 1000) | 820 | ~50s |
| Defended model, rate-limited, unpaced attacker | - | - | fails: hits the retry cap and aborts |
| Defended model, rate-limited, paced attacker | 0.0% (n=5, budget 300) | 300 (budget exhausted) | ~355s (~6 min) |

Rate limiting doesn't change the model at all, it only throttles queries per
IP, but it has two effects worth separating: an attacker who doesn't account
for it gets blocked outright, and one who adapts by pacing requests is still
slowed by roughly 7x. Combined with the model-level defence, the two
together make this a much harder target than the undefended baseline.

*Caveat: this comparison uses a smaller query budget (300 vs 1000) for
practicality, so it isn't perfectly apples-to-apples with row 1. The ~7x
per-query time cost is the robust takeaway regardless of budget.*

## Pipeline / how to reproduce

1. **Train the baseline** (Kaggle/Colab, GPU):
   ```
   python models/train_baseline.py --epochs 30
   ```
2. **White-box attacks**:
   ```
   python attacks/white_box.py --weights weights/baseline.pt --n 1000
   ```
3. **Adversarial training** (the defence):
   ```
   python defenses/adv_training.py --mode fgsm --epochs 30 --out weights/adv_fgsm.pt
   python attacks/white_box.py --weights weights/adv_fgsm.pt --n 1000 --tag adv_fgsm
   ```
4. **Serve the model** (Linux host, CPU):
   ```
   MODEL_PATH=weights/baseline.pt uvicorn api.app:app --host 0.0.0.0 --port 8000
   ```
   Env vars: `RETURN_MODE` (`all`/`top1`/`label`), `RATE_LIMIT_PER_MIN`.
5. **Black-box attack from Kali**:
   ```
   python3 attacks/black_box.py query --url http://<host-ip>:8000 --n 20 --budget 1000
   ```
   Add `--sleep 1.1` to pace requests under a rate limit.

## Repo structure

```
common.py           shared model definition, data loaders
models/              Phase 1: baseline training
attacks/             Phase 2 + 4: white_box.py (gradient attacks), black_box.py (Square Attack, transfer replay)
defenses/            Phase 5: adversarial training
api/                 Phase 3: FastAPI service + Dockerfile
docs/THREAT_MODEL.md Phase 0: attacker assumptions
results/             JSON + PNG outputs from every experiment above
scripts/             Colab quickstart, API test client
```

## Limitations and honest caveats

- Black-box sample sizes (n=20, n=5) are small; success-rate estimates carry
  roughly +/-15-18% sampling noise at n=20. The *direction* of each effect
  (defence helps, rate limiting slows attackers) is clear; the exact
  percentages would tighten with more images.
- The rate-limiting comparison uses a smaller query budget for practicality
  (see caveat above).
- Preprocessing-based defences (JPEG compression, blur) and an adaptive
  attacker that accounts for them were planned but not run in this version;
  the literature (Athalye et al., "Obfuscated Gradients") suggests such
  defences often look effective against standard attacks while failing
  against an attacker who knows about them. Adversarial training was
  prioritised instead, since it's the defence with the strongest evidence of
  actually working.
- This project only tests untargeted, L-infinity-bounded evasion attacks.
  Data poisoning, targeted attacks, and physical-world perturbations are out
  of scope (see threat model).

## Framework mapping

- **MITRE ATLAS**: AML.T0043 (Craft Adversarial Data), AML.T0015 (Evade ML
  Model), AML.T0040 (ML Model Inference API Access, for the black-box/Kali
  phase).
- **OWASP Machine Learning Security Top 10**: ML01 (Input Manipulation
  Attack).

## Safety note

All attacks target models and a service built and run by me for this
project. No real-world systems, third-party services, or production models
were attacked.