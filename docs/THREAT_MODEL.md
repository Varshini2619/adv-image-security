# Threat Model

## System under attack
CIFAR-10 image classifier (ResNet-18), served as a REST API (`api/app.py`,
`POST /predict`, `GET /health`) on a Linux host. Two versions of the model
are evaluated: an undefended baseline and one hardened with FGSM
adversarial training (`weights/adv_fgsm.pt`).

## Attacker

| Question | Answer |
|---|---|
| Goal | Untargeted evasion: make the model output any wrong label, while the image looks unchanged to a human |
| Knowledge, Scenario A (white-box) | Full model weights and gradients (`attacks/white_box.py`) |
| Knowledge, Scenario B (black-box) | API only: submit an image, receive a label and confidence (`attacks/black_box.py`) |
| Capability | Change each pixel by at most epsilon = 8/255 (L-infinity norm). No other changes to the image. DeepFool is the one exception: it has no fixed epsilon and instead reports the minimum perturbation it finds. |
| Query budget (black-box) | 1000 queries per image for the main runs; 300 queries per image for the rate-limited comparison (see README for why) |
| Network access (black-box) | Local network only: the attacker (Kali, WSL2) reaches the API over HTTP at the host's LAN/loopback address. No authentication is modelled; `/predict` is open. |
| Adaptive? | The black-box attacker's retry/backoff logic adapts to HTTP 429 responses from the rate limiter (Phase 6). A fully adaptive attacker that also defeats a preprocessing defence (e.g. via BPDA) was considered but not implemented in this version; see README limitations. |

## Defender

| Question | Answer |
|---|---|
| Model-level defence | FGSM adversarial training (random start, step 1.25*eps), `defenses/adv_training.py` |
| API-level defence | Per-IP rate limiting (`RATE_LIMIT_PER_MIN` env var), implemented as a sliding 60-second window in `api/app.py` |
| What the API reveals | Configurable via `RETURN_MODE`: `all` (full probability vector), `top1` (label + confidence, the default used in these experiments), or `label` (label only, the hardest case for a black-box attacker) |
| Not implemented | Input preprocessing (JPEG compression, Gaussian smoothing) and an adaptive attack against it; authentication/API keys; anomaly detection on query patterns |

## Out of scope
Data poisoning, model stealing/extraction beyond a simple transfer-attack
replay, physical-world attacks (printed/photographed perturbations), attacks
on the host operating system or network infrastructure itself.

## Metrics
- Clean accuracy (on unperturbed images)
- Robust accuracy under each white-box attack (FGSM, PGD-10, PGD-50)
- Minimum perturbation size needed (DeepFool: mean L2 and L-infinity)
- Attack success rate (black-box)
- Mean queries needed per successful image (black-box)
- Defence cost: clean accuracy lost, training time multiplier, wall-clock
  time multiplier imposed on the attacker (rate limiting)

## Framework mapping
- **MITRE ATLAS**:
  - AML.T0043 (Craft Adversarial Data) — both white-box and black-box attack generation
  - AML.T0015 (Evade ML Model) — the overall attacker goal
  - AML.T0040 (ML Model Inference API Access) — the black-box/Kali phase, which only has API access
- **OWASP Machine Learning Security Top 10**: ML01 (Input Manipulation
  Attack) is the primary category; ML05 (Model Theft) is adjacent but out of
  scope here since no model extraction was attempted beyond transfer-attack
  replay.

## Results
See the main `README.md` for the full results tables (white-box, black-box,
rate-limited). In summary: adversarial training cuts white-box PGD-50
success from 100% to 56% (44% robust accuracy) at a cost of 11.6 points of
clean accuracy, and this defence also reduces black-box Square Attack
success from 80% to 20%. Rate limiting (60 requests/minute) does not change
model accuracy at all, but forces a roughly 7x increase in wall-clock attack
time and breaks an attacker that doesn't account for it.