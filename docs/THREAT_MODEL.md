# Threat Model (fill in and keep updated)

## System under attack
CIFAR-10 image classifier (ResNet-18), later served as a REST API.

## Attacker
| Question | Answer |
|---|---|
| Goal | Make the model output a wrong label (untargeted evasion) while the image looks unchanged to a human |
| Knowledge, Scenario A (white-box) | Full model weights and gradients |
| Knowledge, Scenario B (black-box) | API only: input image, output label and confidence |
| Capability | Change each pixel by at most epsilon = 8/255 (L-infinity). No other changes |
| Query budget (black-box) | TODO: decide, for example 1,000 and 10,000 queries per image |
| Adaptive? | Phase 6 assumes the attacker knows the defence |

## Out of scope
Data poisoning, model stealing beyond a surrogate, physical-world attacks, attacks on the host OS.

## Metrics
- Clean accuracy
- Robust accuracy (under each attack)
- Attack success rate
- Queries needed (black-box)
- Defence cost: clean accuracy lost, training time, inference time

## Framework mapping (fill in as you go)
- MITRE ATLAS: TODO (look up "Craft Adversarial Data" and "Evade ML Model")
- OWASP ML Security Top 10: ML01 Input Manipulation Attack
