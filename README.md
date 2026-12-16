# Adversarial Attack and Defense on Image Classifiers

Fooling and defending a CIFAR-10 image classifier: white-box and black-box attacks,
adversarial training, and an honest evaluation of what the defence costs.

> Status: Phase 0, 1 and 2 code ready. Results table below is filled in as phases finish.

## Pipeline
1. Train ResNet-18 target model (Colab GPU)
2. White-box attacks: FGSM, PGD, DeepFool
3. Serve model as a FastAPI service (Linux)
4. Black-box attacks from Kali (query-based and transfer)
5. Defences: adversarial training, preprocessing, rate limiting
6. Evaluation including an adaptive attacker
7. Write-up

## Quick start (Colab)
```
!git clone https://github.com/<you>/adv-image-security
%cd adv-image-security
!bash scripts/colab_quickstart.sh
```

## Results (to fill in)
| Model | Clean acc | FGSM | PGD-10 | PGD-50 | DeepFool |
|---|---|---|---|---|---|
| Baseline | 93.25% | 4.8% | 0.0% | 0.0% | 5.0% (mean L2 0.17) |
Attacks use eps = 8/255 on the first 1,000 test images (DeepFool: 300 images). Clean accuracy is from the full 10,000-image test set.
| Adv. trained | | | | | |

See `docs/THREAT_MODEL.md` for the attacker assumptions.

## Safety
Everything is run against my own model with research data. No real systems are attacked.
