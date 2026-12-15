#!/usr/bin/env bash
# Run inside a Colab/Kaggle cell with:  !bash scripts/colab_quickstart.sh
set -e
nvidia-smi || echo "No GPU: Runtime > Change runtime type > T4 GPU"
pip install -q torchattacks matplotlib pandas
python models/train_baseline.py --epochs 30
python attacks/white_box.py --weights weights/baseline.pt --n 1000
