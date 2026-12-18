# Phase 3: serving the model

## Install (CPU only, laptop)
```
python -m venv venv
# Windows Git Bash: source venv/Scripts/activate      Linux/WSL: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r api/requirements.txt
```

## Run (from the repo root; weights/baseline.pt must exist)
```
MODEL_PATH=weights/baseline.pt uvicorn api.app:app --host 0.0.0.0 --port 8000
```
Windows cmd: `set MODEL_PATH=weights/baseline.pt` then `uvicorn api.app:app --host 0.0.0.0 --port 8000`.

## Test
```
python scripts/test_api.py --url http://localhost:8000
curl http://localhost:8000/health
```
Interactive docs: http://localhost:8000/docs

## Docker (optional)
```
docker build -t cifar-api -f api/Dockerfile .
docker run -p 8000:8000 -v "$(pwd)/weights:/app/weights:ro" -e MODEL_PATH=weights/adv_fgsm.pt cifar-api
```

## Knobs for later experiments
- `RETURN_MODE=all|top1|label`: how much the attacker learns per query
- `RATE_LIMIT_PER_MIN=60`: per-IP limit (a defence against query-based attacks)
- `MODEL_PATH=weights/adv_fgsm.pt`: serve the defended model
