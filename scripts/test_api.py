"""Send one image to the API. With no --image it sends random noise, which just proves the service works.

    python scripts/test_api.py --url http://localhost:8000
    python scripts/test_api.py --url http://localhost:8000 --image my32x32.png
"""
import argparse, io
import numpy as np, requests
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--image")
a = p.parse_args()

print("health:", requests.get(f"{a.url}/health", timeout=10).json())
if a.image:
    data = open(a.image, "rb").read()
else:
    arr = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); data = buf.getvalue()
r = requests.post(f"{a.url}/predict", files={"file": ("x.png", data, "image/png")}, timeout=30)
print(r.status_code, r.json())
