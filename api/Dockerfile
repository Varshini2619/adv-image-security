FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY common.py .
COPY api/ api/
# weights are mounted at run time, not baked into the image
ENV MODEL_PATH=weights/baseline.pt RETURN_MODE=top1 RATE_LIMIT_PER_MIN=0
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
