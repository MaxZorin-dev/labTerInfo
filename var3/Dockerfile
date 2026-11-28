FROM python:3.12.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY model/tokenizer.json model/model_quantized.onnx ./model/
COPY rag.py eval.json ./
COPY documents/ ./documents/
ENTRYPOINT ["python", "rag.py"]
CMD ["eval"]
