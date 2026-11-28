#!/bin/sh
set -eu

cd "$(dirname "$0")"
base=https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78
mkdir -p model
for asset in tokenizer.json onnx/model_quantized.onnx; do
  name=${asset##*/}
  curl --fail --location --silent --show-error --retry 3 --max-time 180 "$base/$asset" -o "model/$name.part"
  mv "model/$name.part" "model/$name"
done
