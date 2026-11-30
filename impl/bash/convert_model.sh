#!/bin/bash

model="$1"
quantization="$2"
output_dir="${3:-ov_model}"

if [ -z "$model" ] || [ -z "$quantization" ]; then
  echo "Usage: $0 <model_id_or_path> <int4|int8|fp16|fp32> [output_dir]"
  exit 1
fi

optimum-cli export openvino \
  --model "$model" \
  --weight-format "$quantization" \
  "$output_dir"