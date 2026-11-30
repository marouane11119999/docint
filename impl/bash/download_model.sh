#!/bin/bash

model_id="$1"
local_dir="${2:-./models/$(basename "$model_id")}"

if [ -z "$model_id" ]; then
  echo "Usage: $0 <huggingface_model_id> [local_dir]"
  exit 1
fi

hf download "$model_id" --local-dir "$local_dir"