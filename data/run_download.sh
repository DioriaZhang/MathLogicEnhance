#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com

echo "Start downloading NuminaMath-CoT..."
huggingface-cli download --repo-type dataset AI-MO/NuminaMath-CoT --local-dir data/raw/NuminaMath-CoT --resume-download

echo "Start downloading DPO data..."
huggingface-cli download --repo-type dataset argilla/distilabel-math-preference-dpo --local-dir data/raw/distilabel-math-preference-dpo --resume-download

echo "All downloads finished!"
