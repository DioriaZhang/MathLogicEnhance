# MathLogicEnhance: Qwen2.5 Mathematical Reasoning Alignment

This project enhances the mathematical reasoning capabilities of **Qwen2.5-7B-Instruct** using Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO).

## 📂 Datasets

We utilized the following datasets for training:

* **SFT Stage**: [NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) (Subset of 5k samples)
* **DPO Stage**: [Distilabel Math Preference DPO](https://huggingface.co/datasets/argilla/distilabel-math-preference-dpo)

## 🚀 Fine-tuning Strategy

The training process is implemented using **LLaMA-Factory**.

### Stage 1: SFT (Supervised Fine-Tuning)

* **LoRA Rank**: 16
* **Learning Rate**: 1e-4
* **Epochs**: 3
* **Script**: `scripts/run_sft.sh`

### Stage 2: DPO (Direct Preference Optimization)

* **Base**: SFT Model Checkpoint
* **Learning Rate**: 5e-6
* **Beta**: 0.1
* **Script**: `scripts/run_dpo.sh`

## 📊 Evaluation Results

### Quantitative Analysis (NuminaMath Held-out)

The DPO stage significantly improved logic consistency and format compliance.

![Numina Evaluation](./assets/Quantitative_Analysis_Numina_Heldout.png)

| Model | Accuracy (Held-out) |
|-------|---------------------|
| Base Model | 24.0% |
| SFT Model | 40.0% |
| **SFT+DPO Model** | **42.0%** |

## 🛠️ Requirements

* Python 3.10
* PyTorch (CUDA 12.1)
* LLaMA-Factory