import re
import torch
import gc
import matplotlib.pyplot as plt
from datasets import load_dataset
from llamafactory.chat import ChatModel
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 调试模式：设为 20 先跑通流程；想跑全量请改为 None
DEBUG_LIMIT = 20  
# DEBUG_LIMIT = None 

# 2. 模型列表
MODELS_TO_EVAL = [
    {
        "name": "Base Model",
        "path": "Qwen/Qwen2.5-7B-Instruct",
        "adapter": None 
    },
    {
        "name": "SFT Model",
        "path": "Qwen/Qwen2.5-7B-Instruct",
        "adapter": "saves/Qwen2.5-7B/lora/sft_numina_v1/checkpoint-237"
    },
    {
        "name": "SFT+DPO Model",
        "path": "Qwen/Qwen2.5-7B-Instruct",
        "adapter": "saves/Qwen2.5-7B/lora/dpo_numina_v1"
    }
]
# ===========================================

def clean_memory():
    """强制清理显存"""
    gc.collect()
    torch.cuda.empty_cache()
    print("[INFO] Memory cleaned.")

def extract_answer(text):
    """提取答案数字"""
    text = text.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', text)]
    if not pred:
        return float('inf')
    return float(pred[-1])

def extract_ground_truth(text):
    """提取标准答案数字"""
    text = text.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', text.split('####')[-1])]
    if not pred:
        return float('nan')
    return float(pred[-1])

def evaluate_single_model(config, dataset):
    print(f"\n[START] Loading model: {config['name']} ...")
    
    args = dict(
        model_name_or_path=config["path"],
        template="qwen",
        finetuning_type="lora",
        flash_attn="auto",
    )
    if config["adapter"]:
        args["adapter_name_or_path"] = config["adapter"]

    chat_model = ChatModel(args=args)
    
    correct_count = 0
    total_count = 0
    
    print(f"[RUNNING] Evaluating {config['name']} on GSM8K (Limit: {DEBUG_LIMIT if DEBUG_LIMIT else 'ALL'})...")
    
    for data in tqdm(dataset, desc=config['name']):
        question = data['question']
        ground_truth = extract_ground_truth(data['answer'])

        messages = [{"role": "user", "content": question + "\nLet's think step by step."}]
        
        response_text = ""
        try:
            # === 关键修改区域 START ===
            # 最新版 LLaMA-Factory stream_chat 直接返回字符串 chunk
            response_chunks = chat_model.stream_chat(messages)
            for chunk in response_chunks:
                if isinstance(chunk, str):
                    response_text += chunk
                elif hasattr(chunk, 'content'):
                    response_text += chunk.content
                else:
                    response_text += str(chunk)
            # === 关键修改区域 END ===
        except Exception as e:
            print(f"[ERROR] {e}")
            continue

        pred_num = extract_answer(response_text)
        
        if abs(pred_num - ground_truth) < 1e-4:
            correct_count += 1
        
        total_count += 1

    if total_count == 0:
        return 0.0

    accuracy = correct_count / total_count * 100
    
    print("="*40)
    print(f"评测模型: {config['name']}")
    print(f"总样本数: {total_count}")
    print(f"正确数量: {correct_count}")
    print(f"准确率 (Accuracy): {accuracy:.2f}%")
    print("="*40)
    
    del chat_model
    clean_memory()
    return accuracy

def plot_results(results):
    names = [r['name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    colors = ['#95a5a6', '#3498db', '#2ecc71'] # 灰蓝绿
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, accuracies, color=colors, width=0.5)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.1f}%', 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.ylabel('Accuracy (%)')
    plt.title('GSM8K Evaluation: Base vs SFT vs DPO')
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    save_path = "Quantitative_Analysis_Result.png"
    plt.savefig(save_path, dpi=300)
    print(f"\n[SUCCESS] Bar chart saved to: {save_path}")

def main():
    print("[INFO] Loading GSM8K dataset...")
    # 之前已经下载成功了，这次直接读缓存，不需要 HF_ENDPOINT 应该也能行
    # 但为了保险，建议运行时还是带着环境变量
    dataset = load_dataset("gsm8k", "main", split="test")
    
    if DEBUG_LIMIT:
        print(f"[WARN] Debug mode enabled. Only using first {DEBUG_LIMIT} samples.")
        dataset = dataset.select(range(DEBUG_LIMIT))
    
    results = []
    for config in MODELS_TO_EVAL:
        acc = evaluate_single_model(config, dataset)
        results.append({"name": config["name"], "accuracy": acc})

    plot_results(results)
    print("\n[DONE] All evaluations completed.")

if __name__ == "__main__":
    main()
