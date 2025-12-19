import os
import glob
import pandas as pd
import torch
import gc
import re
import matplotlib.pyplot as plt
from llamafactory.chat import ChatModel
from tqdm import tqdm

# ================= 🔧 配置区域 =================
RAW_DATA_DIR = "data/raw/NuminaMath-CoT"
TRAIN_SAMPLE_SIZE = 5000
TRAIN_SEED = 42
TEST_SAMPLE_SIZE = 50 

# 使用原来的 ID，配合 HF_ENDPOINT 环境变量使用
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

MODELS_TO_EVAL = [
    {
        "name": "Base Model",
        "path": BASE_MODEL_ID,
        "adapter": None 
    },
    {
        "name": "SFT Model",
        "path": BASE_MODEL_ID,
        "adapter": "saves/Qwen2.5-7B/lora/sft_numina_v1/checkpoint-237"
    },
    {
        "name": "SFT+DPO Model",
        "path": BASE_MODEL_ID,
        "adapter": "saves/Qwen2.5-7B/lora/dpo_numina_v1"
    }
]
# ===============================================

def clean_memory():
    gc.collect()
    torch.cuda.empty_cache()

def normalize_answer(ans):
    if not ans: return ""
    ans = str(ans).lower().replace(" ", "").replace("\n", "")
    ans = ans.replace("\\boxed", "").replace("{", "").replace("}", "")
    ans = ans.replace("$", "").replace("\\", "").replace("####", "")
    return ans

def extract_answer(text):
    if not text: return ""
    if "####" in text:
        return normalize_answer(text.split("####")[-1])
    matches = re.findall(r'\\boxed\{(.+?)\}', text)
    if matches: return normalize_answer(matches[-1])
    matches = re.findall(r'answer is\s*([^\.]+)', text, re.IGNORECASE)
    if matches: return normalize_answer(matches[-1])
    nums = re.findall(r'-?\d+\.?\d*', text)
    if nums: return normalize_answer(nums[-1])
    return ""

def get_heldout_data():
    files = glob.glob(os.path.join(RAW_DATA_DIR, "**/*.parquet"), recursive=True)
    if not files: return []
    input_path = max(files, key=os.path.getsize)
    try:
        df = pd.read_parquet(input_path)
        # 严格复现训练集的采样逻辑，确保排除训练数据
        if len(df) > TRAIN_SAMPLE_SIZE:
            train_df = df.sample(n=TRAIN_SAMPLE_SIZE, random_state=TRAIN_SEED)
            remaining_df = df.drop(train_df.index)
            test_df = remaining_df.sample(n=TEST_SAMPLE_SIZE, random_state=999)
        else:
            test_df = df.sample(n=min(len(df), TEST_SAMPLE_SIZE))
        
        test_data = []
        for _, row in test_df.iterrows():
            # 兼容 Raw 数据的 'problem' 和 Processed 数据的 'instruction'
            q = row.get('problem') or row.get('question') or row.get('instruction')
            a = row.get('solution') or row.get('answer') or row.get('output')
            if q and a:
                test_data.append({"question": q, "answer": a})
        return test_data
    except Exception as e:
        print(f"[ERROR] {e}")
        return []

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
    total_count = len(dataset)
    
    print(f"[RUNNING] Evaluating {config['name']} (Fast Mode)...")
    
    for item in tqdm(dataset, desc=config['name']):
        question = item['question']
        ground_truth = extract_answer(item['answer'])
        
        # 极速版 Prompt: 要求直接计算
        messages = [{"role": "user", "content": question + "\nPlease calculate the answer directly. Put the final answer after '####'."}]
        
        response_text = ""
        try:
            # === 核心修复：改回 stream_chat，兼容性最强 ===
            # max_new_tokens=256 限制长度提升速度
            response_chunks = chat_model.stream_chat(messages, max_new_tokens=256, temperature=0.01)
            for chunk in response_chunks:
                # 兼容不同版本的返回格式
                if isinstance(chunk, str):
                    response_text += chunk
                elif hasattr(chunk, 'content'):
                    response_text += chunk.content
                elif hasattr(chunk, 'response_text'):
                    response_text += chunk.response_text
                else:
                    response_text += str(chunk)
                    
        except Exception as e:
            print(f"[ERROR] {e}")
            continue

        pred = extract_answer(response_text)
        
        is_correct = False
        if ground_truth and pred:
            if ground_truth in pred or pred in ground_truth:
                is_correct = True
        
        if is_correct:
            correct_count += 1
            
    accuracy = correct_count / total_count * 100
    print(f">>> Model: {config['name']} | Acc: {accuracy:.2f}% ({correct_count}/{total_count})")
    
    del chat_model
    clean_memory()
    return accuracy

def plot_results(results):
    names = [r['name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    colors = ['#95a5a6', '#3498db', '#2ecc71']
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, accuracies, color=colors, width=0.5)
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{bar.get_height():.1f}%', ha='center', va='bottom')
    
    plt.ylabel('Accuracy (%)')
    plt.title('NuminaMath Held-out Evaluation (Direct Answer)')
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig("Quantitative_Analysis_Numina_Heldout.png", dpi=300)

def main():
    dataset = get_heldout_data()
    if not dataset: return
    results = []
    for config in MODELS_TO_EVAL:
        acc = evaluate_single_model(config, dataset)
        results.append({"name": config["name"], "accuracy": acc})
    plot_results(results)

if __name__ == "__main__":
    main()
