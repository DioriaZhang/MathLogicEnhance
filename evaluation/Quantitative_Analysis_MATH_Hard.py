import re
import torch
import gc
import matplotlib.pyplot as plt
from datasets import load_dataset
from llamafactory.chat import ChatModel
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 调试模式：先设为 20 跑通，确认有分数后再改为 None 跑全量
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
    gc.collect()
    torch.cuda.empty_cache()

def extract_boxed_answer(text):
    """
    专门提取 MATH 数据集中的 \\boxed{answer} 格式
    """
    if not text: return ""
    # 寻找最后的 \boxed{...} 
    # 这是一个非贪婪匹配，尝试找到最后一组 boxed
    matches = re.findall(r'\\boxed\{(.+?)\}', text)
    if matches:
        return matches[-1].strip()
    
    # 保底：如果没 boxed，尝试找最后出现的数字
    nums = re.findall(r'-?\d+\.?\d*', text)
    if nums:
        return nums[-1]
    return ""

def normalize_answer(ans):
    """标准化答案以便比较"""
    if not ans: return "INVALID"
    # 移除空白、单位、美元符号、反斜杠等干扰
    ans = str(ans).lower().replace(" ", "").replace("\n", "")
    ans = ans.replace("$", "").replace("\\", "").replace("{", "").replace("}", "")
    return ans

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
    
    print(f"[RUNNING] Evaluating {config['name']} on MATH (Hard Level)...")
    
    for data in tqdm(dataset, desc=config['name']):
        question = data['problem']
        ground_truth_raw = extract_boxed_answer(data['solution'])
        ground_truth = normalize_answer(ground_truth_raw)

        # 强制 CoT Prompt
        messages = [{"role": "user", "content": question + "\nPlease show your work step by step and put your final answer within \\boxed{}."}]
        
        response_text = ""
        try:
            response_chunks = chat_model.stream_chat(messages)
            for chunk in response_chunks:
                if isinstance(chunk, str):
                    response_text += chunk
                elif hasattr(chunk, 'content'):
                    response_text += chunk.content
                else:
                    response_text += str(chunk)
        except Exception as e:
            print(f"[ERROR] {e}")
            continue

        pred_raw = extract_boxed_answer(response_text)
        pred = normalize_answer(pred_raw)
        
        # 字符串包含匹配 (只要预测的答案包含了标准答案的核心部分就算对)
        # 例如：标准答案是 "5"，预测是 "x=5"，归一化后 "x=5" 包含 "5"，算对
        if ground_truth in pred and pred != "INVALID" and ground_truth != "":
            correct_count += 1
        
        total_count += 1

    if total_count == 0: return 0.0
    accuracy = correct_count / total_count * 100
    
    print("="*40)
    print(f"模型: {config['name']}")
    print(f"得分: {correct_count} / {total_count}")
    print(f"准确率: {accuracy:.2f}%")
    print("="*40)
    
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
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{bar.get_height():.1f}%', ha='center', va='bottom')
    
    plt.ylabel('Accuracy (%)')
    plt.title('MATH Dataset (Hard Level) Evaluation')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig("Quantitative_Analysis_MATH.png", dpi=300)
    print(f"\n[SUCCESS] Saved chart to Quantitative_Analysis_MATH.png")

def main():
    print("[INFO] Loading MATH dataset (competition_math)...")
    try:
        # 修正了这里：名字改为 competition_math
        dataset = load_dataset("competition_math", split="test", trust_remote_code=True)
        
        print("[INFO] Filtering for Level 4 & 5 (Hardest) problems...")
        # 筛选难题
        dataset = dataset.filter(lambda x: "Level 4" in x['level'] or "Level 5" in x['level'])
        
        if DEBUG_LIMIT:
            print(f"[WARN] Debug mode: Using first {DEBUG_LIMIT} samples.")
            dataset = dataset.select(range(DEBUG_LIMIT))
            
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    results = []
    for config in MODELS_TO_EVAL:
        acc = evaluate_single_model(config, dataset)
        results.append({"name": config["name"], "accuracy": acc})

    plot_results(results)

if __name__ == "__main__":
    main()
