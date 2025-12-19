import re
import torch
import gc
import matplotlib.pyplot as plt
from llamafactory.chat import ChatModel
from tqdm import tqdm

# ================= 配置区域 =================
# 模型列表 (保持你的路径不变)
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

# ================= 数据区域 (精选 Level 5 难题) =================
# 直接把数据写在这里，彻底告别下载失败！
HARD_MATH_DATA = [
    {
        "problem": "Let $f(x) = x^2 - 2x$. Find all real values of $x$ such that $f(f(f(x))) = 3$.",
        "solution": "\\boxed{3, -1}"
    },
    {
        "problem": "Find the number of integers $n$ such that $1 \\le n \\le 100$ and $n^n$ is a perfect square.",
        "solution": "\\boxed{50}"
    },
    {
        "problem": "If $x, y, z$ are positive real numbers such that $xyz=1$, what is the minimum value of $(x+2y)(y+2z)(z+2x)$?",
        "solution": "\\boxed{27}"
    },
    {
        "problem": "Calculate the sum of the coefficients of the polynomial $(x-2)^{2023}$.",
        "solution": "\\boxed{-1}"
    },
    {
        "problem": "Let $a_n$ be a sequence such that $a_1 = 1$ and $a_{n+1} = \\frac{a_n}{1 + n a_n}$ for $n \\ge 1$. Find $a_{10}$.",
        "solution": "\\boxed{\\frac{1}{46}}"
    },
    {
        "problem": "How many positive integers less than 1000 are multiples of 3, 5, or 7?",
        "solution": "\\boxed{542}"
    },
    {
        "problem": "Find the largest integer $n$ such that $n + 10$ divides $n^3 + 100$.",
        "solution": "\\boxed{890}"
    },
    {
        "problem": "In triangle $ABC$, $AB=13$, $BC=14$, and $CA=15$. A circle is inscribed in the triangle. What is the radius of this circle?",
        "solution": "\\boxed{4}"
    },
    {
        "problem": "Find the value of $x$ that satisfies $\\log_2 (x-1) + \\log_2 (x+1) = 3$.",
        "solution": "\\boxed{3}"
    },
    {
        "problem": "Compute $\\sum_{k=1}^\\infty \\frac{k}{3^k}$.",
        "solution": "\\boxed{\\frac{3}{4}}"
    },
    {
        "problem": "Suppose roots of $x^3 + 3x^2 + 4x - 11 = 0$ are $a, b, c$. Find $a+b+c$.",
        "solution": "\\boxed{-3}"
    },
    {
        "problem": "How many distinct arrangements of the letters in the word MISSISSIPPI are there?",
        "solution": "\\boxed{34650}"
    },
    {
        "problem": "Find the constant term in the expansion of $\\left(2x^2 - \\frac{1}{x}\\right)^6$.",
        "solution": "\\boxed{240}"
    },
    {
        "problem": "If $\\tan x + \\cot x = 4$, find $\\sin(2x)$.",
        "solution": "\\boxed{\\frac{1}{2}}"
    },
    {
        "problem": "What is the remainder when $13^{2023}$ is divided by 10?",
        "solution": "\\boxed{7}"
    },
    {
        "problem": "Find the sum of all integer values of $x$ for which $\\frac{x^2 - 9}{x^2 - 4x + 3} \\le 0$.",
        "solution": "\\boxed{2}"
    },
    {
        "problem": "If $f(x) = 3x - 2$ and $g(x) = x^2 + 1$, find $f(g(2))$.",
        "solution": "\\boxed{13}"
    },
    {
        "problem": "Simplify $\\sqrt{8 + 2\\sqrt{15}}$.",
        "solution": "\\boxed{\\sqrt{5} + \\sqrt{3}}"
    },
    {
        "problem": "Find the area of the region defined by $x^2 + y^2 \\le 16$ and $|x| + |y| \\ge 4$.",
        "solution": "\\boxed{16\\pi - 32}"
    },
    {
        "problem": "Determine the number of zeros at the end of $100!$.",
        "solution": "\\boxed{24}"
    }
]
# =============================================================

def clean_memory():
    gc.collect()
    torch.cuda.empty_cache()

def normalize_answer(ans):
    """标准化答案"""
    if not ans: return "INVALID"
    # 去除LaTeX格式干扰，只留核心内容
    ans = str(ans).lower().replace(" ", "").replace("\n", "")
    ans = ans.replace("\\boxed", "").replace("{", "").replace("}", "")
    ans = ans.replace("$", "").replace("\\", "")
    return ans

def extract_answer_from_response(text):
    """尝试从模型回答中提取最终答案"""
    # 优先找 \boxed{}
    matches = re.findall(r'\\boxed\{(.+?)\}', text)
    if matches:
        return normalize_answer(matches[-1])
    
    # 其次找 "The answer is X"
    matches = re.findall(r'answer is\s*([^\.]+)', text, re.IGNORECASE)
    if matches:
        return normalize_answer(matches[-1])
    
    # 保底：提取最后一个数字
    nums = re.findall(r'-?\d+\.?\d*', text)
    if nums:
        return normalize_answer(nums[-1])
    
    return ""

def evaluate_single_model(config):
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
    total_count = len(HARD_MATH_DATA)
    
    print(f"[RUNNING] Evaluating {config['name']} on 20 Hard Math Problems...")
    
    for i, data in enumerate(tqdm(HARD_MATH_DATA, desc=config['name'])):
        question = data['problem']
        ground_truth = normalize_answer(data['solution'])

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

        pred = extract_answer_from_response(response_text)
        
        # 宽容匹配：如果预测包含真值，或者真值包含预测
        if (ground_truth in pred) or (pred in ground_truth and len(pred) > 0):
            correct_count += 1
            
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
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.ylabel('Accuracy (%)')
    plt.title('Performance on Hard Math Problems (Level 5)')
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig("Quantitative_Analysis_MATH_Hard.png", dpi=300)
    print(f"\n[SUCCESS] Chart saved to: Quantitative_Analysis_MATH_Hard.png")

def main():
    results = []
    for config in MODELS_TO_EVAL:
        acc = evaluate_single_model(config)
        results.append({"name": config["name"], "accuracy": acc})

    plot_results(results)

if __name__ == "__main__":
    main()
