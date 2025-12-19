import json
import os
import pandas as pd
import glob
import random
import datetime
import numpy as np  # 必须导入 numpy 来处理类型转换

# 定义全局结果输出目录
RESULTS_DIR = "results"
LOG_FILE = os.path.join(RESULTS_DIR, "data_processing_log.txt")

class NumpyEncoder(json.JSONEncoder):
    """专门用来解决 Object of type ndarray is not JSON serializable 的翻译官"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def ensure_dirs():
    """确保结果目录存在"""
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"Created results directory: {RESULTS_DIR}")
    
    # 初始化日志文件（清空旧内容）
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write(f"Data Processing Log - {datetime.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

def log_to_file(content):
    """将内容同时输出到控制台和日志文件"""
    print(content)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(content + "\n")

def find_parquet_file(base_dir):
    # 递归查找目录下最大的 parquet 文件
    files = glob.glob(os.path.join(base_dir, "**/*.parquet"), recursive=True)
    if not files:
        return None
    return max(files, key=os.path.getsize)

def print_diff(title, original_row, processed_entry):
    # 可视化展示数据清洗前后的变化，并保存到文件
    log_content = []
    log_content.append("=" * 60)
    log_content.append(f"[VISUALIZATION] {title}")
    log_content.append("-" * 60)
    log_content.append(">>> BEFORE (Raw Data Row):")
    
    # 转换原始数据为字典以便打印
    raw_dict = original_row.to_dict() if hasattr(original_row, 'to_dict') else original_row
    
    # 使用自定义的 NumpyEncoder 来解决报错
    log_content.append(json.dumps(raw_dict, indent=2, ensure_ascii=False, cls=NumpyEncoder))
    
    log_content.append("\n>>> AFTER (Alpaca Format):")
    log_content.append(json.dumps(processed_entry, indent=2, ensure_ascii=False, cls=NumpyEncoder))
    log_content.append("=" * 60)
    log_content.append("\n")
    
    # 统一输出
    log_to_file("\n".join(log_content))

def process_numinamath(base_path, output_path, sample_size=5000):
    input_path = find_parquet_file(base_path)
    if not input_path:
        log_to_file(f"Error: No parquet file found in {base_path}")
        return

    log_to_file(f"Processing NuminaMath from {input_path}...")
    try:
        df = pd.read_parquet(input_path)
    except Exception as e:
        log_to_file(f"Error reading parquet: {e}")
        return

    visualization_done = False
    
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    data = []
    for _, row in df.iterrows():
        # 字段兼容性处理
        q = row.get('problem') or row.get('question') or row.get('instruction')
        a = row.get('solution') or row.get('answer') or row.get('output')
        
        if q and a:
            entry = {
                "instruction": q,
                "input": "",
                "output": a
            }
            data.append(entry)
            
            if not visualization_done:
                print_diff("NuminaMath (SFT Data Sample)", row, entry)
                visualization_done = True
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    log_to_file(f"Saved {len(data)} SFT samples to {output_path}")

def process_dpo(base_path, output_path):
    input_path = find_parquet_file(base_path)
    if not input_path:
        log_to_file(f"Error: No parquet file found in {base_path}")
        return

    log_to_file(f"Processing DPO data from {input_path}...")
    try:
        df = pd.read_parquet(input_path)
    except Exception as e:
        log_to_file(f"Error reading parquet: {e}")
        return

    data = []
    visualization_done = False
    
    for _, row in df.iterrows():
        entry = {
            "instruction": row['instruction'],
            "input": row.get('input', "") if row.get('input') else "",
            "chosen": row['chosen_response'],
            "rejected": row['rejected_response']
        }
        data.append(entry)
        
        if not visualization_done:
            # 截断过长字段以便于在日志中查看
            vis_row = {
                "instruction": row['instruction'][:100] + "..." if len(row['instruction']) > 100 else row['instruction'],
                "chosen_response": row['chosen_response'][:100] + "..." if len(row['chosen_response']) > 100 else row['chosen_response'],
                "rejected_response": row['rejected_response'][:100] + "..." if len(row['rejected_response']) > 100 else row['rejected_response']
            }
            print_diff("Distilabel (DPO Data Sample)", vis_row, entry)
            visualization_done = True
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    log_to_file(f"Saved {len(data)} DPO pairs to {output_path}")

if __name__ == "__main__":
    ensure_dirs()
    
    # 路径配置
    sft_raw_dir = "LLaMA-Factory/data/raw/NuminaMath-CoT"
    dpo_raw_dir = "LLaMA-Factory/data/raw/distilabel-math-preference-dpo"
    
    sft_out = "LLaMA-Factory/data/processed/math_sft.json"
    dpo_out = "LLaMA-Factory/data/processed/math_dpo.json"
    
    log_to_file("Starting data processing pipeline...")
    process_numinamath(sft_raw_dir, sft_out)
    log_to_file("\n")
    process_dpo(dpo_raw_dir, dpo_out)
    log_to_file("Data processing complete. Check results/data_processing_log.txt for details.")
