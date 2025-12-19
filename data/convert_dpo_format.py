#!/usr/bin/env python3
"""
转换DPO数据格式脚本
将Alpaca格式(instruction, chosen, rejected)转换为DPO格式(prompt, chosen, rejected)
"""

import json
import os

def convert_dpo_format():
    # 输入文件路径
    input_file = "LLaMA-Factory/data/processed/math_dpo.json"
    
    # 输出文件路径
    output_file = "LLaMA-Factory/data/processed/math_dpo_converted.json"
    
    print(f"读取数据文件: {input_file}")
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据条数: {len(data)}")
    
    # 转换格式
    converted_data = []
    for i, item in enumerate(data):
        # 创建prompt字段，合并instruction和input
        prompt = item['instruction']
        if item.get('input') and item['input'].strip():
            prompt = f"{item['instruction']}\n{item['input']}"
        
        # 构建转换后的数据项
        converted_item = {
            "prompt": prompt,
            "chosen": item["chosen"],
            "rejected": item["rejected"]
        }
        converted_data.append(converted_item)
        
        # 每100条打印一次进度
        if (i + 1) % 100 == 0:
            print(f"已转换 {i + 1}/{len(data)} 条数据")
    
    # 保存转换后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)
    
    print(f"转换完成！保存到: {output_file}")
    print(f"转换后数据条数: {len(converted_data)}")
    
    # 显示第一条转换后的数据
    if converted_data:
        print("\n转换后第一条数据示例:")
        print(json.dumps(converted_data[0], ensure_ascii=False, indent=2))
    
    return output_file

if __name__ == "__main__":
    convert_dpo_format()
