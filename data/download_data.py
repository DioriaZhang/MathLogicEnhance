import os
from huggingface_hub import snapshot_download

# 1. 设置国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

def download_dataset(repo_id, local_dir):
    print(f" 开始下载 {repo_id} ...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            repo_type="dataset",
            resume_download=True,  # 支持断点续传
            max_workers=8          # 8线程并发下载
        )
        print(f" {repo_id} 下载完成！保存在: {local_dir}")
    except Exception as e:
        print(f"下载失败: {e}")

if __name__ == "__main__":
    # 确保保存目录存在
    base_dir = "data/raw"
    os.makedirs(base_dir, exist_ok=True)

    # 1. 下载 NuminaMath-CoT (奥数推理数据)
    # 注意：这个很大，我们只下载 data 目录下的 parquet 文件，避免下载无关的历史文件
    download_dataset(
        repo_id="AI-MO/NuminaMath-CoT", 
        local_dir=os.path.join(base_dir, "NuminaMath-CoT")
    )

    # 2. 下载 DPO 数据 (偏好对齐数据)
    download_dataset(
        repo_id="argilla/distilabel-math-preference-dpo", 
        local_dir=os.path.join(base_dir, "distilabel-math-preference-dpo")
    )
