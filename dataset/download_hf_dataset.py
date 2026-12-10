#!/usr/bin/env python3
"""下载 Hugging Face 数据集到 dataset/ 目录。"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "hyperbots-inc/synthetic-stamped-documents"
DEFAULT_DEST = Path(__file__).resolve().parent / "synthetic-stamped-documents"


def main():
    parser = argparse.ArgumentParser(
        description=f"下载 Hugging Face 数据集 {REPO_ID}"
    )
    parser.add_argument(
        "--repo-id",
        default=REPO_ID,
        help=f"Hugging Face 数据集 ID（默认: {REPO_ID}）",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"本地保存目录（默认: {DEFAULT_DEST}）",
    )
    parser.add_argument("--revision", default="main", help="分支或版本号（默认: main）")
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.dest,
    )
    print(f"下载完成: {path}")


if __name__ == "__main__":
    main()
