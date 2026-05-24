from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_sft_data(badcases_path: Path, output_path: Path) -> None:
    """把 badcase 转成 SFT 数据草稿。

    这里不训练模型，只准备 LoRA/SFT 常用的 instruction/input/output 格式。
    后续你可以人工补标准答案，再拿去训练。
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with badcases_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            item = json.loads(line)
            sources = "\n".join(chunk.get("text", "")[:500] for chunk in item.get("top_results", []))
            sample = {
                "instruction": "你是银行金融垂域智能问答助手，请基于资料回答用户问题，不能编造。",
                "input": f"用户问题：{item['query']}\n\n召回资料：\n{sources}",
                "output": item.get("expected", {}).get("answer", "请在这里补充人工标注的标准答案。"),
            }
            dst.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"SFT data saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--badcases", required=True, type=Path)
    parser.add_argument("--output", default=Path("sft/sft_samples.jsonl"), type=Path)
    args = parser.parse_args()
    export_sft_data(args.badcases, args.output)


if __name__ == "__main__":
    main()

