from src.experiment_config import GROUPS, add_scoring_arguments

import argparse
import json

from srt import SRTParseError

from src.evaluator import evaluate_srt_files
from src.subtitle_io import load_srt


def main() -> None:
    parser = argparse.ArgumentParser(description="预览字幕对比实验计划")
    parser.add_argument("--input", required=True, help="原始 SRT 文件")
    parser.add_argument("--reference", help="人工参考 SRT 文件")  # --reference 参数是可选的，如果不提供参考文件，就不会计算基线 CER
    add_scoring_arguments(parser)
    args = parser.parse_args()

    baseline_cer = None
    try:
        subtitle_count = len(load_srt(args.input))
        if args.reference is not None:
            metrics = evaluate_srt_files(
                reference_path=args.reference,
                original_path=args.input,
                corrected_path=args.input,  # 这里传入原始 SRT 文件作为校正文件，是为了计算基线 CER，实际上不会进行任何校正
                normalize_punctuation_width=args.normalize_punctuation_width,
            )
            baseline_cer = metrics["original_cer"]  # 基线 CER 衡量的是原始字幕在校正前有多少字符错误
    except (OSError, ValueError, SRTParseError) as error:
        parser.error(str(error))

    groups = []
    for group, (window_size, prompt_type) in GROUPS.items():  # GROUPS.items() 每次取出一个 (键, 值)，而这里的值本身又是一个二元组
        groups.append({
            "group": group,
            "window_size": window_size,
            "prompt_type": prompt_type,
            "planned_corrections": 0 if prompt_type is None else subtitle_count,  # 条件表达式
        })

    report = {
        "subtitle_count": subtitle_count,
        "groups": groups,
        "total_planned_corrections": sum(item["planned_corrections"] for item in groups),
        "baseline_cer": baseline_cer,
        "normalize_punctuation_width": args.normalize_punctuation_width,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()