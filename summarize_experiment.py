import argparse
import json
from pathlib import Path

from srt import SRTParseError

from plan_experiment import GROUPS
from src.evaluator import evaluate_srt_files


def main() -> None:
    parser = argparse.ArgumentParser(description="离线汇总单个片段的字幕校正结果")
    parser.add_argument("--sample", required=True, help="片段名称，例如 film01")  # --sample 参数是必需的，表示片段名称，用于拼文件名
    parser.add_argument("--original", required=True, help="原始识别 SRT")
    parser.add_argument("--reference", required=True, help="人工参考 SRT")
    parser.add_argument(
        "--corrected-dir", required=True, type=Path, help="各组校正 SRT 的目录"  # type=Path，argparse 会自动把字符串转成 Path 对象
    )
    parser.add_argument("--normalize-punctuation-width", action="store_true")
    args = parser.parse_args()

    rows = []
    try:
        for group in GROUPS:
            if group == "B0":
                corrected_path = args.original
            else:
                filename = f"{args.sample}_{group.lower()}.srt"  # lower() 把组名转成小写，例如 B1 → b1
                corrected_path = str(args.corrected_dir / filename)  # Path 对象可以直接用 / 拼接路径，结果是一个新的 Path 对象，再用 str() 转成字符串

            metrics = evaluate_srt_files(  # metrics返回的是一个字典，字典的健值只能用[]取值，故下面的取值都是字典取值，metrics["corrected_cer"]表示取出字典中键为"corrected_cer"的值
                reference_path=args.reference,
                original_path=args.original,
                corrected_path=corrected_path,
                normalize_punctuation_width=args.normalize_punctuation_width,
            )
            rows.append({
                "group": group,
                "cer": metrics["corrected_cer"],
                "correct_modification_rate": (
                    None if group == "B0" else metrics["correct_modification_rate"]  # 用None占位表示没有改动，指标不存在，而不是为0
                ),
                "overcorrection_rate": (
                    None if group == "B0" else metrics["overcorrection_rate"]
                ),
            })
    except (OSError, ValueError, SRTParseError) as error:  # OSError 是文件不存在或读写失败，ValueError 是值错误，SRTParseError 是 SRT 解析错误
        parser.error(str(error))

    report = {
        "sample": args.sample,
        "normalize_punctuation_width": args.normalize_punctuation_width,
        "groups": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


# Python 脚本的入口点，只有在直接运行该脚本时才会执行 main() 函数，而在被其他模块导入时不会执行
if __name__ == "__main__":
    main()
