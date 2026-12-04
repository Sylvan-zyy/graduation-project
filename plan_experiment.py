import argparse
import json

from srt import SRTParseError

from src.evaluator import evaluate_srt_files
from src.subtitle_io import load_srt


GROUPS = {
    "B0": (None, None),  # B0 是原始字幕基线，不进行任何校正，保留原始识别结果
    "B1": (0, "normal"),  # 只把当前字幕交给模型，与B0区别在于 B1 会进行校正，B0 不会
    "C1": (1, "normal"),
    "C3": (3, "normal"),  # C3 是普通校正提示的最大窗口大小，加入前后文各最多 3 条字幕
    "M0": (0, "minimal"),  # 最小修改提示
    "M1": (1, "minimal"),
    "M3": (3, "minimal"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="预览字幕对比实验计划")
    parser.add_argument("--input", required=True, help="原始 SRT 文件")
    parser.add_argument("--reference", help="人工参考 SRT 文件")  # --reference 参数是可选的，如果不提供参考文件，就不会计算基线 CER
    args = parser.parse_args()

    baseline_cer = None
    try:
        subtitle_count = len(load_srt(args.input))
        if args.reference is not None:
            metrics = evaluate_srt_files(
                reference_path=args.reference,
                original_path=args.input,
                corrected_path=args.input,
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
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()