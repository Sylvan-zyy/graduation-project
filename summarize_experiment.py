from hashlib import sha256

from src.result_logger import load_completed_results
from src.subtitle_io import load_srt

import argparse
import json
from pathlib import Path

from srt import SRTParseError

from src.experiment_config import GROUPS, add_scoring_arguments

from src.evaluator import (
    collect_srt_counts,
    calculate_quality_metrics,
)

# 单片段实验汇总报告的数据结构版本，每次报告结构不兼容变更时 +1
REPORT_SCHEMA_VERSION = 1

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent  # __file__当前模块文件路径

# 影响字幕评分及汇总结果的源码文件
SCORING_FILES = (
    "src/evaluator.py",
    "src/subtitle_io.py",
    "src/experiment_config.py",
    "summarize_experiment.py",
)

# 六个校正组必须保持一致的实验配置
SHARED_CONFIG_FIELDS = (
    "model",
    "endpoint_sha256",
    "request_options",
    "request_timeout_seconds",
    "implementation_sha256",
    "input_sha256",
)

def get_scoring_implementation_hashes() -> dict[str, str]:
    """计算评分相关源码文件的 SHA-256 摘要"""

    return {
        name: sha256(
            (PROJECT_ROOT / name).read_bytes()
        ).hexdigest()
        for name in SCORING_FILES
    }


def verify_reference_file(
    reference_path: Path,
    expected_sha256: str | None = None,
) -> str:
    """计算人工参考字幕摘要，并按需校验冻结版本"""

    actual_sha256 = sha256(
        reference_path.read_bytes()
    ).hexdigest()  # 转 64 位十六进制字符串

    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.strip().lower()

        if (
            len(expected_sha256) != 64
            or any(
                char not in "0123456789abcdef"
                for char in expected_sha256
            )
        ):
            raise ValueError(
                "人工参考字幕的预期 SHA-256 格式无效"
            )

        if actual_sha256 != expected_sha256:
            raise ValueError(
                "人工参考字幕 SHA-256 与预期版本不一致"
            )

    return actual_sha256


def check_shared_config(
    group: str,
    config: dict,
    baseline_config: dict | None,
) -> dict:
    """检查当前校正组与其他校正组的实验配置是否一致"""

    current_config = {}

    for field in SHARED_CONFIG_FIELDS:
        if field not in config or config[field] is None:
            raise ValueError(
                f"{group} 缺少实验配置字段：{field}"
            )

        current_config[field] = config[field]

    model = current_config["model"]

    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{group} 的模型名称无效")

    for field in ("request_options", "implementation_sha256"):
        value = current_config[field]  # 读取 current_config 字典里键 field 的值

        if not isinstance(value, dict) or not value:
            raise ValueError(f"{group} 的 {field} 配置无效")

    if baseline_config is None:  # 当前是第一组，没有基线可比
        return current_config  # 直接返回当前组的共享配置，作为后续组的基线

    # 有基线时逐字段对比
    for field in SHARED_CONFIG_FIELDS:
        if current_config[field] != baseline_config[field]:
            raise ValueError(
                f"{group} 的 {field} 与其他实验组不一致"
            )

    return baseline_config

def read_verified_group(
    group,
    original_path,
    corrected_path,
    log_path,
):
    """校验单组实验产物，返回运行配置和已完成的字幕记录"""
    config_path = log_path.with_name(log_path.name + ".run.json")  # 拼接日志文件名和后缀，得到运行配置文件路径
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{group} 的运行配置必须是 JSON 对象")

    window, prompt = GROUPS[group]
    if (
        config.get("group") != group
        or type(config.get("window_size")) is not int
        or config["window_size"] != window
        or config.get("prompt_type") != prompt
    ):
        raise ValueError(f"{group} 的运行配置与组参数不一致")

    input_hash = sha256(Path(original_path).read_bytes()).hexdigest()  # 二进制读取文件，计算原始字幕文件的 SHA-256 哈希值，用于验证输入文件是否与运行配置一致
    if config.get("input_sha256") != input_hash:
        raise ValueError(f"{group} 的输入文件与运行配置不一致")

    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{group} 的运行配置缺少有效 run_id")
    if not log_path.is_file():
        raise ValueError(f"{group} 缺少逐条日志：{log_path}")

    expected = {}
    for subtitle in load_srt(original_path):
        index = subtitle.index  # subtitle.index的 index是srt解析时自动生成的字幕编号
        if index is None or index in expected:
            raise ValueError(f"{group} 的原始字幕编号缺失或重复")
        expected[index] = {
            "original_text": subtitle.content,
            "window_size": window,
            "prompt_type": prompt,
            "run_id": run_id,
        }

    completed = load_completed_results(str(log_path), expected_records=expected)
    missing = sorted(expected.keys() - completed.keys())  # sorted() 对缺失的字幕编号进行排序，expected.keys() 是原始字幕编号集合，completed.keys() 是已完成的字幕编号集合，二者取差集得到缺失的字幕编号列表
    if missing:
        raise ValueError(f"{group} 缺少成功记录，字幕编号：{missing}")

    corrected = load_srt(str(corrected_path))
    if len(corrected) != len(expected):
        raise ValueError(f"{group} 的输出条数与原始字幕不一致")

    for index, subtitle in zip(expected, corrected):  # zip() 函数把 expected 和 corrected 两个可迭代对象打包成一个元组迭代器，expected 迭代产出的是键index（字幕编号），subtitle 是 corrected 的字幕对象
        if subtitle.index != index:
            raise ValueError(f"{group} 的输出字幕编号或顺序不一致")
        if subtitle.content != completed[index]["corrected_text"]:
            raise ValueError(f"{group} 字幕 {index} 的输出正文与日志不一致")

    return config,completed

def verify_group_output(
    group,
    original_path,
    corrected_path,
    log_path,
):
    """校验单组实验产物并返回运行标识"""

    # config, _ 表示接收函数返回的两个值，其中第二个返回值在当前函数中无需使用
    config, _ = read_verified_group(  # 返回的是一个二元组
        group,
        original_path,
        corrected_path,
        log_path,
    )

    return config["run_id"]

def main() -> None:
    parser = argparse.ArgumentParser(description="离线汇总单个片段的字幕校正结果")
    parser.add_argument("--sample", required=True, help="片段名称，例如 film01")  # --sample 参数是必需的，表示片段名称，用于拼文件名
    parser.add_argument("--original", required=True, help="原始识别 SRT")
    parser.add_argument("--reference", required=True, help="人工参考 SRT")
    parser.add_argument(
        "--expected-reference-sha256",
        help="已冻结的人工参考字幕 SHA-256，用于校验文件版本",
    )
    parser.add_argument(
        "--corrected-dir", required=True, type=Path, help="各组校正 SRT 的目录"  # type=Path，argparse 会自动把字符串转成 Path 对象
    )
    add_scoring_arguments(parser)  # 添加评分相关的命令行参数，例如 --normalize-punctuation-width
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="各组 JSONL 和 .run.json 所在目录，默认与校正 SRT 同目录",
    )
    args = parser.parse_args()
    log_dir = args.log_dir if args.log_dir is not None else args.corrected_dir  # 如果没有指定 --log-dir，就使用 --corrected-dir 作为日志目录

    rows = []

    baseline_config = None
    seen_run_ids = set()
    response_models = set()
    unknown_response_model_count = 0

    try:
        # 计算并校验人工参考字幕摘要
        reference_sha256 = verify_reference_file(
            reference_path=Path(args.reference),
            expected_sha256=args.expected_reference_sha256,
        )

        # 记录当前评分实现版本
        scoring_implementation_sha256 = (
            get_scoring_implementation_hashes()
        )

        for group in GROUPS:
            run_id = None
            if group == "B0":
                corrected_path = args.original  # B0 组直接使用原始 SRT，不需要校正
            else:
                stem = f"{args.sample}_{group.lower()}"  # 拼接片段名称和组名，生成文件名的前缀，lower() 把组名转成小写
                corrected_path = args.corrected_dir / f"{stem}.srt"
                log_path = log_dir / f"{stem}.jsonl"
                config, completed = read_verified_group(
                    group,
                    args.original,
                    corrected_path,
                    log_path,
                )

                run_id = config["run_id"]

                # 检查不同实验组是否重复使用运行标识
                if run_id in seen_run_ids:
                    raise ValueError(
                        f"{group} 与其他实验组重复使用 run_id"
                    )

                seen_run_ids.add(run_id)

                # 检查共用实验参数是否一致
                baseline_config = check_shared_config(
                    group=group,
                    config=config,
                    baseline_config=baseline_config,
                )

                # 检查最终成功结果实际返回的模型标识
                for record in completed.values():  # completed 是 dict，.values() 取所有记录
                    response_model = record.get("response_model")

                    if response_model is None:
                        unknown_response_model_count += 1
                        continue

                    if (
                        not isinstance(response_model, str)
                        or not response_model.strip()
                    ):
                        raise ValueError(
                            f"{group} 的 response_model 无效"
                        )

                    response_models.add(response_model)

                    if len(response_models) > 1:  # 说明出现了多个不同的 response_model
                        raise ValueError(
                            f"{group} 的 response_model 与其他结果不一致："
                            f"{sorted(response_models)}"
                        )

            # 收集当前实验组的八项原始统计量
            counts = collect_srt_counts(
                reference_path=args.reference,
                original_path=args.original,
                corrected_path=str(corrected_path),
                normalize_punctuation_width=args.normalize_punctuation_width,
            )

            # 根据原始统计量计算质量指标
            metrics = calculate_quality_metrics(counts)

            rows.append({
                "group": group,
                "cer": metrics["corrected_cer"],
                "correct_modification_rate": metrics["correct_modification_rate"],
                "overcorrection_rate": metrics["overcorrection_rate"],
                "run_id": run_id,
                "counts": counts,
            })

        # 确认七组评分期间人工参考字幕没有发生变化
        verify_reference_file(
            reference_path=Path(args.reference),
            expected_sha256=reference_sha256,
        )

    except (OSError, ValueError, SRTParseError) as error:  # OSError 是文件不存在或读写失败，ValueError 是值错误，SRTParseError 是 SRT 解析错误
        parser.error(str(error))

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "sample": args.sample,
        "reference_sha256": reference_sha256,
        "normalize_punctuation_width": args.normalize_punctuation_width,
        "scoring_implementation_sha256": scoring_implementation_sha256,
        "shared_config": baseline_config,
        "response_models": sorted(response_models),
        "unknown_response_model_count": unknown_response_model_count,
        "response_model_complete": unknown_response_model_count == 0,
        "groups": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


# Python 脚本的入口点，只有在直接运行该脚本时才会执行 main() 函数，而在被其他模块导入时不会执行
if __name__ == "__main__":
    main()
