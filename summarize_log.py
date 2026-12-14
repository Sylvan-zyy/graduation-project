from math import isfinite
from hashlib import sha256

from srt import SRTParseError

from src.result_logger import select_completed_results
from src.subtitle_io import load_srt

import argparse
import json
from pathlib import Path
from statistics import mean, median

from src.evaluator import summarize_api_usage
from src.result_logger import load_result_log

def summarize_subtitle_status(
    records: list[dict],
    original_path: Path,
    log_path: Path,
) -> dict:
    """统计字幕最终完成状态，并校验日志所属运行配置与原始字幕文件是否一致，返回汇总结果字典"""

    config_path = log_path.with_name(log_path.name + ".run.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if not isinstance(config, dict):
        raise ValueError("运行配置必须是 JSON 对象")

    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("运行配置缺少有效 run_id")

    input_hash = sha256(original_path.read_bytes()).hexdigest()  # 输入指纹校验，计算原始字幕文件的 SHA-256 哈希值，用于验证输入文件是否与运行配置一致
    if config.get("input_sha256") != input_hash:
        raise ValueError("原始字幕与运行配置不一致")

    window_size = config.get("window_size")
    prompt_type = config.get("prompt_type")

    if type(window_size) is not int or window_size < 0:
        raise ValueError("运行配置中的窗口大小无效")

    if prompt_type not in ("normal", "minimal"):
        raise ValueError("运行配置中的提示类型无效")

    subtitles = load_srt(str(original_path))
    if not subtitles:
        raise ValueError("原始字幕不能为空")

    expected = {}

    for subtitle in subtitles:
        index = subtitle.index

        if index is None or index in expected:
            raise ValueError("原始字幕编号缺失或重复")

        expected[index] = {
            "original_text": subtitle.content,
            "window_size": window_size,
            "prompt_type": prompt_type,
            "run_id": run_id,
        }

    completed = select_completed_results(  # 调用 select_completed_results() 函数，从日志记录中筛选出通过校验的成功结果
        records,
        expected_records=expected,
    )

    # 所有应该处理的编号集合
    expected_indices = set(expected)  # 将 expected 字典的键（字幕编号）转换为集合，表示预期的字幕编号集合
    # 已完成的编号集合
    completed_indices = set(completed)

    # 尝试过的编号集合（包括成功和失败的）
    attempted_indices = {
        record["subtitle_index"] for record in records  # record["subtitle_index"] 是提取每条日志记录中的字幕编号，形成一个集合，表示尝试过的字幕编号集合
    }

    # 未解决的失败编号集合（尝试过但未成功的）
    unresolved_indices = attempted_indices - completed_indices
    # 未处理的编号集合（预期中有但从未尝试过的）
    unprocessed_indices = expected_indices - attempted_indices

    return {
        "run_id": run_id,
        "expected_subtitle_count": len(expected_indices),
        "completed_subtitle_count": len(completed_indices),
        "unresolved_failure_count": len(unresolved_indices),
        "unprocessed_subtitle_count": len(unprocessed_indices),
        "unresolved_indices": sorted(unresolved_indices),
        "unprocessed_indices": sorted(unprocessed_indices),
        "is_complete": completed_indices == expected_indices,
    }

def summarize_timing(
    log_path: Path,
    run_id: str,
) -> dict:
    """核对计时日志，统计首次运行和历次续跑的实际耗时"""

    timing_path = log_path.with_name(
        log_path.name + ".timing.jsonl"
    )

    records = load_result_log(str(timing_path))

    started = {}
    finished = {}

    valid_statuses = {
        "completed",
        "partial",
        "interrupted",
        "error",
    }

    for number, record in enumerate(records, start=1):  # records 是计时日志的每一条记录，number 是记录的行号，用于在报错时提示具体哪一条记录有问题
        if not isinstance(record, dict):
            raise ValueError(f"计时日志第 {number} 条必须是 JSON 对象")

        if record.get("run_id") != run_id:
            raise ValueError(f"计时日志第 {number} 条 run_id 不一致")

        attempt_id = record.get("attempt_id")  # attempt_id 不会重复，因为每次运行都会生成一个新的 attempt_id，用于区分不同的运行尝试

        if not isinstance(attempt_id, str) or not attempt_id.strip():
            raise ValueError(f"计时日志第 {number} 条 attempt_id 无效")

        # 事件类型，表示当前记录是 "started"（开始）还是 "finished"（结束）
        event = record.get("event")  # record.get("event")区别于record["event"]，前者如果 "event" 不存在则返回 None，后者抛出 KeyError 异常

        if event == "started":
            if attempt_id in started:
                raise ValueError(f"重复的 started 记录：{attempt_id}")

            if not isinstance(record.get("resume"), bool):  # resume 区分首次运行和续跑：False 首次，True 续跑
                raise ValueError("计时日志的 resume 必须是布尔值")

            started[attempt_id] = record  # 在 started 字典里，给键 attempt_id 设置值 record

        elif event == "finished":
            if attempt_id not in started:
                raise ValueError("finished 记录缺少对应的 started 记录")

            if attempt_id in finished:
                raise ValueError(f"重复的 finished 记录：{attempt_id}")

            status = record.get("status")  # status 表示运行状态，可能的值有 "completed"（成功完成）、"partial"（部分失败）、"interrupted"（中断）和 "error"（错误）

            if not isinstance(status, str) or status not in valid_statuses:
                raise ValueError("计时日志的运行状态无效")

            seconds = record.get("elapsed_seconds")

            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not isfinite(seconds)  # isfinite() 函数检查 seconds 是否为有限数值，排除 NaN 和无穷大
                or seconds < 0
            ):
                raise ValueError("elapsed_seconds 必须是有限非负数")

            finished[attempt_id] = record

        else:
            raise ValueError(f"未知的计时事件：{event}")

    # 计算未完成的尝试集合（即有 started 记录但没有对应的 finished 记录）
    incomplete_ids = started.keys() - finished.keys()  # 集合运算，获取 started 中的 attempt_id 集合减去 finished 中的 attempt_id 集合，得到未完成的尝试集合

    known_elapsed = sum(
        record["elapsed_seconds"]
        for record in finished.values()
    )

    resume_count = sum(
        record["resume"] is True
        for record in started.values()
    )

    interrupted_count = sum(
        record["status"] == "interrupted"
        for record in finished.values()
    )

    initial_count = len(started) - resume_count  # 计算首次运行的次数，即 started 中的总尝试数减去续跑的次数

    if initial_count > 1:
        raise ValueError("同一轮实验存在多次首次运行记录")

    # 如果首次运行次数为 1 且没有未完成的尝试，则认为计时完整，否则计时不完整
    timing_complete = (
        initial_count == 1
        and not incomplete_ids
    )

    return {
        "attempt_count": len(started),
        "finished_attempt_count": len(finished),
        "resume_count": resume_count,
        "interrupted_attempt_count": interrupted_count,
        "incomplete_attempt_count": len(incomplete_ids),
        "known_elapsed_seconds": known_elapsed,
        "total_elapsed_seconds": (
            known_elapsed if timing_complete else None
        ),
        "timing_complete": timing_complete,
    }


def summarize_log_file(
    log_path: Path,
    original_path: Path | None = None,
) -> tuple[dict, list[dict]]:
    """汇总单份校正日志，并返回报告及实际API请求记录"""

    if not log_path.is_file():
        raise FileNotFoundError(
            f"找不到日志文件：{log_path}"
        )

    # 读取全部逐条日志
    records = load_result_log(
        str(log_path)
    )

    if not all(
        isinstance(record, dict)
        for record in records
    ):
        raise ValueError(
            "日志每行应为一个 JSON 对象"
        )

    # 排除缓存命中和历史日志复用
    api_records = [
        record
        for record in records
        if not record.get("from_cache")
        and not record.get("from_log")
    ]

    # 校验实际请求耗时
    for number, record in enumerate(  # 每次产出一个 (序号, 元素) 元组
        api_records,
        start=1,
    ):
        seconds = record.get(
            "processing_time_seconds"
        )

        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError(
                f"第 {number} 条实际API请求的 "
                "processing_time_seconds 必须是有限非负数"
            )

    # 汇总实际请求次数、Token及请求总耗时
    usage = summarize_api_usage(
        api_records
    )

    # 提取每条 API 实际请求耗时，得到浮点数列表
    durations = [
        record["processing_time_seconds"]
        for record in api_records
    ]

    status = {}
    timing = {}

    # 提供原始字幕时，进一步校验最终状态和运行计时
    if original_path is not None:

        status = summarize_subtitle_status(
            records=records,
            original_path=original_path,
            log_path=log_path,
        )

        timing = summarize_timing(
            log_path=log_path,
            run_id=status["run_id"],
        )

    report = {
        "log_path": str(log_path),
        "log_record_count": len(records),

        "failed_api_result_count": sum(
            record.get("failed") is True
            for record in api_records
        ),

        **usage,
        **status,
        **timing,

        # 均值
        "api_mean_seconds": (
            mean(durations)
            if durations
            else None
        ),

        # 中位数
        "api_median_seconds": (
            median(durations)
            if durations
            else None
        ),
    }

    return report, api_records


def main() -> None:
    """通过命令行汇总一份字幕校正日志"""

    parser = argparse.ArgumentParser(
        description="汇总一份字幕校正日志的用量"
    )

    parser.add_argument(
        "--log-path",
        required=True,
        type=Path,
        help="JSONL 日志路径",
    )

    parser.add_argument(
        "--original",
        type=Path,
        help="原始 SRT 文件，用于核对字幕完成状态",
    )

    args = parser.parse_args()  # .parse_args() 解析命令行的方法

    try:
        report, _ = summarize_log_file(
            log_path=args.log_path,
            original_path=args.original,
        )

        output = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    except (OSError, ValueError, SRTParseError) as error:
        parser.error(str(error))

    print(output)


# 直接运行脚本 → 条件为真 → 执行 main()，被 import → 条件为假 → 不执行 main()
if __name__ == "__main__":
    main()
