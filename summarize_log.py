import argparse
import json
from pathlib import Path
from statistics import mean, median

from src.evaluator import summarize_api_usage
from src.result_logger import load_result_log


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总一份字幕校正日志的用量")
    parser.add_argument("--log-path", required=True, type=Path, help="JSONL 日志路径")
    args = parser.parse_args()

    if not args.log_path.is_file():
        parser.error(f"找不到日志文件：{args.log_path}")

    try:
        records = load_result_log(str(args.log_path))
        if not all(isinstance(record, dict) for record in records):
            raise ValueError("日志每行应为一个 JSON 对象")

        api_records = [
            record for record in records
            if not record.get("from_cache") and not record.get("from_log")  # 过滤掉来自缓存或日志的记录，只保留实际调用 API 的记录
        ]
        usage = summarize_api_usage(api_records)
        durations = [record["processing_time_seconds"] for record in api_records]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    report = {
        "log_path": str(args.log_path),
        "log_record_count": len(records),
        "failed_api_result_count": sum(
            record.get("failed") is True for record in api_records
        ),
        **usage,  # 解包 usage 字典，把其中的键值对添加到 report 字典中
        "api_mean_seconds": mean(durations) if durations else None,  # mean() 计算平均值
        "api_median_seconds": median(durations) if durations else None,  # median() 计算中位数
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
