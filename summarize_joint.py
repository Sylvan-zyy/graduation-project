import argparse
import json

from hashlib import sha256
from pathlib import Path

from srt import SRTParseError

from src.experiment_config import GROUPS

from summarize_corpus import (
    read_corpus_reports,
    build_validated_corpus_report,
)

from summarize_efficiency import (
    read_validated_corpus_efficiency,
    aggregate_efficiency,
    summarize_request_times,
)


# 联合实验报告的数据结构版本
JOINT_SCHEMA_VERSION = 1


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent


# 影响效率指标及联合报告生成的源码
EFFICIENCY_FILES = (
    "summarize_joint.py",
    "summarize_efficiency.py",
    "summarize_log.py",
    "summarize_corpus.py",
    "summarize_experiment.py",
    "src/evaluator.py",
    "src/result_logger.py",
    "src/experiment_config.py",
    "src/subtitle_io.py",
)


# 每个片段需要提供的文件及目录
MANIFEST_PATH_FIELDS = (
    "report_path",
    "original_path",
    "reference_path",
    "corrected_dir",
    "log_dir",
)


def read_experiment_manifest(
    manifest_path: Path,
) -> tuple[list[Path], dict[str, dict[str, Path]]]:
    """读取实验清单，并解析各个片段的文件路径"""

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(manifest, dict):
        raise ValueError(
            "实验清单必须是JSON对象"
        )

    samples = manifest.get("samples")

    if not isinstance(samples, list) or not samples:
        raise ValueError(
            "实验清单必须包含非空的samples列表"
        )

    base_dir = manifest_path.resolve().parent

    report_paths = []
    sample_paths = {}

    seen_reports = set()

    for number, item in enumerate(
        samples,
        start=1,
    ):

        if not isinstance(item, dict):
            raise ValueError(
                f"实验清单第{number}个片段必须是JSON对象"
            )

        sample = item.get("sample")

        if (
            not isinstance(sample, str)
            or not sample.strip()
            or sample != sample.strip()
            or sample in (".", "..")
            or "/" in sample  # Unix 路径分隔符
            or "\\" in sample  # Windows 路径分隔符
        ):
            raise ValueError(
                f"实验清单第{number}个片段名称无效"
            )

        if sample in sample_paths:
            raise ValueError(
                f"实验清单片段名称重复：{sample}"
            )

        paths = {}

        for field in MANIFEST_PATH_FIELDS:

            value = item.get(field)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{sample} 缺少有效路径：{field}"
                )

            path = Path(value)

            # 相对路径以清单文件所在目录为起点
            if not path.is_absolute():
                path = base_dir / path

            path = path.resolve()

            if field in ("corrected_dir", "log_dir"):

                if not path.is_dir():  # 目录用 is_dir，文件用 is_file
                    raise ValueError(
                        f"{sample} 的目录不存在：{field}"
                    )

            else:

                if not path.is_file():
                    raise ValueError(
                        f"{sample} 的文件不存在：{field}"
                    )

            paths[field] = path

        # 从paths字典中取出 "report_path" 键对应的值，同时把这个键从字典里删除，最后赋值给 report_path
        report_path = paths.pop("report_path")

        if report_path in seen_reports:
            raise ValueError(
                f"{sample} 重复使用单片段实验报告"
            )

        seen_reports.add(report_path)

        report_paths.append(report_path)

        sample_paths[sample] = paths

    return report_paths, sample_paths


def build_baseline_efficiency(
    sample_count: int,
) -> dict:
    """生成B0原始ASR基线的效率指标"""

    return {
        "applicable": False,  # 标记“这组效率指标不适用，没有实际效率数据”，不是“效率为 0”
        "sample_count": sample_count,

        # B0没有模型API请求
        **summarize_request_times([]),

        # B0不产生模型Token消耗
        "known_prompt_tokens": 0,
        "known_completion_tokens": 0,
        "known_total_tokens": 0,

        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,

        "unknown_usage_count": 0,
        "usage_complete": True,
        "usage_incomplete_samples": [],

        # B0没有模型校正运行
        "attempt_count": 0,
        "finished_attempt_count": 0,
        "resume_count": 0,
        "interrupted_attempt_count": 0,
        "incomplete_attempt_count": 0,

        "known_elapsed_seconds": None,
        "total_elapsed_seconds": None,
        "timing_complete": None,
        "timing_incomplete_samples": [],

        # B0无需执行模型校正任务
        "expected_subtitle_count": 0,
        "completed_subtitle_count": 0,
        "unresolved_failure_count": 0,
        "unprocessed_subtitle_count": 0,
        "is_complete": None,
    }


def get_efficiency_hashes() -> dict[str, str]:
    """记录效率统计及联合报告相关源码的SHA-256摘要"""

    return {
        name: sha256(
            (PROJECT_ROOT / name).read_bytes()
        ).hexdigest()
        for name in EFFICIENCY_FILES
    }


def build_joint_report(
    manifest_path: Path,
) -> dict:
    """生成七组质量指标及效率指标联合实验报告"""

    # 读取实验清单
    report_paths, sample_paths = read_experiment_manifest(
        manifest_path
    )

    # 统一读取并校验所有片段报告
    reports, metadata = read_corpus_reports(
        report_paths
    )

    # 校验清单名称与各自报告中的片段名称
    for sample, report in zip(  # zip 按位置配对，并行遍历
        sample_paths,
        reports,
        strict=True,  # strict=True ：要求两个可迭代对象长度相等，长度不等 → 抛 ValueError
    ):
        if sample != report["sample"]:
            raise ValueError(
                f"实验清单片段名称 {sample} "
                f"与报告片段名称 {report['sample']} 不一致"
            )

    # 使用同一批已验证的报告计算语料级质量指标
    quality_report = build_validated_corpus_report(
        reports=reports,
        metadata=metadata,
    )

    # 使用同一批报告读取效率数据
    grouped_results = read_validated_corpus_efficiency(
        reports=reports,
        sample_paths=sample_paths,
    )

    # 汇总六个校正组的效率指标
    efficiency_results = aggregate_efficiency(
        grouped_results
    )

    expected_groups = {
        group
        for group in GROUPS
        if group != "B0"
    }

    if set(efficiency_results) != expected_groups:
        raise ValueError(
            "效率统计缺少校正组或包含未知实验组"
        )

    rows = []

    for quality_row in quality_report["groups"]:

        group = quality_row["group"]

        if group == "B0":

            efficiency = build_baseline_efficiency(
                quality_report["sample_count"]
            )

        else:

            efficiency = {
                "applicable": True,  # 标记“这组效率适用”
                **efficiency_results[group],
            }

            # 核对质量及效率报告的片段数量
            if (
                efficiency["sample_count"]
                != quality_report["sample_count"]
            ):
                raise ValueError(
                    f"{group} 的质量与效率片段数量不一致"
                )

            subtitle_count = quality_row[
                "counts"
            ]["subtitle_count"]

            # 核对参与评分与实际完成的字幕数量
            if (
                efficiency["expected_subtitle_count"]
                != subtitle_count
                or efficiency["completed_subtitle_count"]
                != subtitle_count
            ):
                raise ValueError(
                    f"{group} 的质量与效率字幕数量不一致"
                )

            if efficiency["is_complete"] is not True:
                raise ValueError(
                    f"{group} 尚未完成全部字幕校正"
                )

        # 将效率统计作为独立子字典加入质量报告
        rows.append({
            **quality_row,
            "efficiency": efficiency,
        })

    return {
        **quality_report,  # 质量报告的 groups 也被展开进来了

        "report_type": "joint",

        "schema_version": JOINT_SCHEMA_VERSION,

        "corpus_schema_version": (
            quality_report["schema_version"]
        ),

        "efficiency_implementation_sha256": (
            get_efficiency_hashes()
        ),

        "groups": rows,  # 有意覆盖：用含效率的 rows 替换质量报告原来的 groups
    }


def main() -> None:
    """通过命令行生成七组质量与效率联合实验报告"""

    parser = argparse.ArgumentParser(
        description="生成七组字幕校正质量与效率联合实验报告"
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="实验文件清单JSON路径",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="联合报告输出路径，省略时输出到终端",
    )

    args = parser.parse_args()

    try:
        report = build_joint_report(
            args.manifest
        )

        output = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        if args.output is not None:

            args.output.parent.mkdir(
                parents=True,
                exist_ok=True,  # 已存在不报错
            )

            # 使用x模式避免覆盖已有实验报告
            with args.output.open(
                "x",  # 独占创建，文件已存在则抛 FileExistsError
                encoding="utf-8",
            ) as file:
                file.write(output + "\n")

        else:
            print(output)

    except (OSError, ValueError, SRTParseError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()