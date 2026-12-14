import argparse
import json

from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

from src.evaluator import calculate_quality_metrics
from src.experiment_config import GROUPS

from correct import IMPLEMENTATION_FILES

from summarize_experiment import (
    REPORT_SCHEMA_VERSION,
    SCORING_FILES,
    SHARED_CONFIG_FIELDS,
    check_shared_config,
)

# 跨片段实验汇总报告的数据结构版本
CORPUS_SCHEMA_VERSION = 1

# 每个实验组必须包含的八项原始统计量
COUNT_FIELDS = (
    "subtitle_count",
    "reference_char_count",
    "original_edit_distance",
    "corrected_edit_distance",
    "modified_count",
    "improved_count",
    "originally_correct_count",
    "overcorrected_count",
)


# 同一个片段的七个实验组必须保持一致的统计量
SHARED_COUNT_FIELDS = (
    "subtitle_count",
    "reference_char_count",
    "original_edit_distance",
    "originally_correct_count",
)

# 跨片段必须一致的实验配置，排除不同片段各自的输入摘要
CORPUS_CONFIG_FIELDS = tuple(
    field
    for field in SHARED_CONFIG_FIELDS
    if field != "input_sha256"
)


def validate_counts(
    group: str,
    counts: dict,
) -> None:
    """校验单个实验组的原始统计量是否合法"""

    if not isinstance(counts, dict):
        raise ValueError(
            f"{group} 的 counts 必须是 JSON 对象"
        )

    for field in COUNT_FIELDS:
        value = counts.get(field)  # 取的是字典里 field 这个键对应的值

        if type(value) is not int or value < 0:
            raise ValueError(
                f"{group} 的 {field} 必须是非负整数"
            )

    subtitle_count = counts["subtitle_count"]
    reference_char_count = counts["reference_char_count"]

    modified_count = counts["modified_count"]
    improved_count = counts["improved_count"]

    originally_correct_count = counts["originally_correct_count"]
    overcorrected_count = counts["overcorrected_count"]

    if subtitle_count == 0:
        raise ValueError(
            f"{group} 的字幕总数必须大于零"
        )

    if reference_char_count == 0:
        raise ValueError(
            f"{group} 的参考字符数必须大于零"
        )

    if modified_count > subtitle_count:
        raise ValueError(
            f"{group} 的修改字幕数超过字幕总数"
        )

    if improved_count > modified_count:
        raise ValueError(
            f"{group} 的改进字幕数超过修改字幕数"
        )

    if originally_correct_count > subtitle_count:
        raise ValueError(
            f"{group} 的原本正确字幕数超过字幕总数"
        )

    if overcorrected_count > originally_correct_count:
        raise ValueError(
            f"{group} 的过度校正字幕数超过原本正确字幕数"
        )

    if overcorrected_count > modified_count:
        raise ValueError(
            f"{group} 的过度校正字幕数超过修改字幕数"
        )

    # 原本错误的字幕数
    originally_incorrect_count = (
        subtitle_count - originally_correct_count
    )

    if improved_count > originally_incorrect_count:
        raise ValueError(
            f"{group} 的改进字幕数超过原本错误字幕数"
        )

    if improved_count + overcorrected_count > modified_count:
        raise ValueError(
            f"{group} 的改进与过度校正数量之和超过修改字幕数"
        )

    if modified_count - overcorrected_count > originally_incorrect_count:
        raise ValueError(
            f"{group} 的原本错误字幕修改数超过原本错误字幕总数"
        )

    if counts["original_edit_distance"] < originally_incorrect_count:
        raise ValueError(
            f"{group} 的原始编辑距离与原本错误字幕数不一致"
        )

    if modified_count == 0:
        if (
            counts["original_edit_distance"]
            != counts["corrected_edit_distance"]
        ):
            raise ValueError(
                f"{group} 未修改字幕，但编辑距离发生变化"
            )

    if group == "B0":
        if modified_count != 0:
            raise ValueError(
                "B0 原始基线不能存在修改记录"
            )


def validate_metrics(
    group: str,
    row: dict,
    counts: dict[str, int],
) -> None:
    """根据原始统计量复算质量指标，并与报告中的指标比较"""

    metrics = calculate_quality_metrics(counts)

    expected_metrics = {
        "cer": metrics["corrected_cer"],
        "correct_modification_rate": metrics["correct_modification_rate"],
        "overcorrection_rate": metrics["overcorrection_rate"],
    }

    # .item() 返回键值对视图，迭代时每次产出一个 (键, 值) 二元组
    for field, expected in expected_metrics.items():
        if field not in row:
            raise ValueError(
                f"{group} 缺少质量指标：{field}"
            )

        actual = row[field]

        if expected is None:
            if actual is not None:
                raise ValueError(
                    f"{group} 的 {field} 应为 null"
                )

            continue

        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or not isfinite(actual)
        ):
            raise ValueError(
                f"{group} 的 {field} 必须是有限数值"
            )

        if not isclose(
            actual,
            expected,
            rel_tol=1e-9,  # 相对容差：允许的相对误差
            abs_tol=1e-12,  # 绝对容差：允许的绝对误差
        ):
            raise ValueError(
                f"{group} 的 {field} 与原始统计量不一致"
            )


def validate_group_rows(
    rows: list[dict],
) -> dict[str, dict]:
    """校验七组实验结构、运行标识及统计量一致性"""

    if not isinstance(rows, list):
        raise ValueError(
            "groups 必须是 JSON 数组"
        )

    rows_by_group = {}
    seen_run_ids = set()

    baseline_counts = None

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(
                "每个实验组必须是 JSON 对象"
            )

        group = row.get("group")

        if not isinstance(group, str) or group not in GROUPS:
            raise ValueError(
                f"未知实验组：{group}"
            )

        if group in rows_by_group:
            raise ValueError(
                f"实验组重复：{group}"
            )

        if "run_id" not in row:
            raise ValueError(
                f"{group} 缺少 run_id 字段"
            )

        run_id = row["run_id"]

        if group == "B0":
            if run_id is not None:
                raise ValueError(
                    "B0 的 run_id 必须为 null"
                )
        else:
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError(
                    f"{group} 缺少有效的 run_id"
                )

            if run_id in seen_run_ids:
                raise ValueError(
                    f"{group} 重复使用 run_id"
                )

            seen_run_ids.add(run_id)

        counts = row.get("counts")

        validate_counts(
            group=group,
            counts=counts,
        )

        validate_metrics(
            group=group,
            row=row,
            counts=counts,
        )

        if baseline_counts is None:
            baseline_counts = counts  # 建立基线

        else:
            for field in SHARED_COUNT_FIELDS:  # 和基线比
                if counts[field] != baseline_counts[field]:
                    raise ValueError(
                        f"{group} 的 {field} 与其他实验组不一致"
                    )

        rows_by_group[group] = row

    # 缺失的组，所有应有的组 - 实际出现的组
    missing_groups = set(GROUPS) - set(rows_by_group)

    if missing_groups:
        raise ValueError(
            f"缺少实验组：{sorted(missing_groups)}"
        )

    return rows_by_group


def read_sample_report(
    report_path: Path,
) -> dict:
    """读取单片段实验报告，并检查报告版本及七组质量统计"""

    # json.loads() 解析成 Python 对象
    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    if not isinstance(report, dict):
        raise ValueError(
            f"{report_path} 的报告必须是 JSON 对象"
        )

    schema_version = report.get("schema_version")

    if (
        type(schema_version) is not int
        or schema_version != REPORT_SCHEMA_VERSION
    ):
        raise ValueError(
            f"{report_path} 的报告版本不兼容："
            f"{schema_version}"
        )

    sample = report.get("sample")

    if not isinstance(sample, str) or not sample.strip():
        raise ValueError(
            f"{report_path} 缺少有效的片段名称"
        )

    if type(report.get("normalize_punctuation_width")) is not bool:
        raise ValueError(
            f"{sample} 的标点归一化配置无效"
        )

    try:
        validate_group_rows(
            report.get("groups")
        )

    except ValueError as error:
        raise ValueError(
            f"{sample}：{error}"
        ) from error

    return report


def validate_sha256(
    value: str,
    field: str,
) -> None:
    """校验 SHA-256 摘要是否为64位小写十六进制字符串"""

    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(
            char not in "0123456789abcdef"
            for char in value
        )
    ):
        raise ValueError(
            f"{field} 的 SHA-256 格式无效"
        )


def validate_source_hashes(
    hashes: dict,  # 待校验的“文件名 → 哈希”字典
    expected_files: tuple[str, ...],
    field: str,
) -> None:
    """检查源码摘要清单是否完整，以及每个摘要是否合法"""

    if not isinstance(hashes, dict):
        raise ValueError(
            f"{field} 必须是 JSON 对象"
        )

    actual_files = set(hashes)  # 字典的键集合，实际有哪些文件
    required_files = set(expected_files)

    # 期望有、实际没有 → 缺失
    missing_files = required_files - actual_files
    # 实际有、期望没有 → 多余
    extra_files = actual_files - required_files

    if missing_files:
        raise ValueError(
            f"{field} 缺少源码摘要：{sorted(missing_files)}"
        )

    if extra_files:
        raise ValueError(
            f"{field} 包含未知源码文件：{sorted(extra_files)}"
        )

    for name in expected_files:
        validate_sha256(
            hashes[name],
            f"{field}.{name}",
        )


def extract_corpus_config(
    report: dict,
) -> dict:
    """校验单片段实验配置，并提取跨片段共用的配置"""

    sample = report["sample"]

    config = report.get("shared_config")

    if not isinstance(config, dict):
        raise ValueError(
            f"{sample} 缺少有效的 shared_config"
        )

    # 复用单片段汇总脚本中的基础配置检查
    checked_config = check_shared_config(
        group=sample,  # 把片段名当“组名”传，错误信息里会显示片段名
        config=config,
        baseline_config=None,
    )

    # 校验原始字幕摘要
    validate_sha256(
        checked_config["input_sha256"],  # 按键取哈希值，作为第一个实参
        f"{sample}.input_sha256",  # 格式化字符串，用于错误信息定位
    )

    # 校验人工参考字幕摘要
    validate_sha256(
        report.get("reference_sha256"),
        f"{sample}.reference_sha256",
    )

    # 校验API端点摘要
    validate_sha256(
        checked_config["endpoint_sha256"],
        f"{sample}.endpoint_sha256",
    )

    # 校验请求超时时间
    timeout = checked_config["request_timeout_seconds"]

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(
            f"{sample} 的 request_timeout_seconds 无效"
        )

    # 校验校正源码摘要
    validate_source_hashes(
        hashes=checked_config["implementation_sha256"],
        expected_files=IMPLEMENTATION_FILES,
        field=f"{sample}.implementation_sha256",
    )

    # 校验评分源码摘要
    scoring_hashes = report.get(
        "scoring_implementation_sha256"
    )

    validate_source_hashes(
        hashes=scoring_hashes,
        expected_files=SCORING_FILES,
        field=f"{sample}.scoring_implementation_sha256",
    )

    # 提取不同片段之间必须保持一致的配置
    corpus_config = {
        field: checked_config[field]  # field:键，冒号为字典键值分隔符，checked_config[field]为值
        for field in CORPUS_CONFIG_FIELDS
    }

    corpus_config["normalize_punctuation_width"] = (  # 此括号为长表达更易读
        report["normalize_punctuation_width"]
    )

    corpus_config["scoring_implementation_sha256"] = (  # 此括号为长表达更易读
        scoring_hashes
    )

    return corpus_config


def validate_response_models(
    report: dict,
) -> tuple[set[str], int]:
    """检查实际返回模型、缺失数量以及完整性标记"""

    sample = report["sample"]

    models = report.get("response_models")

    # 缺失 response_model 的记录数
    unknown_count = report.get(
        "unknown_response_model_count"
    )

    complete = report.get(
        "response_model_complete"
    )

    if not isinstance(models, list):
        raise ValueError(
            f"{sample} 的 response_models 必须是列表"
        )

    for model in models:
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                f"{sample} 的 response_models 包含无效模型名称"
            )

    if len(models) > 1:
        raise ValueError(
            f"{sample} 包含多个实际返回模型标识"
        )

    if type(unknown_count) is not int or unknown_count < 0:
        raise ValueError(
            f"{sample} 的 unknown_response_model_count 无效"
        )

    if type(complete) is not bool:
        raise ValueError(
            f"{sample} 的 response_model_complete 无效"
        )

    if complete != (unknown_count == 0):  # 布尔值比较布尔值
        raise ValueError(
            f"{sample} 的返回模型完整性标记与缺失数量不一致"
        )

    # B0 不调用模型，排除在返回模型统计之外
    expected_count = sum(
        row["counts"]["subtitle_count"]
        for row in report["groups"]
        if row["group"] != "B0"
    )

    if unknown_count > expected_count:
        raise ValueError(
            f"{sample} 的模型缺失数量超过校正字幕总数"
        )

    if unknown_count < expected_count and not models:
        raise ValueError(
            f"{sample} 存在已知返回模型记录，但模型列表为空"
        )

    if unknown_count == expected_count and models:
        raise ValueError(
            f"{sample} 所有返回模型均缺失，但模型列表非空"
        )

    return set(models), unknown_count


def read_corpus_reports(
    report_paths: list[Path],
) -> tuple[list[dict], dict]:
    """读取多个片段报告，检查实验配置及实验来源的一致性"""

    if not report_paths:
        raise ValueError(
            "至少需要一份实验报告"
        )

    reports = []

    seen_samples = set()  # 片段名查重
    seen_input_hashes = set()  # 原始字幕哈希查重
    seen_run_ids = set()

    baseline_config = None

    response_models = set()  # 跨片段模型集合
    unknown_response_model_count = 0  # 跨片段缺失模型计数

    for report_path in report_paths:

        # 复用单片段报告校验
        report = read_sample_report(report_path)

        sample = report["sample"]
        sample_key = sample.strip()

        # 防止片段名称重复
        if sample_key in seen_samples:
            raise ValueError(
                f"片段名称重复：{sample}"
            )

        seen_samples.add(sample_key)

        # 提取并检查跨片段共用配置
        current_config = extract_corpus_config(
            report
        )

        # 从嵌套字典里逐层按键取值，report，"shared_config"的值都为字典
        input_hash = report["shared_config"]["input_sha256"]

        # 防止同一份原始字幕被更名后重复计入
        if input_hash in seen_input_hashes:
            raise ValueError(
                f"{sample} 重复使用原始字幕 input_sha256"
            )

        seen_input_hashes.add(input_hash)

        # 比较片段间共用实验配置
        if baseline_config is None:
            baseline_config = current_config

        else:
            for field in baseline_config:
                if current_config[field] != baseline_config[field]:
                    raise ValueError(
                        f"{sample} 的 {field} 与其他片段不一致"
                    )

        # 检查不同片段之间是否重复使用运行标识
        for row in report["groups"]:

            if row["group"] == "B0":
                continue

            run_id = row["run_id"]

            if run_id in seen_run_ids:
                raise ValueError(
                    f"{sample} 的 {row['group']} "
                    "与其他片段重复使用 run_id"
                )

            seen_run_ids.add(run_id)

        # 校验并合并实际返回模型信息
        models, unknown_count = validate_response_models(  # validate_response_models 返回 (模型集合, 缺失数)
            report
        )

        response_models.update(models)

        unknown_response_model_count += unknown_count

        if len(response_models) > 1:
            raise ValueError(
                f"{sample} 的实际返回模型与其他片段不一致："
                f"{sorted(response_models)}"
            )

        reports.append(report)

    metadata = {
        "sample_count": len(reports),
        "shared_config": baseline_config,
        "response_models": sorted(response_models),
        "unknown_response_model_count": (
            unknown_response_model_count
        ),
        "response_model_complete": (
            unknown_response_model_count == 0
        ),
    }

    return reports, metadata


def aggregate_group_counts(
    reports: list[dict],
) -> dict[str, dict[str, int]]:
    """按实验组累加所有片段的八项原始统计量"""

    if not reports:
        raise ValueError(
            "无法汇总空的实验报告列表"
        )

    # 嵌套字典推导式，为七个实验组分别创建独立的统计字典
    totals = {
        group: {
            field: 0
            for field in COUNT_FIELDS
        }
        for group in GROUPS
    }

    for report in reports:

        for row in report["groups"]:

            group = row["group"]
            counts = row["counts"]

            # 对当前实验组的八项统计量分别累加
            for field in COUNT_FIELDS:
                totals[group][field] += counts[field]  # totals[group]：当前组的累加器，[field]：当前字段，counts[field]：本片段的该字段值

    # 再次检查累加后的统计量是否合法
    for group, counts in totals.items():
        validate_counts(
            group=group,
            counts=counts,
        )

    return totals


def build_corpus_report(
    report_paths: list[Path],
) -> dict:
    """校验多个片段报告，并生成七组语料级质量指标"""

    reports, metadata = read_corpus_reports(
        report_paths
    )

    return build_validated_corpus_report(
        reports=reports,
        metadata=metadata,
    )


def build_validated_corpus_report(
    *,
    reports: list[dict],
    metadata: dict,
) -> dict:
    """根据已经校验的片段报告生成语料级质量指标"""

    # 累加七组实验的原始统计量
    totals = aggregate_group_counts(
        reports
    )

    # 记录语料级汇总程序及实际使用的评分代码摘要
    project_root = Path(__file__).resolve().parent

    corpus_implementation_sha256 = {
        name: sha256(
            (project_root / name).read_bytes()
        ).hexdigest()
        for name in (
            "summarize_corpus.py",
            "src/evaluator.py",
        )
    }

    # 确保当前复算指标使用的评分代码与单片段报告一致
    scoring_hashes = metadata["shared_config"][
        "scoring_implementation_sha256"
    ]

    if (
        corpus_implementation_sha256["src/evaluator.py"]
        != scoring_hashes["src/evaluator.py"]
    ):
        raise ValueError(
            "当前评分代码与单片段报告记录的评分版本不一致"
        )

    # 记录各片段来源及运行标识
    samples = []

    # 按 sample 字段排序，不依赖传入顺序
    for report in sorted(
        reports,
        key=lambda item: item["sample"],
    ):
        # 把列表转成 dict，便于按组名取行
        rows_by_group = {
            row["group"]: row
            for row in report["groups"]
        }

        baseline_counts = rows_by_group["B0"]["counts"]

        samples.append({
            "sample": report["sample"],
            "input_sha256": report["shared_config"]["input_sha256"],
            "reference_sha256": report["reference_sha256"],
            "subtitle_count": baseline_counts["subtitle_count"],
            "reference_char_count": baseline_counts["reference_char_count"],
            "run_ids": {
                group: rows_by_group[group]["run_id"]
                for group in GROUPS
                if group != "B0"
            },
        })

    # 分别计算七组语料级质量指标
    rows = []

    for group in GROUPS:

        counts = totals[group]

        metrics = calculate_quality_metrics(
            counts
        )

        rows.append({
            "group": group,
            "cer": metrics["corrected_cer"],
            "correct_modification_rate": (
                metrics["correct_modification_rate"]
            ),
            "overcorrection_rate": (
                metrics["overcorrection_rate"]
            ),
            "counts": counts,
        })

    baseline = totals["B0"]  # 用 B0 累加值作为全语料规模，B0 的字幕总数 = 各片段字幕总数之和

    return {
        "report_type": "corpus",
        "schema_version": CORPUS_SCHEMA_VERSION,
        "sample_schema_version": REPORT_SCHEMA_VERSION,
        "sample_count": metadata["sample_count"],
        "subtitle_count": baseline["subtitle_count"],
        "reference_char_count": baseline["reference_char_count"],
        "shared_config": metadata["shared_config"],
        "corpus_implementation_sha256": (
            corpus_implementation_sha256
        ),
        "response_models": metadata["response_models"],
        "unknown_response_model_count": (
            metadata["unknown_response_model_count"]
        ),
        "response_model_complete": (
            metadata["response_model_complete"]
        ),
        "samples": samples,
        "groups": rows,
    }


def main() -> None:
    """通过命令行汇总多个影视片段的实验报告"""

    parser = argparse.ArgumentParser(
        description="汇总多个影视片段的七组语料级质量指标"
    )

    parser.add_argument(
        "--reports",
        nargs="+",  # 表示该命令行参数至少接受一个值，也可以接受多个值
        required=True,
        type=Path,  # 自动把字符串转成 Path 对象
        help="一个或多个单片段实验报告 JSON 文件",
    )

    args = parser.parse_args()  # .parse_args() 解析命令行参数的方法

    try:
        report = build_corpus_report(
            args.reports
        )

        output = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,  # 遇到 NaN/Infinity 会抛 ValueError
        )

    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(output)


# 直接运行脚本 → 条件为真 → 执行 main()，被 import → 条件为假 → 不执行 main()
if __name__ == "__main__":
    main()