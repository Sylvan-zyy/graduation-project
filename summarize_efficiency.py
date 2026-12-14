from math import fsum, isfinite
from statistics import mean, median

from hashlib import sha256
from pathlib import Path

from src.experiment_config import GROUPS
from src.evaluator import (
    collect_srt_counts,
    summarize_api_usage,
)

from summarize_log import summarize_log_file

from summarize_experiment import (
    check_shared_config,
    read_verified_group,
    verify_reference_file,
    get_scoring_implementation_hashes,
)

from summarize_corpus import (
    validate_group_rows,
    extract_corpus_config,
    validate_response_models,
    read_corpus_reports,
)


def read_group_efficiency(
    *,  # 表示其后的参数必须通过关键字传入
    sample_report: dict,
    row: dict,
    original_path: Path,
    reference_path: Path,
    corrected_dir: Path,
    log_dir: Path,
) -> dict:
    """校验质量报告与单组实验产物，并读取效率数据"""

    sample = sample_report["sample"]
    group = row["group"]

    if group not in GROUPS:
        raise ValueError(
            f"{sample} 包含未知实验组：{group}"
        )

    if group == "B0":
        raise ValueError(
            "B0 原始基线不读取模型校正日志"
        )

    # 根据片段名称及组名定位实验产物
    stem = f"{sample}_{group.lower()}"

    corrected_path = corrected_dir / f"{stem}.srt"
    log_path = log_dir / f"{stem}.jsonl"

    # 校验运行配置、逐条日志和最终SRT
    config, completed = read_verified_group(
        group=group,
        original_path=original_path,
        corrected_path=corrected_path,
        log_path=log_path,
    )

    # 检查质量报告与运行配置是否属于同一轮
    if config["run_id"] != row["run_id"]:
        raise ValueError(
            f"{sample} {group} 的 run_id "
            "与质量报告不一致"
        )

    # 检查请求模型、参数、API端点、输入及源码摘要
    check_shared_config(
        group=f"{sample} {group}",
        config=config,
        baseline_config=sample_report["shared_config"],
    )

    # 根据实际字幕重新计算八项质量统计量
    counts = collect_srt_counts(
        reference_path=str(reference_path),
        original_path=str(original_path),
        corrected_path=str(corrected_path),
        normalize_punctuation_width=(
            sample_report["normalize_punctuation_width"]  # 标点归一化开关从质量报告取
        ),
    )

    if counts != row["counts"]:
        raise ValueError(
            f"{sample} {group} 的实际质量统计量"
            "与质量报告不一致"
        )

    # 读取阶段4.4-A提供的效率统计结果
    log_report, api_records = summarize_log_file(
        log_path=log_path,
        original_path=original_path,
    )

    # 再次确认效率日志所属运行轮次
    if log_report["run_id"] != row["run_id"]:
        raise ValueError(
            f"{sample} {group} 的效率日志 run_id "
            "与质量报告不一致"
        )

    subtitle_count = counts["subtitle_count"]

    # 检查预期处理字幕总数
    if log_report["expected_subtitle_count"] != subtitle_count:
        raise ValueError(
            f"{sample} {group} 的预期字幕数量不一致"
        )

    # 检查最终完成状态
    if (
        log_report["is_complete"] is not True
        or log_report["completed_subtitle_count"] != subtitle_count
        or log_report["unresolved_failure_count"] != 0
        or log_report["unprocessed_subtitle_count"] != 0
    ):
        raise ValueError(
            f"{sample} {group} 的字幕校正尚未全部完成"
        )

    # 收集最终成功结果的实际返回模型信息
    response_models = set()
    unknown_response_model_count = 0

    for record in completed.values():

        model = record.get("response_model")

        if model is None:
            unknown_response_model_count += 1
            continue

        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                f"{sample} {group} 的 response_model 无效"
            )

        response_models.add(model)

    return {
        "sample": sample,
        "group": group,
        "run_id": config["run_id"],
        "log_report": log_report,
        "api_records": api_records,
        "response_models": sorted(response_models),
        "unknown_response_model_count": (
            unknown_response_model_count
        ),
    }


def read_sample_efficiency(
    *,
    sample_report: dict,
    original_path: Path,
    reference_path: Path,
    corrected_dir: Path,
    log_dir: Path,
) -> dict[str, dict]:
    """读取并校验单个影视片段的六个校正组效率数据"""

    sample = sample_report["sample"]

    # 只允许使用简单片段名称拼接文件名
    if (
        not isinstance(sample, str)
        or not sample.strip()
        or sample in (".", "..")
        or "/" in sample  # "/" 路径分隔符（Unix）
        or "\\" in sample  # "\\" 路径分隔符（Windows）
    ):
        raise ValueError(
            "实验片段名称无效"
        )

    # 校验七组报告结构及原始统计量
    rows_by_group = validate_group_rows(
        sample_report["groups"]
    )

    # 校验质量报告中的实验配置和摘要
    extract_corpus_config(
        sample_report
    )

    # 检查原始字幕文件摘要
    actual_input_hash = sha256(
        original_path.read_bytes()
    ).hexdigest()

    expected_input_hash = sample_report[
        "shared_config"
    ]["input_sha256"]

    if actual_input_hash != expected_input_hash:
        raise ValueError(
            f"{sample} 的原始字幕与质量报告不一致"
        )

    # 检查人工参考字幕文件摘要
    verify_reference_file(
        reference_path=reference_path,
        expected_sha256=sample_report["reference_sha256"],
    )

    # 检查当前评分实现版本
    current_scoring_hashes = (
        get_scoring_implementation_hashes()
    )

    if (
        current_scoring_hashes
        != sample_report["scoring_implementation_sha256"]
    ):
        raise ValueError(
            f"{sample} 的当前评分源码与质量报告不一致"
        )

    # 根据实际原始字幕和人工参考复核B0
    baseline_counts = collect_srt_counts(
        reference_path=str(reference_path),
        original_path=str(original_path),
        corrected_path=str(original_path),
        normalize_punctuation_width=(
            sample_report["normalize_punctuation_width"]
        ),
    )

    if baseline_counts != rows_by_group["B0"]["counts"]:
        raise ValueError(
            f"{sample} 的B0统计量与质量报告不一致"
        )

    # 读取质量报告中的实际返回模型信息
    expected_models, expected_unknown_count = (
        validate_response_models(sample_report)
    )

    result = {}

    actual_models = set()
    actual_unknown_count = 0

    for group in GROUPS:

        # B0不调用模型，不读取效率日志
        if group == "B0":
            continue

        group_result = read_group_efficiency(
            sample_report=sample_report,
            row=rows_by_group[group],
            original_path=original_path,
            reference_path=reference_path,
            corrected_dir=corrected_dir,
            log_dir=log_dir,
        )

        result[group] = group_result

        actual_models.update(
            group_result["response_models"]
        )

        actual_unknown_count += group_result[
            "unknown_response_model_count"
        ]

    # 核对质量报告和逐条成功日志中的模型信息
    if actual_models != expected_models:
        raise ValueError(
            f"{sample} 的实际返回模型与质量报告不一致"
        )

    if actual_unknown_count != expected_unknown_count:
        raise ValueError(
            f"{sample} 的返回模型缺失数量与质量报告不一致"
        )

    return result


def read_corpus_efficiency(
    *,
    report_paths: list[Path],
    sample_paths: dict[str, dict[str, Path]],
) -> dict[str, list[dict]]:
    """读取多个片段的效率数据，并按实验组组织"""

    reports, _ = read_corpus_reports(
        report_paths
    )

    return read_validated_corpus_efficiency(
        reports=reports,
        sample_paths=sample_paths,
    )


def read_validated_corpus_efficiency(
    *,
    reports: list[dict],
    sample_paths: dict[str, dict[str, Path]],
) -> dict[str, list[dict]]:
    """根据已校验的质量报告读取跨片段效率数据"""

    # 收集质量报告中的片段名称
    expected_samples = {
        report["sample"]
        for report in reports
    }

    actual_samples = set(sample_paths)  # 把 sample_paths 字典转为集合{}，方便下面做集合运算

    # 报告有、配置缺
    missing_samples = expected_samples - actual_samples
    # 配置有、报告缺
    extra_samples = actual_samples - expected_samples

    if missing_samples:
        raise ValueError(
            f"缺少片段路径配置：{sorted(missing_samples)}"
        )

    if extra_samples:
        raise ValueError(
            f"存在多余的片段路径配置：{sorted(extra_samples)}"
        )

    # 为六个校正组分别建立空列表
    grouped_results = {
        group: []
        for group in GROUPS
        if group != "B0"
    }

    required_paths = (
        "original_path",
        "reference_path",
        "corrected_dir",
        "log_dir",
    )

    for report in sorted(
        reports,
        key=lambda item: item["sample"],  # key 告诉 sorted “用哪个字段比”，(匿名函数)lambda 参数: 返回表达式
    ):
        sample = report["sample"]

        paths = sample_paths[sample]

        if not isinstance(paths, dict):
            raise ValueError(
                f"{sample} 的路径配置必须是字典"
            )

        for field in required_paths:

            if not isinstance(paths.get(field), Path):
                raise ValueError(
                    f"{sample} 缺少有效路径：{field}"
                )

        # 调用阶段4.4-B的单片段效率校验函数
        sample_results = read_sample_efficiency(
            sample_report=report,
            original_path=paths["original_path"],
            reference_path=paths["reference_path"],
            corrected_dir=paths["corrected_dir"],
            log_dir=paths["log_dir"],
        )

        # 将不同片段的同组实验数据放入同一个列表
        for group in grouped_results:

            # grouped_results 为组名 → 列表 的字典，[group]：取当前组的列表
            grouped_results[group].append(
                sample_results[group]
            )

    return grouped_results


def summarize_request_times(
    api_records: list[dict],
) -> dict:
    """统计全部实际API请求及成功请求的耗时指标"""

    all_durations = []  # 全部实际请求的耗时
    successful_durations = []
    failed_durations = []

    for number, record in enumerate(
        api_records,
        start=1,
    ):

        if not isinstance(record, dict):
            raise ValueError(
                f"第 {number} 条API记录必须是字典"
            )

        # 缓存命中和历史日志复用不产生新API请求，跳过缓存和续跑
        if record.get("from_cache") or record.get("from_log"):
            continue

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
                f"第 {number} 条API记录的 "
                "processing_time_seconds 必须是有限非负数"
            )

        failed = record.get("failed", False)  # False 表示没有该字段时按照当前成功记录格式处理

        if type(failed) is not bool:
            raise ValueError(
                f"第 {number} 条API记录的 failed 必须是布尔值"
            )

        # 保存全部实际请求耗时
        all_durations.append(seconds)

        # 分别保存成功及失败请求耗时
        if failed:
            failed_durations.append(seconds)

        else:
            successful_durations.append(seconds)

    return {
        "api_result_count": len(all_durations),

        "successful_api_result_count": len(
            successful_durations
        ),

        "failed_api_result_count": len(
            failed_durations
        ),

        "api_processing_time_seconds": fsum(  # fsum 用精确求和算法减少浮点误差，sum 逐个累加浮点数有精度误差
            all_durations
        ),

        "successful_api_processing_time_seconds": fsum(
            successful_durations
        ),

        "failed_api_processing_time_seconds": fsum(
            failed_durations
        ),

        "api_mean_seconds": (
            mean(all_durations)
            if all_durations
            else None
        ),

        "api_median_seconds": (
            median(all_durations)
            if all_durations
            else None
        ),

        "successful_api_mean_seconds": (
            mean(successful_durations)
            if successful_durations
            else None
        ),

        "successful_api_median_seconds": (
            median(successful_durations)
            if successful_durations
            else None
        ),
    }


def aggregate_request_times(
    grouped_results: dict[str, list[dict]],
) -> dict[str, dict]:
    """按实验组汇总多个片段的逐条API请求耗时"""

    # 有 键: → 字典推导式，没有 键: → 集合推导式
    expected_groups = {
        group
        for group in GROUPS
        if group != "B0"
    }

    if set(grouped_results) != expected_groups:
        raise ValueError(
            "请求耗时汇总必须包含完整的六个校正组"
        )

    results = {}

    baseline_samples = None

    seen_run_ids = set()

    for group in GROUPS:

        if group == "B0":
            continue

        group_results = grouped_results[group]

        if not group_results:
            raise ValueError(
                f"{group} 缺少片段效率数据"
            )

        api_records = []

        seen_samples = set()

        for item in group_results:

            if item["group"] != group:
                raise ValueError(
                    f"{group} 混入其他实验组的效率记录"
                )

            sample = item["sample"]
            run_id = item["run_id"]

            if sample in seen_samples:
                raise ValueError(
                    f"{group} 重复出现片段：{sample}"
                )

            seen_samples.add(sample)

            if run_id in seen_run_ids:
                raise ValueError(
                    f"{group} 重复使用 run_id"
                )

            seen_run_ids.add(run_id)

            records = item["api_records"]
            log_report = item["log_report"]

            if log_report["run_id"] != run_id:
                raise ValueError(
                    f"{sample} {group} 的日志运行标识不一致"
                )

            if len(records) != log_report["api_result_count"]:
                raise ValueError(
                    f"{sample} {group} 的实际请求数量不一致"
                )

            # 检查逐条记录是否属于当前运行
            for record in records:

                if record.get("run_id") != run_id:
                    raise ValueError(
                        f"{sample} {group} 混入其他轮次的请求记录"
                    )

                if (
                    record.get("from_cache")
                    or record.get("from_log")
                ):
                    raise ValueError(
                        f"{sample} {group} 的实际请求列表混入复用记录"
                    )

            # 合并当前实验组不同片段的逐条请求记录
            api_records.extend(records)  # extend 把对象的元素逐个加入，append 把整个对象当成一个元素加入

        # 六个实验组必须包含相同的片段集合
        if baseline_samples is None:
            baseline_samples = seen_samples.copy()  # seen_samples 是局部集合，循环结束后可能被复用/修改，copy() 保证基线独立，不被后续操作影响

        elif seen_samples != baseline_samples:
            raise ValueError(
                f"{group} 的片段集合与其他实验组不一致"
            )

        metrics = summarize_request_times(
            api_records
        )

        results[group] = {
            "sample_count": len(seen_samples),
            **metrics,
        }

    return results


def summarize_group_usage(
    group_results: list[dict],
) -> dict:
    """汇总同一实验组多个片段的Token用量及完整性"""

    if not group_results:
        raise ValueError(
            "Token汇总缺少片段效率数据"
        )

    known_prompt_tokens = 0
    known_completion_tokens = 0
    known_total_tokens = 0

    unknown_usage_count = 0

    incomplete_samples = []

    token_fields = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    )

    for item in group_results:

        sample = item["sample"]
        group = item["group"]

        records = item["api_records"]
        log_report = item["log_report"]

        # 校验用量未知标记
        for number, record in enumerate(
            records,
            start=1,
        ):
            usage_unknown = record.get(
                "usage_unknown",
                False,
            )

            if type(usage_unknown) is not bool:
                raise ValueError(
                    f"{sample} {group} 第 {number} 条请求的 "
                    "usage_unknown 必须是布尔值"
                )

        # 根据逐条请求重新计算Token用量
        usage = summarize_api_usage(
            records
        )

        # 核对逐条记录与单组日志汇总结果
        for field in (
            "api_result_count",
            "unknown_usage_count",
            *token_fields,  # 解包元组
        ):
            value = log_report.get(field)

            if (
                type(value) is not int
                or value < 0
                or value != usage[field]
            ):
                raise ValueError(
                    f"{sample} {group} 的 {field} "
                    "与逐条请求记录不一致"
                )

        # 累加所有具有已知用量的请求
        known_prompt_tokens += usage["prompt_tokens"]  # “已知用量的总和”，不含未知部分，未知部分只计数，不计入 token 数

        known_completion_tokens += usage[
            "completion_tokens"
        ]

        known_total_tokens += usage["total_tokens"]

        unknown_usage_count += usage[
            "unknown_usage_count"
        ]

        if usage["unknown_usage_count"] > 0:
            incomplete_samples.append(sample)

    # 先算右边的比较运算==，得到布尔值再赋值给左边
    usage_complete = unknown_usage_count == 0

    return {
        "known_prompt_tokens": known_prompt_tokens,
        "known_completion_tokens": known_completion_tokens,
        "known_total_tokens": known_total_tokens,

        "prompt_tokens": (
            known_prompt_tokens
            if usage_complete
            else None
        ),

        "completion_tokens": (
            known_completion_tokens
            if usage_complete
            else None
        ),

        "total_tokens": (
            known_total_tokens
            if usage_complete
            else None
        ),

        "unknown_usage_count": unknown_usage_count,

        "usage_complete": usage_complete,

        "usage_incomplete_samples": sorted(
            incomplete_samples
        ),
    }


def summarize_group_execution(
    group_results: list[dict],
) -> dict:
    """汇总同组多个片段的实际运行耗时及最终字幕状态"""

    if not group_results:
        raise ValueError(
            "运行状态汇总缺少片段效率数据"
        )

    count_fields = (
        "attempt_count",
        "finished_attempt_count",
        "resume_count",
        "interrupted_attempt_count",
        "incomplete_attempt_count",
        "expected_subtitle_count",
        "completed_subtitle_count",
        "unresolved_failure_count",
        "unprocessed_subtitle_count",
    )

    totals = {
        field: 0
        for field in count_fields
    }

    elapsed_values = []  # 各片段的已知耗时

    incomplete_samples = []  # 计时不完整的片段名

    for item in group_results:

        sample = item["sample"]
        group = item["group"]

        report = item["log_report"]

        # 检查并累加所有计数字段
        for field in count_fields:

            value = report.get(field)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{sample} {group} 的 {field} "
                    "必须是非负整数"
                )

            totals[field] += value

        # 检查字幕最终状态的数量关系
        expected = report["expected_subtitle_count"]

        completed = report["completed_subtitle_count"]

        unresolved = report["unresolved_failure_count"]

        unprocessed = report["unprocessed_subtitle_count"]

        if expected == 0:
            raise ValueError(
                f"{sample} {group} 的预期字幕数必须大于零"
            )

        if completed + unresolved + unprocessed != expected:
            raise ValueError(
                f"{sample} {group} 的字幕完成状态数量不一致"
            )

        if (
            report.get("is_complete") is not True
            or completed != expected
        ):
            raise ValueError(
                f"{sample} {group} 的字幕校正尚未全部完成"
            )

        # 读取运行计时相关字段
        attempts = report["attempt_count"]

        finished = report["finished_attempt_count"]

        resumes = report["resume_count"]

        interrupted = report["interrupted_attempt_count"]

        incomplete = report["incomplete_attempt_count"]

        # 每一次运行要么有结束记录，要么缺少结束记录
        if finished + incomplete != attempts:
            raise ValueError(
                f"{sample} {group} 的运行次数统计不一致"
            )

        if resumes > attempts:
            raise ValueError(
                f"{sample} {group} 的续跑次数超过运行总次数"
            )

        if interrupted > finished:
            raise ValueError(
                f"{sample} {group} 的中断次数超过已结束运行次数"
            )

        # 总尝试减去续跑，就是首次运行次数，超过 1 说明日志混乱
        initial_count = attempts - resumes

        if initial_count > 1:
            raise ValueError(
                f"{sample} {group} 存在多次首次运行"
            )

        known_elapsed = report.get(
            "known_elapsed_seconds"
        )

        if (
            isinstance(known_elapsed, bool)
            or not isinstance(known_elapsed, (int, float))
            or not isfinite(known_elapsed)
            or known_elapsed < 0
        ):
            raise ValueError(
                f"{sample} {group} 的 "
                "known_elapsed_seconds 无效"
            )

        if finished == 0 and known_elapsed != 0:
            raise ValueError(
                f"{sample} {group} 没有结束记录但存在已知耗时"
            )

        timing_complete = report.get(
            "timing_complete"
        )

        if type(timing_complete) is not bool:
            raise ValueError(
                f"{sample} {group} 的 timing_complete 无效"
            )

        # 两者都满足为True
        expected_timing_complete = (
            initial_count == 1  # 恰好一次首次运行
            and incomplete == 0  # 没有未完成的尝试
        )

        if timing_complete != expected_timing_complete:
            raise ValueError(
                f"{sample} {group} 的计时完整性标记不一致"
            )

        if "total_elapsed_seconds" not in report:
            raise ValueError(
                f"{sample} {group} 缺少完整耗时字段"
            )

        total_elapsed = report["total_elapsed_seconds"]

        if timing_complete:

            if (
                isinstance(total_elapsed, bool)
                or not isinstance(total_elapsed, (int, float))
                or not isfinite(total_elapsed)
                or total_elapsed != known_elapsed
            ):
                raise ValueError(
                    f"{sample} {group} 的完整耗时与已知耗时不一致"
                )

        else:

            if total_elapsed is not None:
                raise ValueError(
                    f"{sample} {group} 计时不完整时"
                    "总耗时必须为None"
                )

            incomplete_samples.append(sample)

        elapsed_values.append(known_elapsed)

    # 所有片段的已知实际运行耗时
    known_elapsed_seconds = fsum(
        elapsed_values
    )

    # 只有全部片段计时完整时，才能确定完整总耗时
    timing_complete = not incomplete_samples

    return {
        **totals,

        "is_complete": (
            totals["completed_subtitle_count"]
            == totals["expected_subtitle_count"]
        ),

        "known_elapsed_seconds": known_elapsed_seconds,

        "total_elapsed_seconds": (
            known_elapsed_seconds
            if timing_complete
            else None
        ),

        "timing_complete": timing_complete,

        "timing_incomplete_samples": sorted(
            incomplete_samples
        ),
    }


def aggregate_efficiency(
    grouped_results: dict[str, list[dict]],
) -> dict[str, dict]:
    """汇总六个校正组的请求耗时、Token及实际运行状态"""

    # 复用请求记录校验及耗时统计
    request_metrics = aggregate_request_times(
        grouped_results
    )

    results = {}

    for group in GROUPS:

        if group == "B0":
            continue

        group_results = grouped_results[group]

        # 汇总Token使用情况
        usage = summarize_group_usage(
            group_results
        )

        # 汇总实际运行耗时和最终字幕状态
        execution = summarize_group_execution(
            group_results
        )

        # 历史失败请求数量
        historical_failures = sum(
            item["log_report"]["failed_api_result_count"]
            for item in group_results
        )

        # request_metrics[group]["failed_api_result_count"]：aggregate_request_times 从逐条记录统计的失败数
        if (
            historical_failures
            != request_metrics[group]["failed_api_result_count"]
        ):
            raise ValueError(
                f"{group} 的历史失败请求数量不一致"
            )

        # 合并当前实验组的全部效率指标
        results[group] = {
            **request_metrics[group],
            **usage,
            **execution,
        }

    return results