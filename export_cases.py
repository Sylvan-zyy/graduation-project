import argparse
import csv
import json

from hashlib import sha256

from datetime import datetime
from pathlib import Path

from srt import (
    SRTParseError,
    timedelta_to_srt_timestamp,
)

from src.evaluator import (
    _calculate_edit_distance,
    _normalize_punctuation_width,
    collect_srt_counts,
)

from src.experiment_config import GROUPS
from src.subtitle_io import load_srt

from summarize_experiment import (
    read_verified_group,
    verify_reference_file,
    check_shared_config,
    get_scoring_implementation_hashes,
)

from summarize_corpus import (
    read_corpus_reports,
    validate_counts,
    validate_response_models,
    build_validated_corpus_report,
)

from summarize_joint import read_experiment_manifest


# 案例导出报告结构版本
CASE_SCHEMA_VERSION = 1


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent


# 影响案例读取、校验、分类及导出的源码文件
CASE_FILES = (
    "export_cases.py",
    "summarize_joint.py",
    "summarize_corpus.py",
    "summarize_experiment.py",
    "correct.py",
    "src/evaluator.py",
    "src/result_logger.py",
    "src/experiment_config.py",
    "src/subtitle_io.py",
)


# CSV文件的固定字段顺序
CASE_CSV_FIELDS = (
    "sample",
    "group",
    "run_id",
    "position",
    "subtitle_index",
    "start",
    "end",
    "window_size",
    "prompt_type",
    "model",
    "response_model",
    "timestamp",
    "original_text",
    "reference_text",
    "corrected_text",
    "reason",
    "category",
    "reference_char_count",
    "original_edit_distance",
    "corrected_edit_distance",
    "distance_improvement",
    "raw_changed",
    "modified",
    "originally_correct",
    "improved",
    "overcorrected",
    "normalize_punctuation_width",
)


# 七种互斥的字幕案例基础分类
CASE_CATEGORIES = (
    "fully_corrected",  # 完全纠正
    "partially_corrected",  # 部分纠正
    "ineffective_change",  # 无效修改，改了但没变好也没变坏（编辑距离不变）
    "worsened",  # 错误加重
    "overcorrected",
    "missed",  # 漏校正，原始错误但没改（校正 == 原始）
    "unchanged_correct",  # 正确保留，原本正确也没改
)


def classify_subtitle_case(
    *,
    reference_text: str,
    original_text: str,
    corrected_text: str,
    normalize_punctuation_width: bool,
) -> dict:
    """按照质量评分规则对单条字幕的校正结果进行分类"""

    # 校验三种字幕正文
    for name, text in (
        ("reference_text", reference_text),
        ("original_text", original_text),
        ("corrected_text", corrected_text),
    ):
        if not isinstance(text, str):
            raise TypeError(
                f"{name} 必须是字符串"
            )

    # 校验标点宽度归一化开关
    if type(normalize_punctuation_width) is not bool:
        raise TypeError(
            "normalize_punctuation_width 必须是布尔值"
        )

    # 实际正文是否发生变化，原始正文与校正正文是否实际不同
    raw_changed = corrected_text != original_text  # 先判断是否不等，然后把判断结果（布尔值）赋值给变量

    # 保留未经归一化的原始正文
    reference = reference_text
    original = original_text
    corrected = corrected_text

    # 与现有质量评分函数使用相同的归一化规则
    if normalize_punctuation_width:

        reference = _normalize_punctuation_width(
            reference
        )

        original = _normalize_punctuation_width(
            original
        )

        corrected = _normalize_punctuation_width(
            corrected
        )

    # 计算校正前编辑距离
    original_distance = _calculate_edit_distance(
        reference,
        original,
    )

    # 计算校正后编辑距离
    corrected_distance = _calculate_edit_distance(
        reference,
        corrected,
    )

    # 编辑距离改善量，正值表示改善
    distance_improvement = (
        original_distance - corrected_distance
    )

    # 按评分口径判断是否发生修改
    modified = corrected != original

    # 原始字幕是否正确
    originally_correct = original == reference  # 先执行比较运算再赋值

    # 是否改善
    improved = corrected_distance < original_distance

    # 是否过度校正
    overcorrected = (
        originally_correct
        and corrected != reference
    )

    # 七种互斥案例分类
    if not modified:

        if originally_correct:
            category = "unchanged_correct"  # 正确保留，原本正确也没改

        else:
            category = "missed"  # 漏校正

    elif overcorrected:

        category = "overcorrected"

    elif corrected_distance == 0:

        category = "fully_corrected"

    elif improved:

        category = "partially_corrected"

    elif corrected_distance == original_distance:

        category = "ineffective_change"

    else:

        category = "worsened"  # 编辑距离变大

    return {
        # 保留原始正文，便于论文案例分析
        "reference_text": reference_text,
        "original_text": original_text,
        "corrected_text": corrected_text,

        # 评分规则
        "normalize_punctuation_width": (
            normalize_punctuation_width
        ),

        # 评分相关统计量
        "reference_char_count": len(reference),

        "original_edit_distance": original_distance,

        "corrected_edit_distance": corrected_distance,

        "distance_improvement": distance_improvement,

        # 正文变化及质量判断
        "raw_changed": raw_changed,

        "modified": modified,

        "originally_correct": originally_correct,

        "improved": improved,

        "overcorrected": overcorrected,

        # 互斥案例分类
        "category": category,
    }


def validate_case_record(
    *,
    record: dict,
    position: int,
    raw_changed: bool,
) -> None:
    """检查最终成功日志与当前字幕案例的元数据是否一致"""

    # 校验日志中的字幕位置
    actual_position = record.get("position")

    if (
        type(actual_position) is not int
        or actual_position != position
    ):
        raise ValueError(
            f"第 {position} 条字幕的日志位置不一致"
        )

    # 最终案例只能来自成功记录
    if record.get("failed", False) is not False:  # 取 failed 键不存在时默认返回 False（视为成功）
        raise ValueError(
            f"第 {position} 条字幕存在非法失败状态"
        )

    # 日志中的 changed 表示实际正文变化，不一致说明日志和案例不符
    if record.get("changed") is not raw_changed:  # raw_changed：当前案例算出的原始正文是否变化，为布尔值
        raise ValueError(
            f"第 {position} 条字幕的 changed "
            "与实际正文变化不一致"
        )

    # 校验模型返回的修改原因
    reason = record.get("reason")

    if not isinstance(reason, str):
        raise ValueError(
            f"第 {position} 条字幕缺少有效的 reason"
        )

    # 校验实验日志时间戳
    timestamp = record.get("timestamp")

    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError(
            f"第 {position} 条字幕缺少有效的 timestamp"
        )

    try:
        parsed_timestamp = datetime.fromisoformat(
            timestamp
        )

    except ValueError as error:
        raise ValueError(
            f"第 {position} 条字幕的时间戳格式无效"
        ) from error

    if parsed_timestamp.tzinfo is None:
        raise ValueError(
            f"第 {position} 条字幕的时间戳缺少时区"
        )

    # 实际返回模型允许缺失，但已提供时必须有效
    response_model = record.get("response_model")

    if response_model is not None:

        if (
            not isinstance(response_model, str)
            or not response_model.strip()  # strip() 去掉字符串首尾的空白字符，判断字符串是否为空或只有空白
        ):
            raise ValueError(
                f"第 {position} 条字幕的 response_model 无效"
            )


def read_group_cases(
    *,
    sample_report: dict,
    row: dict,
    original_path: Path,
    reference_path: Path,
    corrected_dir: Path,
    log_dir: Path,
) -> list[dict]:
    """校验单个校正组的实验产物，并按字幕顺序提取案例"""

    sample = sample_report["sample"]
    group = row["group"]

    # 校验片段名称
    if (
        not isinstance(sample, str)
        or not sample.strip()
        or sample != sample.strip()
        or sample in (".", "..")
        or "/" in sample
        or "\\" in sample
    ):
        raise ValueError(
            "实验片段名称无效"
        )

    # 检查实验组
    if not isinstance(group, str) or group not in GROUPS:
        raise ValueError(
            f"{sample} 包含未知实验组：{group}"
        )

    if group == "B0":
        raise ValueError(
            "B0 原始基线不提取模型校正案例"
        )

    # 检查评分规则
    normalize = sample_report[
        "normalize_punctuation_width"
    ]

    if type(normalize) is not bool:
        raise ValueError(
            f"{sample} 的标点归一化设置无效"
        )

    # 根据实验组定位最终校正文件及日志
    stem = f"{sample}_{group.lower()}"  # 插入 sample 值并把 group 的值转小写后的值插入再赋值

    corrected_path = corrected_dir / f"{stem}.srt"

    log_path = log_dir / f"{stem}.jsonl"

    # 校验人工参考字幕版本
    verify_reference_file(
        reference_path=reference_path,
        expected_sha256=sample_report["reference_sha256"],
    )

    # 校验运行配置、原始字幕、成功日志及最终SRT
    config, completed = read_verified_group(
        group=group,
        original_path=original_path,
        corrected_path=corrected_path,
        log_path=log_path,
    )

    # 核对案例所属运行轮次
    if config["run_id"] != row["run_id"]:
        raise ValueError(
            f"{sample} {group} 的 run_id "
            "与质量报告不一致"
        )

    # 核对请求模型、参数、输入摘要及校正源码
    check_shared_config(
        group=f"{sample} {group}",
        config=config,
        baseline_config=sample_report["shared_config"],
    )

    # 读取三份字幕文件
    originals = load_srt(
        str(original_path)
    )

    references = load_srt(
        str(reference_path)
    )

    corrected = load_srt(
        str(corrected_path)
    )

    if not originals:
        raise ValueError(
            f"{sample} 原始字幕不能为空"
        )

    # 三份字幕必须包含相同数量的条目
    if not (
        len(originals)
        == len(references)
        == len(corrected)
        == len(completed)
    ):
        raise ValueError(
            f"{sample} {group} 的字幕及成功记录数量不一致"
        )

    cases = []

    # 按照字幕在SRT中的实际顺序提取案例
    for position, (
        original,
        reference,
        output,
    ) in enumerate(  # 给每个三元组配序号，返回一个二元组(序号，(三元组))
        zip(  # 按位置配对，三路并行遍历产出 (原始, 参考, 校正) 三元组
            originals,
            references,
            corrected,
            strict=True,  # 三个列表长度必须相等，长度不等抛 ValueError
        ),
        start=1,
    ):

        # 原始字幕的编号及时间轴
        original_key = (
            original.index,
            original.start,
            original.end,
        )

        # 核对人工参考和校正字幕是否准确对齐
        # label 接二元组的第一个元素(字符串"人工参考" 或 "校正输出")，subtitle 接二元组的第二个元素(reference 或 output 对象)
        for label, subtitle in (
            ("人工参考", reference),  # 第一轮先解包后遍历完 (人工参考,reference) 后再赋值比较判断
            ("校正输出", output),  # 第二轮先解包再遍历完 (校正输出,output) 后赋值比较判断
        ):
            subtitle_key = (
                subtitle.index,
                subtitle.start,
                subtitle.end,
            )

            if subtitle_key != original_key:
                raise ValueError(
                    f"{sample} {group} 第 {position} 条"
                    f"{label}字幕的编号或时间轴不一致"
                )

        # 按照真实字幕编号定位最终成功日志
        record = completed[original.index]

        # 再次核对本次读取的原始及校正正文
        if (
            record["original_text"] != original.content
            or record["corrected_text"] != output.content
        ):
            raise ValueError(
                f"{sample} {group} 第 {position} 条"
                "字幕正文与成功日志不一致"
            )

        # 调用案例分类函数
        case = classify_subtitle_case(
            reference_text=reference.content,
            original_text=original.content,
            corrected_text=output.content,
            normalize_punctuation_width=normalize,
        )

        # 校验案例涉及的日志元数据
        validate_case_record(
            record=record,
            position=position,
            raw_changed=case["raw_changed"],
        )

        # 将实验信息、时间轴、日志和案例分类进行合并
        cases.append({
            "sample": sample,

            "group": group,

            "run_id": config["run_id"],

            "position": position,

            "subtitle_index": original.index,

            "start": timedelta_to_srt_timestamp(
                original.start
            ),

            "end": timedelta_to_srt_timestamp(
                original.end
            ),

            "window_size": config["window_size"],

            "prompt_type": config["prompt_type"],

            "model": config["model"],

            "response_model": record.get(
                "response_model"
            ),

            "timestamp": record["timestamp"],

            "reason": record["reason"],

            **case,
        })

    # 检查提取过程中参考字幕是否发生变化
    verify_reference_file(
        reference_path=reference_path,
        expected_sha256=sample_report["reference_sha256"],
    )

    return cases


def summarize_case_counts(
    cases: list[dict],
) -> dict[str, int]:
    """根据逐条字幕案例重新累计八项质量原始统计量"""

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "案例必须是非空列表"
        )

    # 检查每条案例的基础结构
    for position, case in enumerate(
        cases,
        start=1,
    ):

        if not isinstance(case, dict):
            raise ValueError(
                f"第 {position} 条案例必须是字典"
            )

        # 检查案例分类是否合法
        if case.get("category") not in CASE_CATEGORIES:
            raise ValueError(
                f"第 {position} 条案例分类无效"
            )

        # 检查字符数量和编辑距离
        for field in (
            "reference_char_count",  # 遍历第一轮取值，每轮重新赋值
            "original_edit_distance",  # 遍历第二轮
            "corrected_edit_distance",  # 遍历第三轮
        ):
            value = case.get(field)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"第 {position} 条案例的 "
                    f"{field} 必须是非负整数"
                )

        # 检查质量统计相关的布尔标记
        for field in (
            "modified",
            "improved",
            "originally_correct",
            "overcorrected",
        ):
            if type(case.get(field)) is not bool:
                raise ValueError(
                    f"第 {position} 条案例的 "
                    f"{field} 必须是布尔值"
                )

        before = case["original_edit_distance"]

        after = case["corrected_edit_distance"]

        # 核对编辑距离改善量
        improvement = case.get(
            "distance_improvement"
        )

        if (
            type(improvement) is not int
            or improvement != before - after
        ):
            raise ValueError(
                f"第 {position} 条案例的编辑距离改善量不一致"
            )

        # 核对改善标记
        if case["improved"] != (after < before):
            raise ValueError(
                f"第 {position} 条案例的改善标记不一致"
            )

        # 核对原本正确标记
        if case["originally_correct"] != (before == 0):
            raise ValueError(
                f"第 {position} 条案例的原本正确标记不一致"
            )

        # 核对过度校正标记
        if case["overcorrected"] != (
            before == 0 and after > 0
        ):
            raise ValueError(
                f"第 {position} 条案例的过度校正标记不一致"
            )

        # 未修改的评分文本不得产生编辑距离变化
        if not case["modified"] and before != after:
            raise ValueError(
                f"第 {position} 条案例未修改但编辑距离发生变化"
            )

    # 累加八项质量统计量
    return {
        "subtitle_count": len(cases),

        "reference_char_count": sum(
            case["reference_char_count"]
            for case in cases
        ),

        "original_edit_distance": sum(
            case["original_edit_distance"]
            for case in cases
        ),

        "corrected_edit_distance": sum(
            case["corrected_edit_distance"]
            for case in cases
        ),

        "modified_count": sum(
            case["modified"]
            for case in cases
        ),

        "improved_count": sum(
            case["improved"]
            for case in cases
        ),

        "originally_correct_count": sum(
            case["originally_correct"]
            for case in cases
        ),

        "overcorrected_count": sum(
            case["overcorrected"]
            for case in cases
        ),
    }


def summarize_case_categories(
    cases: list[dict],
) -> dict[str, int]:
    """统计七种互斥案例分类的数量"""

    # 提前初始化所有分类，确保未出现的分类仍然显示为0
    categories = {
        category: 0
        for category in CASE_CATEGORIES  # 遍历七类，每类初始值为 0
    }

    for position, case in enumerate(
        cases,
        start=1,
    ):

        if not isinstance(case, dict):
            raise ValueError(
                f"第 {position} 条案例必须是字典"
            )

        category = case.get("category")

        if (
            not isinstance(category, str)
            or category not in categories  # categories 是字典，in 检查键
        ):
            raise ValueError(
                f"第 {position} 条案例分类无效"
            )

        # 用分类名作键，每出现一条该分类的案例对应计数加一
        categories[category] += 1

    return categories


def validate_case_statistics(
    *,
    group: str,
    cases: list[dict],
    expected_counts: dict,
) -> None:
    """核对案例分类数量、原始统计量及质量报告的一致性"""

    # 通过逐条案例复算八项原始统计量
    counts = summarize_case_counts(
        cases
    )

    # 复用已有质量统计量合法性检查
    validate_counts(
        group=group,
        counts=counts,
    )

    # 与质量报告中的原始统计量逐项比较
    # .items() 返回一个视图对象，包含所有 (键, 值) 对，每次产出一个二元组
    for field, actual in counts.items():

        if actual != expected_counts.get(field):
            raise ValueError(
                f"{group} 的案例统计量 {field} "
                "与质量报告不一致"
            )

    # 汇总七种互斥分类数量
    categories = summarize_case_categories(
        cases
    )

    # 七种分类数量之和必须等于字幕总数
    if sum(categories.values()) != counts["subtitle_count"]:
        raise ValueError(
            f"{group} 的案例分类总数不一致"
        )

    # 完全纠正 + 部分纠正 = 改善字幕数
    improved = (
        categories["fully_corrected"]
        + categories["partially_corrected"]
    )

    if improved != counts["improved_count"]:
        raise ValueError(
            f"{group} 的改善案例数量不一致"
        )

    # 正确保留 + 过度校正 = 原本正确字幕数
    originally_correct = (
        categories["unchanged_correct"]
        + categories["overcorrected"]
    )

    if originally_correct != counts["originally_correct_count"]:
        raise ValueError(
            f"{group} 的原本正确案例数量不一致"
        )

    # 过度校正案例数量
    if (
        categories["overcorrected"]
        != counts["overcorrected_count"]
    ):
        raise ValueError(
            f"{group} 的过度校正案例数量不一致"
        )

    # 五种发生修改的案例
    modified = (
        categories["fully_corrected"]
        + categories["partially_corrected"]
        + categories["ineffective_change"]
        + categories["worsened"]
        + categories["overcorrected"]
    )

    if modified != counts["modified_count"]:
        raise ValueError(
            f"{group} 的已修改案例数量不一致"
        )

    # 检查每条案例的具体分类与距离、修改状态是否吻合
    for case in cases:

        before = case["original_edit_distance"]
        after = case["corrected_edit_distance"]

        modified_flag = case["modified"]

        valid_categories = {
            "fully_corrected": (
                modified_flag and before > 0 and after == 0
            ),
            "partially_corrected": (
                modified_flag and 0 < after < before
            ),
            "ineffective_change": (
                modified_flag and before == after and before > 0
            ),
            "worsened": (
                modified_flag and after > before > 0
            ),
            "overcorrected": (
                modified_flag and before == 0 and after > 0
            ),
            "missed": (
                not modified_flag and before == after and before > 0
            ),
            "unchanged_correct": (
                not modified_flag and before == after == 0
            ),
        }

        if not valid_categories[case["category"]]:
            raise ValueError(
                f"{group} 的案例分类与编辑距离不一致"
            )


def read_validated_sample_cases(
    *,
    sample_report: dict,
    original_path: Path,
    reference_path: Path,
    corrected_dir: Path,
    log_dir: Path,
) -> dict[str, list[dict]]:
    """根据已经校验的单片段质量报告提取六组字幕案例"""

    sample = sample_report["sample"]

    # 字典推导式“组名 → 行”的映射，按组名索引七组质量报告
    rows_by_group = {
        row["group"]: row  # row["group"]：键，取当前行的组名，row：值，当前行整个 dict
        for row in sample_report["groups"]  # row 会遍历 report 字典里的 groups 键的值，而值里是有每行字典组成的列表
    }

    # 检查当前评分源码与生成质量报告时的版本是否一致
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

    # 复核人工参考字幕摘要
    verify_reference_file(
        reference_path=reference_path,
        expected_sha256=sample_report["reference_sha256"],
    )

    # 根据实际原始字幕重新计算B0统计量
    baseline_counts = collect_srt_counts(
        reference_path=str(reference_path),
        original_path=str(original_path),
        corrected_path=str(original_path),
        normalize_punctuation_width=(
            sample_report["normalize_punctuation_width"]
        ),
    )

    # B0 的 corrected_path 传 original_path（校正 = 原始）
    if baseline_counts != rows_by_group["B0"]["counts"]:
        raise ValueError(
            f"{sample} 的B0统计量与实际字幕不一致"
        )

    # 读取质量报告记录的实际返回模型信息
    expected_models, expected_unknown_count = (
        validate_response_models(
            sample_report
        )
    )

    actual_models = set()

    actual_unknown_count = 0  # 从案例收集的缺失计数

    cases_by_group = {}

    # 根据项目规定的实验组顺序进行提取
    for group in GROUPS:

        # B0参与质量校验，不产生模型校正案例
        if group == "B0":
            continue

        # 取该组的质量行
        row = rows_by_group[group]

        # 调用阶段4.5-B的单组案例提取函数
        cases = read_group_cases(
            sample_report=sample_report,
            row=row,
            original_path=original_path,
            reference_path=reference_path,
            corrected_dir=corrected_dir,
            log_dir=log_dir,
        )

        # 每个实验组必须覆盖整个片段
        if len(cases) != baseline_counts["subtitle_count"]:
            raise ValueError(
                f"{sample} {group} 的案例数量不一致"
            )

        # 校验案例统计量与质量报告
        validate_case_statistics(
            group=group,
            cases=cases,
            expected_counts=row["counts"],
        )

        # 收集真实返回模型及模型缺失数量
        for case in cases:

            model = case["response_model"]

            if model is None:
                actual_unknown_count += 1

            else:
                actual_models.add(model)

        # 保存当前实验组的全部案例
        cases_by_group[group] = cases

    # 质量报告与案例中的实际返回模型必须一致
    if actual_models != expected_models:
        raise ValueError(
            f"{sample} 的案例实际返回模型与质量报告不一致"
        )

    # 复核模型标识缺失数量
    if actual_unknown_count != expected_unknown_count:
        raise ValueError(
            f"{sample} 的案例返回模型缺失数量与质量报告不一致"
        )

    return cases_by_group


def read_sample_cases(
    *,
    report_path: Path,
    original_path: Path,
    reference_path: Path,
    corrected_dir: Path,
    log_dir: Path,
) -> dict[str, list[dict]]:
    """读取并校验完整七组质量报告，提取六个校正组的案例"""

    # 复用已有报告结构、配置及模型信息校验
    reports, _ = read_corpus_reports(  # 返回 (reports, metadata)，metadata用_丢弃
        [report_path]  # 传只含一份报告路径的列表
    )

    # 当前仅传入一份片段报告
    sample_report = reports[0]  # reports是列表，0 取第一份

    return read_validated_sample_cases(
        sample_report=sample_report,
        original_path=original_path,
        reference_path=reference_path,
        corrected_dir=corrected_dir,
        log_dir=log_dir,
    )


def read_corpus_case_data(
    manifest_path: Path,
) -> tuple[list[dict], dict]:
    """读取全部案例，并返回同一批实验对应的语料级质量报告"""

    # 解析实验清单中的报告路径及实验产物路径
    report_paths, sample_paths = read_experiment_manifest(
        manifest_path
    )

    # 统一读取并校验所有片段质量报告
    reports, metadata = read_corpus_reports(
        report_paths
    )

    # 校验清单名称与对应报告的片段名称
    for sample, report in zip(
        sample_paths,
        reports,
        strict=True,  # 两者长度必须相等
    ):
        if sample != report["sample"]:
            raise ValueError(
                f"实验清单片段名称 {sample} "
                f"与报告片段名称 {report['sample']} 不一致"
            )

    # 使用同一批已校验报告生成语料级质量报告
    corpus_report = build_validated_corpus_report(
        reports=reports,
        metadata=metadata,
    )

    # 提取七组的原始质量统计量
    expected_counts = {
        row["group"]: row["counts"]
        for row in corpus_report["groups"]
    }

    # 为六个校正组分别创建独立的案例列表
    grouped_cases = {
        group: []
        for group in GROUPS
        if group != "B0"
    }

    # 用于检查案例是否重复
    seen_cases = set()

    # 收集实际返回模型信息
    actual_models = set()

    unknown_model_count = 0

    # 固定片段读取顺序
    for report in sorted(
        reports,
        key=lambda item: item["sample"],
    ):

        sample = report["sample"]

        paths = sample_paths[sample]

        # 复用已经完成的单片段案例提取
        sample_cases = read_validated_sample_cases(
            sample_report=report,
            original_path=paths["original_path"],
            reference_path=paths["reference_path"],
            corrected_dir=paths["corrected_dir"],
            log_dir=paths["log_dir"],
        )

        # 每个片段必须具备完整六组案例
        if set(sample_cases) != set(grouped_cases):
            raise ValueError(
                f"{sample} 的校正组案例不完整"
            )

        # 建立当前片段各组运行标识映射
        run_ids = {
            row["group"]: row["run_id"]
            for row in report["groups"]
            if row["group"] != "B0"
        }

        for group in grouped_cases:

            cases = sample_cases[group]

            for position, case in enumerate(
                cases,
                start=1,
            ):

                # 核对案例来源
                if (
                    case["sample"] != sample
                    or case["group"] != group
                    or case["run_id"] != run_ids[group]
                ):
                    raise ValueError(
                        f"{sample} {group} 的案例来源不一致"
                    )

                # 确保案例按照原始字幕顺序排列
                if case["position"] != position:
                    raise ValueError(
                        f"{sample} {group} 的案例位置不一致"
                    )

                # 片段、实验组及字幕编号共同确定唯一案例
                case_key = (
                    sample,
                    group,
                    case["subtitle_index"],
                )

                if case_key in seen_cases:
                    raise ValueError(
                        f"存在重复字幕案例：{case_key}"
                    )

                seen_cases.add(case_key)

                # 收集模型标识及缺失数量
                response_model = case["response_model"]

                if response_model is None:
                    unknown_model_count += 1

                else:
                    actual_models.add(
                        response_model
                    )

            # 将不同片段的同组案例合并
            grouped_cases[group].extend(
                cases
            )

    # 跨片段逐组复核原始统计量
    for group, cases in grouped_cases.items():

        validate_case_statistics(
            group=group,
            cases=cases,
            expected_counts=expected_counts[group],
        )

    # 核对跨片段实际返回模型
    if actual_models != set(metadata["response_models"]):
        raise ValueError(
            "跨片段案例实际返回模型与质量报告不一致"
        )

    # 核对模型缺失数量
    if (
        unknown_model_count
        != metadata["unknown_response_model_count"]
    ):
        raise ValueError(
            "跨片段案例返回模型缺失数量与质量报告不一致"
        )

    # 将六组案例按固定顺序合并为普通列表
    all_cases = []

    for group in grouped_cases:

        all_cases.extend(
            grouped_cases[group]
        )

    # 复核全部案例数量
    expected_total = sum(
        expected_counts[group]["subtitle_count"]
        for group in grouped_cases
    )

    if (
        len(all_cases) != expected_total  # len(all_cases)：合并后的案例总数
        or len(seen_cases) != expected_total  # len(seen_cases)：去重后的案例数
    ):
        raise ValueError(
            "跨片段案例总数与质量报告不一致"
        )

    return all_cases, corpus_report


def read_corpus_cases(
    manifest_path: Path,
) -> list[dict]:
    """读取并校验多个影视片段的全部字幕案例"""

    cases, _ = read_corpus_case_data(
        manifest_path
    )

    return cases  # 只返回案例列表不返回元数据


def validate_case_filter(
    *,
    values: list[str] | None,
    allowed: set[str],
    field: str,
) -> set[str] | None:
    """校验案例筛选条件，并转换为集合"""

    # None表示该维度不进行筛选
    if values is None:
        return None

    # 明确拒绝空列表和非法参数类型
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"{field} 必须是非空字符串列表"
        )

    selected = set()

    for value in values:

        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            raise ValueError(
                f"{field} 包含无效筛选值"
            )

        # 防止不存在的片段、实验组或分类被静默忽略
        # allowed 是允许值集合（如合法片段名、组名、分类名）
        if value not in allowed:
            raise ValueError(
                f"{field} 包含未知筛选值：{value}"
            )

        # 用集合收集，若列表里有重复值则自动去重
        selected.add(value)

    return selected


def filter_cases(
    cases: list[dict],
    *,
    samples: list[str] | None = None,
    groups: list[str] | None = None,
    categories: list[str] | None = None,
    improved: bool | None = None,
) -> list[dict]:
    """对已校验的字幕案例进行多条件筛选"""

    if not isinstance(cases, list):
        raise ValueError(
            "待筛选案例必须是列表"
        )

    # 校验改善情况筛选开关
    if improved is not None and type(improved) is not bool:
        raise ValueError(
            "improved 必须是布尔值或None"
        )

    # 收集当前案例中存在的片段名称
    available_samples = {
        case["sample"]
        for case in cases
    }

    # 允许筛选的六个模型校正组
    available_groups = {
        group
        for group in GROUPS
        if group != "B0"
    }

    # 校验片段筛选条件
    selected_samples = validate_case_filter(
        values=samples,
        allowed=available_samples,
        field="samples",
    )

    # 校验实验组筛选条件
    selected_groups = validate_case_filter(
        values=groups,
        allowed=available_groups,
        field="groups",
    )

    # 校验案例分类筛选条件
    selected_categories = validate_case_filter(
        values=categories,
        allowed=set(CASE_CATEGORIES),
        field="categories",
    )

    selected_cases = []

    for case in cases:

        # 按影视片段进行筛选
        if (
            selected_samples is not None
            and case["sample"] not in selected_samples
        ):
            continue

        # 按实验组进行筛选
        if (
            selected_groups is not None
            and case["group"] not in selected_groups
        ):
            continue

        # 按案例分类进行筛选
        if (
            selected_categories is not None
            and case["category"] not in selected_categories
        ):
            continue

        # 按是否成功改善进行筛选
        if (
            improved is not None  # improved 为 None → 不筛选
            and case["improved"] is not improved
        ):
            continue

        # 保留全部满足条件的案例
        # 浅拷贝：返回新对象，但内层嵌套对象共享，修改内层嵌套对象会影响原对象，深拷贝则不会
        # 深拷贝：返回新对象，内层嵌套对象也递归复制，完全独立
        selected_cases.append(case.copy())  # 用浅拷贝即可防止后续对筛选结果中的字段进行修改时，意外改变原始案例列表中的内容

    return selected_cases


def get_case_implementation_hashes() -> dict[str, str]:
    """计算案例分类、读取及导出相关源码的SHA-256摘要"""

    return {
        name: sha256(
            (PROJECT_ROOT / name).read_bytes()
        ).hexdigest()
        for name in CASE_FILES
    }


def build_case_report(
    manifest_path: Path,
    *,
    samples: list[str] | None = None,
    groups: list[str] | None = None,
    categories: list[str] | None = None,
    improved: bool | None = None,
) -> dict:
    """生成包含实验来源、筛选条件及逐条案例的完整报告"""

    # 读取并校验全部实验产物
    all_cases, corpus_report = read_corpus_case_data(
        manifest_path
    )

    # 完成全部校验后再执行筛选
    selected_cases = filter_cases(
        all_cases,
        samples=samples,
        groups=groups,
        categories=categories,
        improved=improved,
    )

    # 记录实际使用的筛选条件
    filters = {
        "samples": (
            sorted(set(samples))  # 集合去重 + 排序
            if samples is not None
            else None  # 记录 None 不筛选
        ),

        "groups": (
            sorted(set(groups))
            if groups is not None
            else None
        ),

        "categories": (
            sorted(set(categories))
            if categories is not None
            else None
        ),

        "improved": improved,  # 为布尔值，故直接赋值不做去重排序处理
    }

    # 汇总筛选后的七种案例分类
    category_counts = summarize_case_categories(
        selected_cases
    )

    # 统计筛选结果中各实验组的案例数量
    group_counts = {
        group: 0
        for group in GROUPS
        if group != "B0"
    }

    # 统计筛选结果中各片段的案例数量
    sample_counts = {
        item["sample"]: 0
        for item in corpus_report["samples"]
    }

    # 单独记录筛选结果中的模型信息缺失数量
    unknown_model_count = 0

    for case in selected_cases:

        group_counts[case["group"]] += 1

        sample_counts[case["sample"]] += 1

        if case["response_model"] is None:
            unknown_model_count += 1

    selected_count = len(selected_cases)

    # 三种统计方式得到的数量应当一致
    if not (
        sum(category_counts.values())  # 七类计数之和
        == sum(group_counts.values())  # 六组计数之和
        == sum(sample_counts.values())  # 各片段计数之和
        == selected_count
    ):
        raise ValueError(
            "筛选后的案例数量统计不一致"
        )

    return {
        "report_type": "subtitle_cases",

        "schema_version": CASE_SCHEMA_VERSION,

        # 完整实验来源及原始质量报告
        "source": corpus_report,

        # 案例处理源码摘要
        "case_implementation_sha256": (
            get_case_implementation_hashes()
        ),

        # 本次筛选配置
        "filters": filters,

        # 筛选前后案例数量
        "total_case_count": len(all_cases),

        "selected_case_count": selected_count,

        # 筛选后的分类、实验组及片段数量
        "category_counts": category_counts,

        "group_counts": group_counts,

        "sample_counts": sample_counts,

        # 筛选后的返回模型信息
        "selected_unknown_response_model_count": (
            unknown_model_count
        ),

        "selected_response_model_complete": (
            unknown_model_count == 0
        ),

        # 实际导出的逐条案例
        "cases": selected_cases,
    }


def prepare_csv_value(value):
    """将案例字段转换为适合CSV人工查看的值"""

    # 缺失信息在CSV中显示为空单元格
    if value is None:
        return ""  # CSV 没有 None 概念，空字符串最自然

    # 保留布尔值的明确含义
    if type(value) is bool:
        return "True" if value else "False"

    # 数字保持原有形式
    if not isinstance(value, str):
        return value

    # 防止部分文本被电子表格解释为公式
    stripped = value.lstrip()  # 去掉左侧空白，用于判断去掉空白后是否以危险字符开头

    if (
        stripped.startswith(("=", "+", "-", "@"))  # 这些符号可能会被电子表格解释为公式
        or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value  # 在值前加单引号，电子表格会把开头的单元格当纯文本，不解析公式

    return value


def write_case_json(
    report: dict,
    output_path: Path,
) -> None:
    """将完整案例报告写入JSON文件，禁止覆盖已有文件"""

    # 先完成序列化，确保数据可以正常转换为JSON
    content = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    output_path.parent.mkdir(
        parents=True,  # 递归创建父目录
        exist_ok=True,  # 已存在不报错
    )

    # x模式要求目标文件不存在，否则抛出异常
    # with 块结束自动关闭文件，异常时也关闭
    with output_path.open(
        "x",  # 独占创建
        encoding="utf-8",
    ) as file:

        file.write(content + "\n")


def write_case_csv(
    report: dict,
    output_path: Path,
) -> None:
    """将选中的逐条案例写入CSV文件"""

    cases = report["cases"]

    # 写入前检查全部案例字段
    expected_fields = set(CASE_CSV_FIELDS)

    for position, case in enumerate(
        cases,
        start=1,
    ):

        if not isinstance(case, dict):
            raise ValueError(
                f"第 {position} 条案例必须是字典"
            )

        if set(case) != expected_fields:
            raise ValueError(
                f"第 {position} 条案例字段与CSV表头不一致"
            )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8-sig",
        newline="",  # 避免文件系统文本换行转换与 CSV 模块自身的换行处理发生冲突
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CASE_CSV_FIELDS,
            quoting=csv.QUOTE_ALL,  # 所有字段加引号
            extrasaction="raise",  # 行里面有fieldnames之外的键 → 抛 ValueError
        )

        # 即使没有符合条件的案例也保留表头
        writer.writeheader()

        for case in cases:

            row = {
                field: prepare_csv_value(
                    case[field]
                )
                for field in CASE_CSV_FIELDS
            }

            writer.writerow(row)  # 按 fieldnames 顺序写入一行，每个值由 DictWriter 转成字符串


def main(
    argv: list[str] | None = None,
) -> None:
    """通过命令行筛选并导出字幕校正典型案例"""

    parser = argparse.ArgumentParser(
        description="筛选并导出跨片段字幕校正典型案例"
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
        help="输出文件路径，支持.json或.csv，省略时输出JSON到终端",
    )

    parser.add_argument(
        "--samples",
        nargs="+",
        action="extend",
        help="筛选一个或多个影视片段",
    )

    parser.add_argument(
        "--groups",
        nargs="+",  # 当前参数至少要一个或多个值
        action="extend",  # 多次传入时累积到同一列表
        choices=[
            group
            for group in GROUPS
            if group != "B0"
        ],
        help="筛选一个或多个模型校正组",
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        action="extend",
        choices=CASE_CATEGORIES,  # 不设 choices：片段名动态，运行时从案例收集
        help="筛选一种或多种案例分类",
    )

    # 成功改善与未改善两种条件互斥
    improvement_group = parser.add_mutually_exclusive_group()

    improvement_group.add_argument(
        "--improved",
        dest="improved",  # 用 dest 统一属性名
        action="store_true",
        help="仅保留编辑距离减小的案例",
    )

    improvement_group.add_argument(
        "--no-improved",
        dest="improved",
        action="store_false",
        help="仅保留编辑距离没有减小的案例",
    )

    parser.set_defaults(
        improved=None
    )

    args = parser.parse_args(argv)  # 解析argv

    # 提前检查输出文件扩展名
    if args.output is not None:

        if args.output.suffix.lower() not in (
            ".json",
            ".csv",
        ):
            parser.error(
                "输出文件必须使用.json或.csv扩展名"
            )

        if args.output.exists():
            parser.error(
                f"输出文件已存在，禁止覆盖：{args.output}"
            )

    try:

        # 生成完整案例报告
        report = build_case_report(
            args.manifest,
            samples=args.samples,
            groups=args.groups,
            categories=args.categories,
            improved=args.improved,
        )

        # 省略输出路径时直接打印JSON
        if args.output is None:

            print(
                json.dumps(
                    report,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
            )

        elif args.output.suffix.lower() == ".json":

            write_case_json(
                report,
                args.output,
            )

        else:

            write_case_csv(
                report,
                args.output,
            )

    except (
        OSError,
        ValueError,
        csv.Error,
        SRTParseError,
    ) as error:

        parser.error(str(error))


if __name__ == "__main__":
    main()