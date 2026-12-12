from datetime import datetime, timezone
from copy import deepcopy

from srt import Subtitle, make_legal_content

from .context_manager import get_context
from .llm_client import request_correction
from .prompt_builder import SYSTEM_PROMPT, build_user_prompt

from .result_logger import (
    append_result_log,
    load_completed_results,
)
from .subtitle_io import load_srt, save_srt


def correct_single_subtitle(
    subtitles: list[Subtitle],
    current_index: int,
    window_size: int = 3,
    prompt_type: str = "normal",
    cache_path: str | None = None,
) -> dict[str, str | bool | int | float]:
    """结合上下文校正单条字幕，并返回校正结果字典"""
    context = get_context(
        subtitles=subtitles,
        current_index=current_index,
        window_size=window_size,
    )

    user_prompt = build_user_prompt(
        context=context,
        prompt_type=prompt_type,
    )

    result = request_correction(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        cache_path=cache_path,
    )

    original_text = subtitles[current_index].content  # 获取当前字幕的原始文本内容
    output_text = original_text if result.get("failed") else result["corrected_text"]  # 如果校正失败，则使用原始文本作为输出文本，否则使用校正后的文本

    if not isinstance(output_text, str):
        raise TypeError("corrected_text 必须是字符串")

    output_text = output_text.replace("\r\n", "\n").replace("\r", "\n")  # 将输出文本中的回车换行符统一替换为换行符，确保文本格式一致
    corrected_text = make_legal_content(output_text.strip("\n"))

    return {
        "subtitle_index": subtitles[current_index].index,
        "original_text": original_text,
        "window_size": window_size,
        "prompt_type": prompt_type,
        **result,
        "position": current_index + 1,  # 当前字幕在列表中的位置，从 1 开始计数，而current_index 是从 0 开始的索引，所以加 1
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "corrected_text": corrected_text,
        "changed": corrected_text != original_text,
    }


def correct_all_subtitles(
    subtitles: list[Subtitle],
    window_size: int = 3,
    prompt_type: str = "normal",
    cache_path: str | None = None,
    log_path: str | None = None,
    run_id: str | None = None,
) -> tuple[
    list[Subtitle],
    list[dict[str, str | bool | int | float]],
]:
    """校正所有字幕，并返回校正后的字幕列表和结果字典列表"""
    expected_records = {}
    for position, subtitle in enumerate(subtitles, start=1):  # enumerate() 会返回一个二元组(索引序号，元素)
        index = subtitle.index  # index 是字幕的实际编号，与列表索引不同
        if index is None:
            raise ValueError(f"第 {position} 条字幕缺少编号")
        if index in expected_records:
            raise ValueError(f"第 {position} 条字幕的编号 {index} 重复")
        expected_records[index] = {  # 把右边字典作为左边字典键的值，键是字幕编号，值是一个字典，包含原始文本、窗口大小和提示类型
            "original_text": subtitle.content,
            "window_size": window_size,
            "prompt_type": prompt_type,
            "run_id": run_id,
        }

    corrected_subtitles = deepcopy(subtitles)
    results = []
    completed_results = (
        load_completed_results(log_path, expected_records=expected_records)  # 条件表达式(三元表达式)
        if log_path is not None  # 如果 log_path 不为 None，就调用 load_completed_results() 读取已完成的结果，并传入预期的记录 expected_records 进行核对
        else {}
    )

    # range()生成 0, 1, 2, ... 的索引序列
    for current_index in range(len(subtitles)): 
        # 获取当前字幕的原始编号,subtitle_index 是字幕的实际编号，而 current_index 是列表中的索引
        subtitle_index = subtitles[current_index].index

        # 断点续传,跳过已经校正过的字幕，只处理新的字幕
        if subtitle_index in completed_results:
            result = {
                **completed_results[subtitle_index],  # **会把历史记录里的字段复制到一个新字典，然后给本轮返回的结果加上标记
                "from_log": True,
            }
        else:
            result = correct_single_subtitle(
                subtitles=subtitles,
                current_index=current_index,
                window_size=window_size,
                prompt_type=prompt_type,
                cache_path=cache_path,
        )
            if run_id is not None:
                result["run_id"] = run_id

        corrected_text = result["corrected_text"]
        if not isinstance(corrected_text, str):
            raise TypeError("corrected_text 必须是字符串")

        corrected_subtitles[current_index].content = corrected_text
        results.append(result)

        # 如果指定了日志路径，并且当前字幕编号不在已完成的结果中，就把本轮的校正结果追加到日志文件中
        if log_path is not None and subtitle_index not in completed_results:
            append_result_log(
                result=result,
                file_path=log_path,
            )

        if result.get("stop_batch") is True:
            raise RuntimeError(
                f"字幕 {subtitle_index} 校正失败：{result['reason']}"
            )

    return corrected_subtitles, results


def correct_srt_file(
    input_path: str,
    output_path: str,
    window_size: int = 3,
    prompt_type: str = "normal",
    cache_path: str | None = None,
    log_path: str | None = None,
    run_id: str | None = None,
) -> list[dict[str, str | bool | int | float]]:
    """读取、校正并保存一个完整的 SRT 文件。"""
    subtitles = load_srt(input_path)

    corrected_subtitles, results = correct_all_subtitles(
        subtitles=subtitles,
        window_size=window_size,
        prompt_type=prompt_type,
        cache_path=cache_path,
        log_path=log_path,
        run_id=run_id,
    )

    save_srt(
        subtitles=corrected_subtitles,
        file_path=output_path,
    )

    return results