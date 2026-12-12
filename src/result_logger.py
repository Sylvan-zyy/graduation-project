import json
from pathlib import Path


def append_result_log(
    result: dict,
    file_path: str,
) -> None:
    """把一条校正结果追加到 JSON Lines 日志。"""
    log_path = Path(file_path)
    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_line = json.dumps(
        result,
        ensure_ascii=False,  # 保留中文，不转成\uXXXX
    )

    # with ... as ... 自动管理文件打开/关闭
    with log_path.open(
        mode="a",  # 追加模式（append）在文件末尾写入，不覆盖已有内容
        encoding="utf-8",
    ) as log_file:
        log_file.write(json_line + "\n")


def load_result_log(file_path: str) -> list[dict]:
    """读取 JSON Lines 日志；文件不存在时返回空列表"""
    log_path = Path(file_path)

    if not log_path.exists():
        return []

    records = []

    with log_path.open(
        mode="r",
        encoding="utf-8",
    ) as log_file:
        for line in log_file:
            if line.strip():  # 跳过空行（只有空格或换行）
                records.append(
                    json.loads(line)  # 把每行JSON字符串解析成字典
                )

    return records        


def load_completed_results(
    file_path: str,
    *,
    expected_records: dict[int, dict] | None = None,
) -> dict[int, dict]:
    """从日志文件读取并筛选已经完成的校正结果"""
    records = load_result_log(file_path)

    return select_completed_results(
        records,
        expected_records=expected_records,
    )


def select_completed_results(
    records: list[dict],
    *,
    expected_records: dict[int, dict] | None = None,
) -> dict[int, dict]:
    """从已有日志记录中筛选通过校验的成功结果"""
    completed_results = {}

    for number, record in enumerate(records, start=1):  # enumerate() 会返回一个二元组(索引序号，元素)
        if not isinstance(record, dict):
            raise ValueError(f"日志第 {number} 条记录必须是 JSON 对象")

        index = record.get("subtitle_index")

        if expected_records is not None:
            if type(index) is not int or index not in expected_records:
                raise ValueError(f"日志第 {number} 条记录的字幕编号无效：{index}")

            for field, expected in expected_records[index].items():  # items() 返回一个可迭代的 (键, 值) 元组序列
                actual = record.get(field)
                if type(actual) is not type(expected) or actual != expected:
                    raise ValueError(
                        f"日志第 {number} 条记录（字幕 {index}）的 {field} "
                        "与本次运行不一致"
                    )

        if record.get("failed") is True:
            continue  # 失败的记录不计入已完成结果，跳过不加入completed_results，续跑时会重新尝试校正

        if expected_records is not None and not isinstance(
            record.get("corrected_text"), str
        ):
            raise ValueError(f"日志第 {number} 条成功记录缺少有效的 corrected_text")

        if isinstance(index, int):
            completed_results[index] = record  # 键是字幕编号，值是对应的日志记录，区别上面的number是日志行号

    return completed_results