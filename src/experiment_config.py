import argparse

# 元组依次表示：前后各取几条原始字幕、使用哪种提示。
GROUPS = {
    "B0": (None, None),  # B0 是原始字幕基线，读取原始ASR，不进行任何校正，保留原始识别结果
    "B1": (0, "normal"),  # 只把当前字幕交给模型，与B0区别在于 B1 会进行校正，B0 不会
    "C1": (1, "normal"),
    "C3": (3, "normal"),  # C3 是普通校正提示的最大窗口大小，加入前后文各最多 3 条字幕
    "M0": (0, "minimal"),  # 最小修改提示
    "M1": (1, "minimal"),
    "M3": (3, "minimal"),
}

# 开发阶段试用的主评分规则：统一全半角标点。
NORMALIZE_PUNCTUATION_WIDTH = True

# 所有实验组共用的模型请求参数
REQUEST_OPTIONS = {
    "temperature": 0,  # 温度为 0，表示模型输出更确定的结果减少随机性，温度越高模型输出越随机
    "max_tokens": 512,
    "response_format": {"type": "json_object"},
    "extra_body": {
        "thinking": {"type": "disabled"},  # thinking 模式禁用，避免模型在输出中加入思考过程的内容
    },
}

# API 请求超时时间，单位为秒
REQUEST_TIMEOUT_SECONDS = 30.0

def add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--normalize-punctuation-width",
        action=argparse.BooleanOptionalAction,  # BooleanOptionalAction 让 --normalize-punctuation-width 和 --no-normalize-punctuation-width 都可用，前者设置为 True，后者设置为 False
        default=NORMALIZE_PUNCTUATION_WIDTH,
        help="评分前统一参考、原始和校正字幕的全半角标点",
    )