from .experiment_config import (
    REQUEST_OPTIONS,
    REQUEST_TIMEOUT_SECONDS,
)

import json,os,time

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
)

from .cache_manager import build_cache_key, load_cache, save_cache

class DeepSeekRequestError(RuntimeError):  # 继承 RuntimeError
    """DeepSeek 请求最终失败"""

    def __init__(self, message: str, *, stop_batch: bool = False):  # stop_batch 参数表示是否停止批处理，False只标记这条失败，继续处理下一条
        super().__init__(message)  # super() 调用父类的构造函数，传入 message 参数，等价于 RuntimeError.__init__(self, message)
        self.stop_batch = stop_batch  # 设置子类属性


class DeepSeekTimeoutError(DeepSeekRequestError):  # 继承 DeepSeekRequestError，直接复用父类的 (message, *, stop_batch=False)
    """DeepSeek 请求超时。"""

def load_deepseek_config() -> dict[str, str]:
    """从 .env 文件中读取 DeepSeek API 配置。"""
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("未找到 DEEPSEEK_API_KEY，请检查 .env 文件")

    return {
        "api_key": api_key,
        "base_url": os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        ),
        "model": os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-v4-flash",
        ),
    }


def create_deepseek_client() -> OpenAI:
    """根据环境配置创建 DeepSeek 客户端"""
    config = load_deepseek_config()

    return OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"],
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def request_json_completion(system_prompt: str, user_prompt: str):
    """请求 DeepSeek，并要求返回 JSON 格式"""
    config = load_deepseek_config()
    client = create_deepseek_client()

    try:
        return client.chat.completions.create(  # 调用 DeepSeek API 的 chat.completions.create() 方法，传入系统提示和用户提示，返回一个响应对象
            model=config["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **REQUEST_OPTIONS,  # 解包 REQUEST_OPTIONS 字典，传入额外的请求参数，如温度、最大 token 数等
        )
    except APITimeoutError as exc:
        raise DeepSeekTimeoutError("DeepSeek API 请求超时") from exc

    except APIConnectionError as exc:
        raise DeepSeekRequestError("DeepSeek API 网络连接失败") from exc

    except APIStatusError as exc:
        status = exc.status_code  # status_code 是 HTTP 响应状态码，4xx 表示客户端错误，5xx 表示服务器错误

        retryable = (
            status in (408, 409, 429)
            or 500 <= status < 600
        )

        if exc.code == "insufficient_quota":  # insufficient_quota 表示 DeepSeek API 配额不足，无法继续请求
            retryable = False

        raise DeepSeekRequestError(
            f"DeepSeek API 请求失败（HTTP {status}）",
            stop_batch=not retryable,
        ) from exc

    except OpenAIError as exc:  # OpenAIError 是 openai 库的通用异常类，捕获所有未被上述特定异常捕获的错误
        raise DeepSeekRequestError(
            "DeepSeek API 请求失败",
            stop_batch=True,
        ) from exc
    

def parse_correction_result(
    content: str | None,
) -> dict[str, str | bool]:
    """解析模型返回的字幕校正 JSON"""
    if not content or not content.strip():  # strip()去掉首尾空白字符
        raise ValueError("模型返回内容为空")

    try:
        data = json.loads(content)  # dumps把字典变成JSON字符串，解析函数用loads把JSON字符串读回Python对象
    except json.JSONDecodeError as exc:
        raise ValueError("模型返回的内容不是有效 JSON") from exc

    if not isinstance(data, dict):
        raise ValueError("模型返回的 JSON 必须是对象")

    for field in ("corrected_text", "changed", "reason"):
        if field not in data:
            raise ValueError(f"模型返回缺少字段：{field}")

    corrected_text = data["corrected_text"]
    changed = data["changed"]
    reason = data["reason"]

    if not isinstance(corrected_text, str) or not corrected_text.strip():
        raise ValueError("corrected_text 必须是非空字符串")
    if not isinstance(changed, bool):
        raise ValueError("changed 必须是布尔值")
    if not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")

    return {
        "corrected_text": corrected_text,
        "changed": changed,
        "reason": reason,
    }


def request_correction(
    system_prompt: str,
    user_prompt: str,
    cache_path: str | None = None,
) -> dict[str, str | bool | int | float]:
    """请求字幕校正，并返回校正结果与用量指标"""
    cache: dict[str, dict] = {}
    cache_key = None

    if cache_path is not None:
        config = load_deepseek_config()
        cache = load_cache(cache_path)
        cache_key = build_cache_key(
            model=config["model"],
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        cached_result = cache.get(cache_key)
        if cached_result is not None:
            return {
                **cached_result,
                "from_cache": True,
            }

        
    start_time = time.perf_counter()

    try:
        response = request_json_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    except DeepSeekRequestError as error:
        return {
            "failed": True,  # 标记请求失败
            "reason": str(error),  # 将异常信息转换为字符串，作为失败原因
            "stop_batch": error.stop_batch,  # 标记是否停止批处理，True表示停止，False表示继续
            "usage_unknown": True,
            "processing_time_seconds": time.perf_counter() - start_time,  # 计算请求处理时间，单位为秒
            "from_cache": False,
        }

    processing_time = time.perf_counter() - start_time

    choice = response.choices[0] if response.choices else None  # response.choices 是一个列表，包含模型生成的所有候选响应，取第一个候选响应作为最终结果，如果没有候选响应则返回 None
    content = choice.message.content if choice is not None else None
    usage = response.usage

    response_model = getattr(response, "model", None)  # getattr() 函数用于获取对象的属性值，如果属性不存在则返回 None，这里获取 response 对象的 model 属性，表示使用的模型名称
    finish_reason = getattr(choice, "finish_reason", None)

    result: dict[str, str | bool | int | float] = {
        "processing_time_seconds": processing_time,
        "from_cache": False,
    }
    if isinstance(response_model, str) and response_model.strip():
        result["response_model"] = response_model

    if isinstance(finish_reason, str) and finish_reason.strip():
        result["finish_reason"] = finish_reason
    if usage is not None:
        result.update(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )
    else:
        result["usage_unknown"] = True

    try:
        correction = parse_correction_result(content)
    except ValueError as error:
        return {**result, "failed": True, "reason": str(error)}

    result.update(correction)

    if cache_path is not None and cache_key is not None:
        cache[cache_key] = result
        save_cache(
            cache=cache,
            file_path=cache_path,
    )

    return result