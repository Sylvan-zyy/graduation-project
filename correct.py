import subprocess
from datetime import datetime, timezone
from time import perf_counter

from src.result_logger import append_result_log

from uuid import uuid4
from src.experiment_config import (
    GROUPS,
    REQUEST_OPTIONS,
    REQUEST_TIMEOUT_SECONDS,
)

from hashlib import sha256
from src.llm_client import load_deepseek_config

import argparse
import json
from pathlib import Path

from srt import SRTParseError

from src.correction_engine import correct_srt_file
from src.evaluator import summarize_api_usage

# Path(__file__)将当前模块的文件路径转换为Path对象，.resolve()将其解析为绝对路径，.parent获取其父目录
PROJECT_ROOT = Path(__file__).resolve().parent

IMPLEMENTATION_FILES = (
    "correct.py",
    "src/subtitle_io.py",
    "src/context_manager.py",
    "src/prompt_builder.py",
    "src/correction_engine.py",
    "src/llm_client.py",
    "src/experiment_config.py",
    "src/result_logger.py",
    "src/cache_manager.py",
)

def read_git_version() -> dict:
    """读取当前 Git 提交版本及实验相关源码的修改状态"""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],  # rev-parse解析版本引用，--verify确保引用存在，不存在则报错，HEAD表示当前分支的最新提交
            cwd=PROJECT_ROOT,  # 指定当前工作目录为项目根目录，确保 Git 命令在正确的仓库中执行
            capture_output=True,  # 捕获终端输出，便于后续获取提交哈希值
            text=True,  # 将输出解码为字符串，而不是字节流，便于后续处理
            check=True,  # 命令执行失败时抛出异常
            timeout=5,
        )

        status = subprocess.run(  # subprocess.run() 检查指定文件的修改状态
            [
                "git",
                "status",
                "--porcelain",  # --porcelain 以易于解析的格式输出
                "--untracked-files=all",  # 显示所有未跟踪文件，包括新添加的文件和未添加到 Git 的文件
                "--",  # -- 指定后续参数为文件路径，避免与 Git 命令选项冲突
                *IMPLEMENTATION_FILES,  # 将文件路径展开为多个参数，确保 Git 只检查这些文件的修改状态
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

    except (OSError, subprocess.SubprocessError):
        return {
            "git_commit": None,
            "git_source_dirty": None,
        }

    return {
        "git_commit": commit.stdout.strip(),
        "git_source_dirty": bool(status.stdout.strip()),
    }

# main(argv) 让测试可以直接传入模拟参数
def main(argv: list[str] | None = None) -> None:
    # 如果 argv 是 None，就从命令行读取参数；否则就使用传入的参数列表
    # 在终端运行时，argv会读取并解析命令行参数；在测试时，argv可以传入模拟参数列表
    parser = argparse.ArgumentParser(description="批量校正 SRT 字幕")
    parser.add_argument("--input", required=True, help="原始 SRT 文件")
    parser.add_argument("--output", required=True, help="校正后的 SRT 文件")
    parser.add_argument(
        "--group",
        choices=[name for name in GROUPS if name != "B0"],
        help="按实验组选择窗口和提示类型。B0 直接使用原始 SRT。",
    )
    parser.add_argument("--window-size", type=int, help="前后各取几条字幕")
    parser.add_argument("--prompt-type", choices=("normal", "minimal"))
    parser.add_argument("--log-path", help="本次校正的 JSONL 日志路径")
    parser.add_argument("--resume", action="store_true", help="校验运行配置后从已有日志续跑")  # resume参数是一个布尔值，表示是否从已有日志续跑，store_true表示如果命令行中出现了--resume选项，就把args.resume设置为True，否则为False
    args = parser.parse_args(argv)

    if args.group is not None:
        if args.window_size is not None or args.prompt_type is not None:
            parser.error("--group 不能与 --window-size 或 --prompt-type 同时使用")
        args.window_size, args.prompt_type = GROUPS[args.group]  # GROUPS[args.group] 返回一个二元组 (window_size, prompt_type)，然后分别赋值给 args.window_size 和 args.prompt_type
    else:
        if args.window_size is None:
            args.window_size = 3
        if args.prompt_type is None:
            args.prompt_type = "normal"

    if args.window_size < 0:
        parser.error("--window-size 不能小于 0")
    if args.resume and args.log_path is None:
        parser.error("--resume 必须与 --log-path 一起使用")

    input_path = Path(args.input)
    output_path = Path(args.output)
    run_id = None
    timing_path = None

    try:
        if input_path.resolve() == output_path.resolve() or (  # .resolve() 把路径转成绝对路径并解析符号链接
            input_path.exists()
            and output_path.exists()
            and input_path.samefile(output_path)  # samefile() 检查两个路径是否指向同一个文件，前提是两个文件都存在
        ):
            parser.error("输入和输出必须使用不同文件")

        if args.log_path is not None:
            log_path = Path(args.log_path)
            if log_path.resolve() in (input_path.resolve(), output_path.resolve()):  # resolve() 把路径转成绝对路径并解析符号链接
                parser.error("日志路径必须与输入和输出路径不同")  # 若日志路径与输入或输出路径相同，可能覆盖原始文件字幕或输出文件校正结果
            if log_path.exists() and not args.resume:  # 如果日志文件已存在且没有指定续跑选项，就报错
                parser.error("日志文件已存在，请使用新的日志路径")

            run_config_path = log_path.with_name(log_path.name + ".run.json")  # with_name() 方法返回一个新的 Path 对象，其文件名为原文件名加上 ".run.json" 后缀，用于存储运行配置
            timing_path = log_path.with_name(
                log_path.name + ".timing.jsonl"
            )

            if timing_path.resolve() in (
                input_path.resolve(),
                output_path.resolve(),
                log_path.resolve(),
                run_config_path.resolve(),
            ):
                parser.error("计时日志路径必须与其他文件路径不同")

            if timing_path.exists() and not args.resume:
                parser.error("计时日志已存在，请使用新的日志路径")

            if run_config_path.resolve() in (input_path.resolve(), output_path.resolve()):
                parser.error("运行配置路径必须与输入和输出路径不同")

            config = load_deepseek_config()
            run_config = {
                "input_sha256": sha256(input_path.read_bytes()).hexdigest(),  # read_bytes() 读取整个文件的字节内容，sha256() 计算 SHA-256 哈希值，hexdigest() 返回十六进制字符串
                "window_size": args.window_size,
                "prompt_type": args.prompt_type,
                "model": config["model"],
                "request_options": REQUEST_OPTIONS,
                "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
                "endpoint_sha256": sha256(config["base_url"].encode("utf-8")).hexdigest(),
                "implementation_sha256": {
                    name: sha256(
                        (PROJECT_ROOT / name).read_bytes()  # PROJECT_ROOT / name 生成一个新的 Path 对象，表示项目根目录下的指定文件，read_bytes() 读取整个文件的字节内容
                    ).hexdigest()
                    for name in IMPLEMENTATION_FILES  # 计算每个实现文件的 SHA-256 哈希值，并生成一个字典，键为文件名，值为对应的哈希值
                },
            }

            if args.group is not None:
                run_config["group"] = args.group  # 如果指定了实验组，就把组名也记录在运行配置中

            if args.resume:
                if not run_config_path.is_file():
                    parser.error("续跑需要对应的运行配置文件（.run.json）")

                saved_config = json.loads(run_config_path.read_text(encoding="utf-8"))
                if not isinstance(saved_config, dict):
                    parser.error("运行配置必须是 JSON 对象")

                run_id = saved_config.get("run_id")
                if not isinstance(run_id, str) or not run_id.strip():
                    parser.error("运行配置缺少有效 run_id，请使用新的日志路径重新运行")

                run_config["run_id"] = run_id  # 把原来的 run_id 加入当前运行配置中，以便后续比较
                created_at = saved_config.get("created_at")  # 获取原来的创建时间，键不存在时返回 None

                if not isinstance(created_at, str) or not created_at.strip():
                    parser.error("运行配置缺少有效的创建时间")

                try:
                    created_time = datetime.fromisoformat(created_at)  # 将 ISO 格式的字符串解析为 datetime 对象，如果格式不正确会抛出 ValueError 异常
                except ValueError:
                    parser.error("运行配置中的创建时间格式无效")

                if created_time.tzinfo is None:
                    parser.error("运行配置中的创建时间缺少时区")

                run_config["created_at"] = created_at  # 从saved_config中获取的创建时间加入当前运行配置中，以便后续比较

                if (
                    "git_commit" not in saved_config
                    or "git_source_dirty" not in saved_config
                ):
                    parser.error("运行配置缺少 Git 版本信息")

                run_config["git_commit"] = saved_config["git_commit"]

                run_config["git_source_dirty"] = (
                    saved_config["git_source_dirty"]
                )

                if saved_config != run_config:
                    parser.error("续跑配置与原运行不一致，请使用新的日志路径")
            else:
                run_id = uuid4().hex
                run_config["run_id"] = run_id

                run_config.update(read_git_version())  # update会将另一个字典中的键值对加入当前字典

                run_config["created_at"] = datetime.now(  # 续跑时不需要更新创建时间，保持原来的时间，避免覆盖原来的运行配置
                    timezone.utc
                ).isoformat()
                log_path.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建目录，parents=True 表示如果父目录不存在就创建，exist_ok=True 表示如果目录已存在就不报错
                with run_config_path.open("x", encoding="utf-8") as run_file:
                    json.dump(run_config, run_file, ensure_ascii=False, indent=2)

        attempt_id = uuid4().hex  # 每次运行生成一个新的 attempt_id，用于区分不同的尝试，便于日志记录和分析

        if timing_path is not None:
            append_result_log(
                result={
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "event": "started",
                    "resume": args.resume,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                },
                file_path=str(timing_path),
            )

        start_time = perf_counter()
        status = "error"  # 记录运行状态，初始为 "error"，如果运行成功就改为 "completed"，如果中途被中断就改为 "interrupted"，如果部分失败就改为 "partial"

        try:  # 在 try 块中执行字幕校正操作，如果发生异常就跳到 except 块处理
            results = correct_srt_file(
                input_path=args.input,
                output_path=args.output,
                window_size=args.window_size,
                prompt_type=args.prompt_type,
                log_path=args.log_path,
                run_id=run_id,
            )

        except KeyboardInterrupt:
            status = "interrupted"
            raise

        else:
            if any(result.get("failed") is True for result in results):  # any() 函数检查结果列表中是否有任何一条记录的 "failed" 字段为 True，如果有就说明部分字幕校正失败
                status = "partial"
            else:
                status = "completed"

        finally:  # finally 块无论 try 块是否抛出异常都会执行，用于记录运行结束时间和状态
            elapsed_seconds = perf_counter() - start_time

            if timing_path is not None:
                append_result_log(
                    result={
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "event": "finished",
                        "status": status,
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "elapsed_seconds": elapsed_seconds,
                    },
                    file_path=str(timing_path),
                )
        report = {
            "subtitle_count": len(results),
            "failed_subtitle_count": sum(
                result.get("failed") is True for result in results
            ),
            "api_usage": summarize_api_usage(results),
            "elapsed_seconds": elapsed_seconds,
        }
    except (OSError, ValueError, RuntimeError, SRTParseError) as error:
        parser.error(str(error))

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()