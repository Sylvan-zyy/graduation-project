from hashlib import sha256
from src.llm_client import load_deepseek_config

import argparse
import json
from pathlib import Path

from srt import SRTParseError

from src.correction_engine import correct_srt_file
from src.evaluator import summarize_api_usage


# main(argv) 让测试可以直接传入模拟参数
def main(argv: list[str] | None = None) -> None:
    # 如果 argv 是 None，就从命令行读取参数；否则就使用传入的参数列表
    # 在终端运行时，argv会读取并解析命令行参数；在测试时，argv可以传入模拟参数列表
    parser = argparse.ArgumentParser(description="批量校正 SRT 字幕")
    parser.add_argument("--input", required=True, help="原始 SRT 文件")
    parser.add_argument("--output", required=True, help="校正后的 SRT 文件")
    parser.add_argument("--window-size", type=int, default=3, help="前后各取几条字幕")
    parser.add_argument("--prompt-type", choices=("normal", "minimal"), default="normal")
    parser.add_argument("--log-path", help="本次校正的 JSONL 日志路径")
    parser.add_argument("--resume", action="store_true", help="校验运行配置后从已有日志续跑")  # resume参数是一个布尔值，表示是否从已有日志续跑，store_true表示如果命令行中出现了--resume选项，就把args.resume设置为True，否则为False
    args = parser.parse_args(argv)

    if args.window_size < 0:
        parser.error("--window-size 不能小于 0")
    if args.resume and args.log_path is None:
        parser.error("--resume 必须与 --log-path 一起使用")

    input_path = Path(args.input)
    output_path = Path(args.output)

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

            run_config_path = log_path.with_name(log_path.name + ".run.json")  # with_name() 把最后一段文件名换掉
            if run_config_path.resolve() in (input_path.resolve(), output_path.resolve()):
                parser.error("运行配置路径必须与输入和输出路径不同")

            config = load_deepseek_config()
            source_dir = Path(__file__).resolve().parent / "src"
            source_files = (
                "subtitle_io.py",
                "context_manager.py",
                "prompt_builder.py",
                "correction_engine.py",
                "llm_client.py",
            )
            run_config = {
                "input_sha256": sha256(input_path.read_bytes()).hexdigest(),  # read_bytes() 读取整个文件的字节内容，sha256() 计算 SHA-256 哈希值，hexdigest() 返回十六进制字符串
                "window_size": args.window_size,
                "prompt_type": args.prompt_type,
                "model": config["model"],
                "endpoint_sha256": sha256(config["base_url"].encode("utf-8")).hexdigest(),
                "implementation_sha256": {
                    name: sha256((source_dir / name).read_bytes()).hexdigest()
                    for name in source_files
                },
            }

            if args.resume:  # 如果传了 → True → 走续跑分支
                if not run_config_path.is_file():
                    parser.error("续跑需要对应的运行配置文件（.run.json）")
                saved_config = json.loads(run_config_path.read_text(encoding="utf-8"))  # read_text() 读取整个文件的文本内容，json.loads() 把 JSON 文本解析成字典
                if saved_config != run_config:
                    parser.error("续跑配置与原运行不一致，请使用新的日志路径")
            else:  # 如果没传 → False → 走新建分支
                log_path.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建目录，parents=True 表示如果父目录不存在就创建，exist_ok=True 表示如果目录已存在就不报错
                with run_config_path.open("x", encoding="utf-8") as run_file:  # open("x") 以独占模式打开文件，如果文件已存在就报错
                    json.dump(run_config, run_file, ensure_ascii=False, indent=2)  # dump() 把字典写入文件，dumps() 把字典转换成 JSON 字符串

        results = correct_srt_file(
            input_path=args.input,
            output_path=args.output,
            window_size=args.window_size,
            prompt_type=args.prompt_type,
            log_path=args.log_path,
        )
        report = {
            "subtitle_count": len(results),
            "failed_subtitle_count": sum(
                result.get("failed") is True for result in results
            ),
            "api_usage": summarize_api_usage(results),
        }
    except (OSError, ValueError, RuntimeError, SRTParseError) as error:
        parser.error(str(error))

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()