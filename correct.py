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
    args = parser.parse_args(argv)

    if args.window_size < 0:
        parser.error("--window-size 不能小于 0")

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
            if log_path.exists():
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

            log_path.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建目录，parents=True 表示递归创建父目录，exist_ok=True 表示如果目录已存在就不报错
            with run_config_path.open("x", encoding="utf-8") as run_file:  # x表示只在文件不存在时创建
                json.dump(run_config, run_file, ensure_ascii=False, indent=2)
                run_file.write("\n")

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