from types import SimpleNamespace
import pytest

import json
from unittest.mock import patch


def test_correct_cli_passes_options_and_reports_usage(capsys, tmp_path):  # capsys 用来读取程序打印的 JSON
    from correct import main
    log_path = str(tmp_path / "sample_b1.jsonl")

    input_path = tmp_path / "input.srt"
    input_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n测试字幕。\n\n",
        encoding="utf-8",
    )

    results = [
        {
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "total_tokens": 100,
            "processing_time_seconds": 0.25,
        },
        {
            "failed": True,
            "usage_unknown": True,
            "processing_time_seconds": 0.5,
        },
    ]

    with (
        patch(
            "correct.load_deepseek_config",
            return_value={"model": "test-model", "base_url": "https://example.invalid"},
        ),
        patch(
            "correct.read_git_version",
            return_value={
                "git_commit": "a" * 40,
                "git_source_dirty": True,
            },
        ),
        patch("correct.correct_srt_file", return_value=results) as mock_correct,
    ):
        # 把命令行参数传递给 main 函数
        main([
            "--input", str(input_path),
            "--output", "output.srt",
            "--window-size", "1",
            "--prompt-type", "minimal",
            "--log-path", log_path,
        ])

    config_path = tmp_path / "sample_b1.jsonl.run.json"
    run_config = json.loads(config_path.read_text(encoding="utf-8"))

    mock_correct.assert_called_once_with(
        input_path=str(input_path),
        output_path="output.srt",
        window_size=1,
        prompt_type="minimal",
        log_path=log_path,
        run_id=run_config["run_id"],
    )

    # capsys 用来捕获终端输出，.readouterr().out取出 main() 打印到标准输出的文本，json.loads()再把 JSON 文本解析成字典
    report = json.loads(capsys.readouterr().out)
    assert report["subtitle_count"] == 2
    assert report["failed_subtitle_count"] == 1
    assert report["api_usage"]["total_tokens"] == 100  # 两次字典取值，先取出 api_usage子字典，再从子字典取 total_tokens
    assert report["api_usage"]["unknown_usage_count"] == 1

    assert run_config["model"] == "test-model"
    assert run_config["window_size"] == 1
    assert run_config["prompt_type"] == "minimal"
    assert len(run_config["input_sha256"]) == 64

    assert run_config["git_commit"] == "a" * 40
    assert run_config["git_source_dirty"] is True

    hashes = run_config["implementation_sha256"]

    assert "correct.py" in hashes
    assert "src/experiment_config.py" in hashes
    assert "src/cache_manager.py" in hashes

    assert all(
        len(digest) == 64
        for digest in hashes.values()
    )


def test_correct_cli_rejects_same_input_and_output(tmp_path, capsys):
    from correct import main

    subtitle_path = str(tmp_path / "original.srt")

    with patch("correct.correct_srt_file") as mock_correct:
        with pytest.raises(SystemExit) as error:
            main(["--input", subtitle_path, "--output", subtitle_path])

    assert error.value.code == 2
    assert "输入和输出必须使用不同文件" in capsys.readouterr().err
    mock_correct.assert_not_called()


#  用校正 CLI 生成的 SRT，可以直接交给 evaluate_srt_files() 评估
def test_correct_cli_output_can_be_evaluated(tmp_path):
    from correct import main
    from src.evaluator import evaluate_srt_files

    original = tmp_path / "original.srt"
    reference = tmp_path / "reference.srt"
    corrected = tmp_path / "corrected.srt"

    entry = "4\n00:00:00,000 --> 00:00:01,000\n{}\n\n"  # srt编号为4
    original.write_text(entry.format("你号"), encoding="utf-8")
    reference.write_text(entry.format("你好"), encoding="utf-8")

    message = SimpleNamespace(
        content='{"corrected_text": "你好", "changed": true, "reason": "修正错字"}'
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20, total_tokens=100),
    )

    log_path = str(tmp_path / "correction.jsonl")
    args = ["--input", str(original), "--output", str(corrected), "--log-path", log_path]
    config = {"model": "test-model", "base_url": "https://example.invalid"}

    with patch("correct.load_deepseek_config", return_value=config):
        with patch("src.llm_client.request_json_completion", return_value=response):
            main(args)

        with patch("src.llm_client.request_json_completion") as request:
            main([*args, "--resume"])
            request.assert_not_called()

            with pytest.raises(SystemExit) as error:
                main([*args, "--resume", "--window-size", "1"])
            assert error.value.code == 2
            request.assert_not_called()

    metrics = evaluate_srt_files(str(reference), str(original), str(corrected))
    assert metrics["original_cer"] == 0.5
    assert metrics["corrected_cer"] == 0.0