import io
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

import main
import model


class TestMainCLI:
    def test_default_method_is_onnxruntime_optimized(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.og_model = None
        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_optimized",
            lambda _ctx, _text: 8.9648,
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py", "hello world"])

        main.main()

        assert capsys.readouterr().out.strip() == "8.9648"

    def test_stdin_strips_single_trailing_newline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.og_model = None
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 44.6511

        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_optimized",
            fake_calc,
        )
        monkeypatch.setattr(
            main.sys,
            "stdin",
            io.StringIO("Hello world! This is a short sentence.\n"),
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py"])

        main.main()

        assert received == ["Hello world! This is a short sentence."]

    def test_stdin_preserves_leading_whitespace_and_extra_blank_line(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.og_model = None
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_optimized",
            fake_calc,
        )
        monkeypatch.setattr(
            main.sys,
            "stdin",
            io.StringIO("    def f():\n        return 1\n\n"),
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py"])

        main.main()

        assert received == ["    def f():\n        return 1\n"]

    def test_prints_perplexity_to_stdout(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.og_model = Mock()
        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_genai",
            lambda _ctx, _text: 12.3456,
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["main.py", "--method", "onnxruntime_genai", "hello world"],
        )

        main.main()

        captured = capsys.readouterr()
        assert captured.out.strip() == "12.3456"

    def test_preserves_leading_and_trailing_whitespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.og_model = Mock()
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_genai",
            fake_calc,
        )
        sample = "    def f():\n        return 1\n"
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["main.py", "--method", "onnxruntime_genai", sample],
        )

        main.main()

        assert received == [sample]

    def test_empty_positional_arg_exits_without_reading_stdin(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stdin_read_called = False

        class GuardStdin(io.StringIO):
            def read(self, size: int | None = -1) -> str:
                nonlocal stdin_read_called
                stdin_read_called = True
                return "should not be read"

        monkeypatch.setattr(main.sys, "stdin", GuardStdin())
        monkeypatch.setattr(
            main,
            "load_model",
            lambda _model_id: pytest.fail("load_model should not be called"),
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py", ""])

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        assert not stdin_read_called

    def test_fails_when_fallback_loaded_with_genai_method(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake_ctx = Mock(spec=model.ModelContext)
        fake_ctx.tokenizer = Mock()
        fake_ctx.og_model = None
        monkeypatch.setattr(main, "load_model", lambda _model_id: fake_ctx)
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["main.py", "--method", "onnxruntime_genai", "hello world"],
        )

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out == ""
        assert "requires an ONNX GenAI model" in caplog.text


class TestLoadModelFallbackTokenizer:
    def test_finds_tokenizer_json_in_repo_root_when_onnx_subdir_used(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "genai_config.json").write_text("{}")
        root_tokenizer = tmp_path / "tokenizer.json"
        root_tokenizer.write_text("{}")

        fake_raw_tokenizer = Mock()
        fake_compiled_tokenizer = Mock()
        fake_encoded = Mock()
        fake_encoded.ids = [1, 2, 3]
        fake_compiled_tokenizer.encode.return_value = fake_encoded
        fake_raw_tokenizer.compile.return_value = fake_compiled_tokenizer

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", side_effect=RuntimeError("unsupported")),
            patch(
                "tokenizers.Tokenizer.from_file", return_value=fake_raw_tokenizer
            ) as mock_from_file,
        ):
            ctx = main.load_model("fake/model")

        mock_from_file.assert_called_once_with(str(root_tokenizer))
        fake_raw_tokenizer.compile.assert_called_once_with()
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)
        np.testing.assert_array_equal(
            ctx.tokenizer.encode("hi"),
            np.array([1, 2, 3], dtype=np.int32),
        )
