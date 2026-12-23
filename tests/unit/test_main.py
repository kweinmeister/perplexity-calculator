import io
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

import main
import model


def _make_fake_ctx(og_model: Any = None) -> model.ModelContext:
    return model.ModelContext(
        model_path="/fake/model",
        tokenizer=Mock(),
        og_model=og_model,
    )


def _recording_load(
    calls: list[tuple[str, str | None]],
    *,
    og_model: Any = None,
) -> Callable[..., model.ModelContext]:
    def fake_load(
        model_id: str,
        *,
        backend: str | None = None,
    ) -> model.ModelContext:
        calls.append((model_id, backend))
        return _make_fake_ctx(og_model=og_model)

    return fake_load


class TestMainCLI:
    def test_default_method_is_onnxruntime_optimized(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        load_calls: list[tuple[str, str | None]] = []
        monkeypatch.setattr(model, "load_model", _recording_load(load_calls))
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, _text: 8.9648,
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py", "hello world"])

        main.main()

        assert capsys.readouterr().out.strip() == "8.9648"
        assert load_calls == [(model.DEFAULT_MODEL_ID, "onnxruntime_optimized")]

    def test_invalid_method_exits_with_argparse_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["main.py", "--method", "does_not_exist", "hello"],
        )

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 2

    def test_stdin_strips_single_trailing_newline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 44.6511

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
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
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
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

    def test_prints_perplexity_to_stdout_with_genai_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        load_calls: list[tuple[str, str | None]] = []
        monkeypatch.setattr(
            model,
            "load_model",
            _recording_load(load_calls, og_model=MagicMock()),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_genai",
            lambda _ctx, _text: 12.3456,
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["main.py", "--method", "onnxruntime_genai", "hello world"],
        )

        main.main()

        assert capsys.readouterr().out.strip() == "12.3456"
        assert load_calls == [(model.DEFAULT_MODEL_ID, "onnxruntime_genai")]

    def test_preserves_leading_and_trailing_whitespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(og_model=MagicMock()),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_genai",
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
            model,
            "load_model",
            lambda _model_id, **_kwargs: pytest.fail("load_model should not be called"),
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
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(og_model=None),
        )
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

    def test_exits_cleanly_when_load_model_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def fail_load(_model_id: str, **_kwargs: Any) -> model.ModelContext:
            msg = "Failed to initialize any tokenizer."
            raise RuntimeError(msg)

        monkeypatch.setattr(model, "load_model", fail_load)
        monkeypatch.setattr(main.sys, "argv", ["main.py", "hello world"])

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        assert "Failed to initialize any tokenizer." in caplog.text
