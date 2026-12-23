import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

from perplexity_calculator import main, model, perplexity


def _make_fake_ctx(
    og_model: Any = None,
    bos_token_id: int | None = None,
) -> model.ModelContext:
    return model.ModelContext(
        model_path="/fake/model",
        tokenizer=Mock(),
        og_model=og_model,
        bos_token_id=bos_token_id,
    )


def _fake_result(
    ppl: float,
    *,
    token_count: int = 5,
    mean_nll: float | None = None,
) -> perplexity.PerplexityResult:
    if mean_nll is None:
        mean_nll = float("inf") if ppl == float("inf") else 2.0
    return perplexity.PerplexityResult(
        perplexity=ppl,
        token_count=token_count,
        mean_nll=mean_nll,
    )


def _recording_load(
    calls: list[tuple[str, str | None]],
    *,
    og_model: Any = None,
    bos_token_id: int | None = None,
) -> Callable[..., model.ModelContext]:
    def fake_load(
        model_id: str,
        *,
        backend: str | None = None,
    ) -> model.ModelContext:
        calls.append((model_id, backend))
        return _make_fake_ctx(og_model=og_model, bos_token_id=bos_token_id)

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
            lambda _ctx, _text, **_kwargs: _fake_result(8.9648),
        )
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc", "hello world"])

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
            ["perplexity-calc", "--method", "does_not_exist", "hello"],
        )

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 2

    def test_stdin_strips_single_trailing_newline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_score(
            _ctx: model.ModelContext,
            text: str,
            **_kwargs: Any,
        ) -> perplexity.PerplexityResult:
            received.append(text)
            return _fake_result(44.6511)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            fake_score,
        )
        monkeypatch.setattr(
            main.sys,
            "stdin",
            io.StringIO("Hello world! This is a short sentence.\n"),
        )
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc"])

        main.main()

        assert received == ["Hello world! This is a short sentence."]

    def test_stdin_preserves_leading_whitespace_and_extra_blank_line(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_score(
            _ctx: model.ModelContext,
            text: str,
            **_kwargs: Any,
        ) -> perplexity.PerplexityResult:
            received.append(text)
            return _fake_result(2.0)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            fake_score,
        )
        monkeypatch.setattr(
            main.sys,
            "stdin",
            io.StringIO("    def f():\n        return 1\n\n"),
        )
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc"])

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
            lambda _ctx, _text, **_kwargs: _fake_result(12.3456),
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--method", "onnxruntime_genai", "hello world"],
        )

        main.main()

        assert capsys.readouterr().out.strip() == "12.3456"
        assert load_calls == [(model.DEFAULT_MODEL_ID, "onnxruntime_genai")]

    def test_preserves_leading_and_trailing_whitespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_score(
            _ctx: model.ModelContext,
            text: str,
            **_kwargs: Any,
        ) -> perplexity.PerplexityResult:
            received.append(text)
            return _fake_result(2.0)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(og_model=MagicMock()),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_genai",
            fake_score,
        )
        sample = "    def f():\n        return 1\n"
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--method", "onnxruntime_genai", sample],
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
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc", ""])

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
            ["perplexity-calc", "--method", "onnxruntime_genai", "hello world"],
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
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc", "hello world"])

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        assert "Failed to initialize any tokenizer." in caplog.text

    def test_format_json_single_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, _text, **_kwargs: _fake_result(
                8.9648,
                token_count=7,
                mean_nll=2.1933,
            ),
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--format", "json", "hello world"],
        )

        main.main()

        payload = json.loads(capsys.readouterr().out)
        assert payload == {
            "perplexity": 8.9648,
            "token_count": 7,
            "mean_nll": 2.1933,
        }

    def test_format_json_encodes_inf_as_null(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, _text, **_kwargs: _fake_result(
                float("inf"),
                token_count=1,
                mean_nll=float("inf"),
            ),
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--format", "json", "hi"],
        )

        main.main()

        raw_out = capsys.readouterr().out
        assert "Infinity" not in raw_out
        assert json.loads(raw_out) == {
            "perplexity": None,
            "token_count": 1,
            "mean_nll": None,
        }

    def test_single_file_input_text_and_json(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        doc = tmp_path / "doc.txt"
        doc.write_text("Hello file world.\n", encoding="utf-8")
        received: list[str] = []

        def fake_score(
            _ctx: model.ModelContext,
            text: str,
            **_kwargs: Any,
        ) -> perplexity.PerplexityResult:
            received.append(text)
            return _fake_result(5.5, token_count=4, mean_nll=1.7)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            fake_score,
        )

        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc", "--file", str(doc)])
        main.main()
        assert capsys.readouterr().out.strip() == f"{doc}\t5.5000"
        assert received == ["Hello file world."]

        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--file", str(doc), "--format", "json"],
        )
        main.main()
        assert json.loads(capsys.readouterr().out) == [
            {
                "source": str(doc),
                "perplexity": 5.5,
                "token_count": 4,
                "mean_nll": 1.7,
            },
        ]

    def test_multiple_files_amortize_model_load(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        doc1 = tmp_path / "a.txt"
        doc2 = tmp_path / "b.txt"
        doc1.write_text("first text\n", encoding="utf-8")
        doc2.write_text("second text\n", encoding="utf-8")
        load_calls: list[tuple[str, str | None]] = []
        scores = {
            "first text": _fake_result(2.0, token_count=3, mean_nll=0.69),
            "second text": _fake_result(4.0, token_count=4, mean_nll=1.39),
        }

        monkeypatch.setattr(model, "load_model", _recording_load(load_calls))
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, text, **_kwargs: scores[text],
        )

        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--file", str(doc1), "--file", str(doc2)],
        )
        main.main()
        assert len(load_calls) == 1
        assert capsys.readouterr().out.splitlines() == [
            f"{doc1}\t2.0000",
            f"{doc2}\t4.0000",
        ]

        load_calls.clear()
        monkeypatch.setattr(
            main.sys,
            "argv",
            [
                "perplexity-calc",
                "--file",
                str(doc1),
                "--file",
                str(doc2),
                "--format",
                "json",
            ],
        )
        main.main()
        assert len(load_calls) == 1
        assert json.loads(capsys.readouterr().out) == [
            {
                "source": str(doc1),
                "perplexity": 2.0,
                "token_count": 3,
                "mean_nll": 0.69,
            },
            {
                "source": str(doc2),
                "perplexity": 4.0,
                "token_count": 4,
                "mean_nll": 1.39,
            },
        ]

    def test_batch_file_skips_blank_lines_and_amortizes_load(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        batch = tmp_path / "inputs.txt"
        batch.write_text("alpha\n\n   \nbeta\n", encoding="utf-8")
        load_calls: list[tuple[str, str | None]] = []
        scores = {
            "alpha": _fake_result(3.0, token_count=2, mean_nll=1.1),
            "beta": _fake_result(9.0, token_count=2, mean_nll=2.2),
        }

        monkeypatch.setattr(model, "load_model", _recording_load(load_calls))
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, text, **_kwargs: scores[text],
        )

        monkeypatch.setattr(
            main.sys, "argv", ["perplexity-calc", "--batch", str(batch)]
        )
        main.main()
        assert len(load_calls) == 1
        assert capsys.readouterr().out.splitlines() == [
            f"{batch}:1\t3.0000",
            f"{batch}:4\t9.0000",
        ]

        load_calls.clear()
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--batch", str(batch), "--format", "json"],
        )
        main.main()
        assert len(load_calls) == 1
        assert json.loads(capsys.readouterr().out) == [
            {
                "source": f"{batch}:1",
                "perplexity": 3.0,
                "token_count": 2,
                "mean_nll": 1.1,
            },
            {
                "source": f"{batch}:4",
                "perplexity": 9.0,
                "token_count": 2,
                "mean_nll": 2.2,
            },
        ]

    def test_batch_file_splits_only_on_lf_or_crlf(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        batch = tmp_path / "unicode.txt"
        batch.write_text("a\u2028b\r\nc\x0bd\n", encoding="utf-8")
        received: list[str] = []

        def fake_score(
            _ctx: model.ModelContext,
            text: str,
            **_kwargs: Any,
        ) -> perplexity.PerplexityResult:
            received.append(text)
            return _fake_result(2.0)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            fake_score,
        )
        monkeypatch.setattr(
            main.sys, "argv", ["perplexity-calc", "--batch", str(batch)]
        )

        main.main()

        assert received == ["a\u2028b", "c\x0bd"]
        assert capsys.readouterr().out.splitlines() == [
            f"{batch}:1\t2.0000",
            f"{batch}:2\t2.0000",
        ]

    def test_file_and_batch_errors_fail_before_loading_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: pytest.fail("load_model should not be called"),
        )

        missing = tmp_path / "missing.txt"
        monkeypatch.setattr(
            main.sys, "argv", ["perplexity-calc", "--file", str(missing)]
        )
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        assert exc_info.value.code == 1

        empty = tmp_path / "empty.txt"
        empty.write_text("   \n", encoding="utf-8")
        monkeypatch.setattr(main.sys, "argv", ["perplexity-calc", "--file", str(empty)])
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        assert exc_info.value.code == 1

        empty_batch = tmp_path / "empty_batch.txt"
        empty_batch.write_text("\n   \n", encoding="utf-8")
        monkeypatch.setattr(
            main.sys, "argv", ["perplexity-calc", "--batch", str(empty_batch)]
        )
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        assert exc_info.value.code == 1

    def test_conflicting_input_flags_exit_with_argparse_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        f = tmp_path / "a.txt"
        f.write_text("hello", encoding="utf-8")

        for argv in (
            ["perplexity-calc", "--file", str(f), "positional"],
            ["perplexity-calc", "--batch", str(f), "positional"],
            ["perplexity-calc", "--file", str(f), "--batch", str(f)],
        ):
            monkeypatch.setattr(main.sys, "argv", argv)
            with pytest.raises(SystemExit) as exc_info:
                main.main()
            assert exc_info.value.code == 2

    def test_bos_and_no_bos_flags_forwarded_to_scorer(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bos_values: list[bool | None] = []

        def fake_score(
            _ctx: model.ModelContext,
            _text: str,
            *,
            bos: bool | None = None,
        ) -> perplexity.PerplexityResult:
            bos_values.append(bos)
            return _fake_result(2.0)

        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(bos_token_id=0),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            fake_score,
        )

        for args in (
            ["perplexity-calc", "hello"],
            ["perplexity-calc", "--bos", "hello"],
            ["perplexity-calc", "--no-bos", "hello"],
        ):
            monkeypatch.setattr(main.sys, "argv", args)
            main.main()

        assert bos_values == [None, True, False]

    def test_bos_flag_fails_cleanly_when_model_lacks_bos_token(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        batch = tmp_path / "batch.txt"
        batch.write_text("line one\nline two\n", encoding="utf-8")
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(bos_token_id=None),
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--bos", "--batch", str(batch)],
        )

        with pytest.raises(SystemExit) as exc_info:
            main.main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out == ""
        assert "no BOS token ID" in caplog.text
        assert all(record.exc_info is None for record in caplog.records)

    def test_no_bos_warns_once_when_model_lacks_bos_token(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        batch = tmp_path / "batch.txt"
        batch.write_text("line one\nline two\n", encoding="utf-8")
        monkeypatch.setattr(
            model,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(bos_token_id=None),
        )
        monkeypatch.setitem(
            main.perplexity.METHODS,
            "onnxruntime_optimized",
            lambda _ctx, _text, **_kwargs: _fake_result(2.0),
        )
        monkeypatch.setattr(
            main.sys,
            "argv",
            ["perplexity-calc", "--no-bos", "--batch", str(batch)],
        )

        main.main()

        warnings = [
            r.getMessage()
            for r in caplog.records
            if "No BOS token ID" in r.getMessage()
        ]
        assert len(warnings) == 1
