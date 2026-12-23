import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

import main
import model


def _make_fake_ctx(og_model: Any = None) -> model.ModelContext:
    return model.ModelContext(
        model_path="/fake/model",
        tokenizer=Mock(),
        og_model=og_model,
    )


class TestMainCLI:
    def test_default_method_is_onnxruntime_optimized_without_loading_genai(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        load_calls: list[tuple[str, bool]] = []

        def fake_load(model_id: str, *, load_genai: bool = True) -> model.ModelContext:
            load_calls.append((model_id, load_genai))
            return _make_fake_ctx(og_model=None)

        monkeypatch.setattr(main, "load_model", fake_load)
        monkeypatch.setattr(
            main.perplexity,
            "calculate_perplexity_onnxruntime_optimized",
            lambda _ctx, _text: 8.9648,
        )
        monkeypatch.setattr(main.sys, "argv", ["main.py", "hello world"])

        main.main()

        assert capsys.readouterr().out.strip() == "8.9648"
        assert load_calls == [("onnx-community/SmolLM2-135M-ONNX", False)]

    def test_stdin_strips_single_trailing_newline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 44.6511

        monkeypatch.setattr(
            main,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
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
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(
            main,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(),
        )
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

    def test_prints_perplexity_to_stdout_with_genai_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        load_calls: list[tuple[str, bool]] = []

        def fake_load(model_id: str, *, load_genai: bool = True) -> model.ModelContext:
            load_calls.append((model_id, load_genai))
            return _make_fake_ctx(og_model=MagicMock())

        monkeypatch.setattr(main, "load_model", fake_load)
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

        assert capsys.readouterr().out.strip() == "12.3456"
        assert load_calls == [("onnx-community/SmolLM2-135M-ONNX", True)]

    def test_preserves_leading_and_trailing_whitespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        received: list[str] = []

        def fake_calc(_ctx: model.ModelContext, text: str) -> float:
            received.append(text)
            return 2.0

        monkeypatch.setattr(
            main,
            "load_model",
            lambda _model_id, **_kwargs: _make_fake_ctx(og_model=MagicMock()),
        )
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
            main,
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

    def test_load_genai_false_skips_og_model_and_staging(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"onnx")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 256,
                    "model_type": "llama",
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 1000,
                },
            ),
        )

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model") as mock_og_model,
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
        ):
            ctx = main.load_model("fake/smollm", load_genai=False)

        mock_og_model.assert_not_called()
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)


class TestGenAIConfigSynthesis:
    def test_build_genai_config_from_hf_config(self) -> None:
        hf_cfg = {
            "bos_token_id": 0,
            "eos_token_id": 0,
            "head_dim": 64,
            "hidden_size": 576,
            "max_position_embeddings": 8192,
            "model_type": "llama",
            "num_attention_heads": 9,
            "num_hidden_layers": 30,
            "num_key_value_heads": 3,
            "vocab_size": 49152,
        }

        result = main._build_genai_config(hf_cfg, "model.onnx")

        assert result is not None
        assert result["model"]["type"] == "llama"
        assert result["model"]["context_length"] == 8192
        assert result["model"]["bos_token_id"] == 0
        assert result["model"]["eos_token_id"] == 0
        assert result["model"]["pad_token_id"] == 0
        assert result["model"]["vocab_size"] == 49152
        decoder = result["model"]["decoder"]
        assert decoder["filename"] == "model.onnx"
        assert decoder["head_size"] == 64
        assert decoder["hidden_size"] == 576
        assert decoder["num_attention_heads"] == 9
        assert decoder["num_hidden_layers"] == 30
        assert decoder["num_key_value_heads"] == 3
        assert decoder["inputs"]["past_key_names"] == "past_key_values.%d.key"
        assert decoder["outputs"]["present_key_names"] == "present.%d.key"

    def test_build_genai_config_derives_defaults_and_list_eos(self) -> None:
        hf_cfg = {
            "eos_token_id": [128001, 128009],
            "hidden_size": 256,
            "model_type": "llama",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
        }

        result = main._build_genai_config(hf_cfg)

        assert result is not None
        assert result["model"]["eos_token_id"] == [128001, 128009]
        assert result["model"]["pad_token_id"] == 128001
        assert result["model"]["decoder"]["head_size"] == 64
        assert result["model"]["decoder"]["num_key_value_heads"] == 4
        assert result["model"]["context_length"] == 2048

    def test_build_genai_config_returns_none_when_incomplete(self) -> None:
        assert main._build_genai_config({"model_type": "llama"}) is None

    def test_load_model_stages_genai_config_when_missing_and_cleans_up_on_exit(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"onnx")
        (onnx_dir / "model.onnx_data").write_bytes(b"data")
        (onnx_dir / "model_q4.onnx").write_bytes(b"q4")
        (tmp_path / "README.md").write_text("docs")
        (tmp_path / ".gitattributes").write_text("*")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "bos_token_id": 0,
                    "eos_token_id": 0,
                    "head_dim": 64,
                    "hidden_size": 576,
                    "max_position_embeddings": 8192,
                    "model_type": "llama",
                    "num_attention_heads": 9,
                    "num_hidden_layers": 30,
                    "num_key_value_heads": 3,
                    "vocab_size": 49152,
                },
            ),
        )

        captured_path: list[Path] = []
        fake_og_model = Mock()
        fake_og_tok = Mock()

        def fake_model_cls(path: str) -> Mock:
            staged = Path(path)
            captured_path.append(staged)
            genai_cfg = json.loads((staged / "genai_config.json").read_text())
            assert genai_cfg["model"]["type"] == "llama"
            assert genai_cfg["model"]["decoder"]["filename"] == "model.onnx"
            assert (staged / "model.onnx").exists()
            assert (staged / "model.onnx_data").exists()
            assert (staged / "tokenizer.json").exists()
            assert not (staged / "model_q4.onnx").exists()
            assert not (staged / "README.md").exists()
            assert not (staged / ".gitattributes").exists()
            return fake_og_model

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", side_effect=fake_model_cls),
            patch("main.og.Tokenizer", return_value=fake_og_tok),
            main.load_model("fake/smollm") as ctx,
        ):
            assert len(captured_path) == 1
            assert ctx.og_model is fake_og_model
            assert ctx.tokenizer is fake_og_tok
            assert Path(ctx.model_path) == captured_path[0]
            assert captured_path[0].exists()

        assert not captured_path[0].exists()

    def test_load_model_stages_flat_layout_without_double_linking(
        self,
        tmp_path: Path,
    ) -> None:
        (tmp_path / "model.onnx").write_bytes(b"onnx")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 256,
                    "model_type": "llama",
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 1000,
                },
            ),
        )

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", return_value=Mock()) as mock_model,
            patch("main.og.Tokenizer", return_value=Mock()),
            main.load_model("fake/flat") as ctx,
        ):
            staged = Path(ctx.model_path)
            mock_model.assert_called_once_with(str(staged))
            assert (staged / "genai_config.json").exists()
            assert (staged / "model.onnx").exists()

    def test_load_model_retries_with_staged_dir_on_external_data_error(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        existing_cfg = {"model": {"decoder": {"filename": "model_q4f16.onnx"}}}
        (onnx_dir / "genai_config.json").write_text(json.dumps(existing_cfg))
        (onnx_dir / "model_q4f16.onnx").write_bytes(b"onnx")
        (onnx_dir / "model_q4f16.onnx_data").write_bytes(b"data")
        (tmp_path / "tokenizer.json").write_text("{}")

        calls: list[Path] = []

        def fake_model_cls(path: str) -> Mock:
            p = Path(path)
            calls.append(p)
            if len(calls) == 1:
                msg = "External data path validation failed: escapes model directory"
                raise RuntimeError(msg)
            assert json.loads((p / "genai_config.json").read_text()) == existing_cfg
            assert (p / "model_q4f16.onnx").exists()
            assert (p / "model_q4f16.onnx_data").exists()
            assert (p / "tokenizer.json").exists()
            return Mock()

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", side_effect=fake_model_cls),
            patch("main.og.Tokenizer", return_value=Mock()),
            main.load_model("fake/existing-cfg") as ctx,
        ):
            assert calls[0] == onnx_dir
            assert Path(ctx.model_path) == calls[1]
            assert calls[1] != onnx_dir

        assert not calls[1].exists()

    def test_load_model_cleans_up_staged_dir_and_falls_back_on_og_error(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"onnx")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 256,
                    "model_type": "llama",
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 1000,
                },
            ),
        )

        staged_paths: list[Path] = []
        fake_raw_tokenizer = Mock()

        def failing_model(path: str) -> Mock:
            staged_paths.append(Path(path))
            msg = "unsupported graph"
            raise RuntimeError(msg)

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", side_effect=failing_model),
            patch("tokenizers.Tokenizer.from_file", return_value=fake_raw_tokenizer),
        ):
            ctx = main.load_model("fake/unsupported")

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)

    def test_load_model_cleans_up_staged_dir_when_og_tokenizer_fails(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"onnx")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 256,
                    "model_type": "llama",
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 1000,
                },
            ),
        )

        staged_paths: list[Path] = []

        def capture_model(path: str) -> Mock:
            staged_paths.append(Path(path))
            return Mock()

        with (
            patch("main.snapshot_download", return_value=str(tmp_path)),
            patch("main.og.Model", side_effect=capture_model),
            patch("main.og.Tokenizer", side_effect=RuntimeError("bad tokenizer")),
            pytest.raises(RuntimeError, match="bad tokenizer"),
        ):
            main.load_model("fake/bad-tok")

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()
