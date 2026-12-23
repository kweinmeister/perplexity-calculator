import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from perplexity_calculator import model


def _patch_snapshot(path: Path) -> Any:
    return patch(
        "perplexity_calculator.model.snapshot_download", return_value=str(path)
    )


@pytest.fixture(autouse=True)
def _disable_hf_pattern_discovery(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent unit tests from making live HF API calls during load_model."""
    if request.cls is TestDownloadPatterns:
        return
    monkeypatch.setattr(
        model,
        "_discover_download_plan",
        lambda *_args, **_kwargs: None,
        raising=False,
    )


_MINIMAL_HF_CONFIG: dict[str, Any] = {
    "hidden_size": 256,
    "model_type": "llama",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "vocab_size": 1000,
}


def _write_minimal_hf_repo(
    root: Path,
    *,
    flat: bool = False,
    config: dict[str, Any] | None = None,
    onnx_filename: str = "model.onnx",
    extra_onnx_files: tuple[str, ...] = (),
) -> Path:
    model_dir = root if flat else root / "onnx"
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = model_dir / onnx_filename
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"onnx")
    for extra in extra_onnx_files:
        extra_path = model_dir / extra
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_bytes(b"data")
    (root / "tokenizer.json").write_text("{}")
    (root / "config.json").write_text(
        json.dumps(_MINIMAL_HF_CONFIG if config is None else config),
    )
    return model_dir


class TestModelContext:
    def test_ort_session_reads_filename_from_genai_config(
        self,
        tmp_path: Path,
    ) -> None:
        (tmp_path / "genai_config.json").write_text(
            json.dumps({"model": {"decoder": {"filename": "model_q4f16.onnx"}}}),
        )
        onnx_path = tmp_path / "model_q4f16.onnx"
        onnx_path.write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(tmp_path), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            session = ctx.ort_session
            assert ctx.ort_session is session

        mock_session.assert_called_once_with(str(onnx_path))

    def test_ort_session_falls_back_to_onnx_subdir(self, tmp_path: Path) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        onnx_path = onnx_dir / "model.onnx"
        onnx_path.write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(tmp_path), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            _ = ctx.ort_session

        mock_session.assert_called_once_with(str(onnx_path))

    @pytest.mark.parametrize(
        "payload",
        [
            None,
            [],
            {"model": None},
            {"model": "invalid"},
            {"model": {"decoder": None}},
            {"model": {"decoder": []}},
        ],
    )
    def test_ort_session_handles_null_or_non_dict_genai_config(
        self,
        tmp_path: Path,
        payload: Any,
    ) -> None:
        (tmp_path / "genai_config.json").write_text(json.dumps(payload))
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(tmp_path), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            _ = ctx.ort_session

        mock_session.assert_called_once_with(str(onnx_path))

    def test_context_manager_and_idempotent_close(self) -> None:
        temp_dir = tempfile.TemporaryDirectory(prefix="ppl-test-")
        staged = Path(temp_dir.name)
        assert staged.exists()

        with model.ModelContext(
            model_path=str(staged),
            tokenizer=Mock(),
            _temp_dir=temp_dir,
        ) as ctx:
            assert staged.exists()

        assert not staged.exists()
        ctx.close()  # idempotent

    def test_empty_past_key_values_maps_symbolic_shapes_and_dtypes(self) -> None:
        def _meta(name: str, shape: list[int | str], tensor_type: str) -> Mock:
            meta = Mock()
            meta.name = name
            meta.shape = shape
            meta.type = tensor_type
            return meta

        fake_session = Mock()
        fake_session.get_inputs.return_value = [
            _meta("input_ids", ["batch_size", "seq_len"], "tensor(int64)"),
            _meta(
                "past_key_values.0.key",
                ["batch_size", 3, "past_sequence_length", 64],
                "tensor(float)",
            ),
            _meta(
                "past_key_values.0.value",
                ["batch_size", 3, "past_sequence_length", 64],
                "tensor(float16)",
            ),
            _meta(
                "past_key_values.1.key",
                ["batch_size", 3, "past_sequence_length", 64],
                "tensor(double)",
            ),
        ]

        ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        with patch("onnxruntime.InferenceSession", return_value=fake_session):
            kv = ctx.empty_past_key_values
        assert "input_ids" not in kv
        assert kv["past_key_values.0.key"].shape == (1, 3, 0, 64)
        assert kv["past_key_values.0.key"].dtype == np.float32
        assert kv["past_key_values.0.value"].dtype == np.float16
        assert kv["past_key_values.1.key"].dtype == np.float64

    def test_ort_session_warns_on_malformed_json_genai_config(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        (tmp_path / "genai_config.json").write_text("{not valid json")
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(tmp_path), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            _ = ctx.ort_session

        mock_session.assert_called_once_with(str(onnx_path))
        assert "Failed to parse genai_config.json" in caplog.text

    def test_empty_past_key_values_warns_on_unknown_symbolic_dim(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        meta = Mock()
        meta.name = "past_key_values.0.key"
        meta.shape = ["batch_size", "mystery_dim", "past_seq_len", 8]
        meta.type = "tensor(float)"
        fake_session = Mock()
        fake_session.get_inputs.return_value = [meta]

        ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        with patch("onnxruntime.InferenceSession", return_value=fake_session):
            kv = ctx.empty_past_key_values

        assert kv["past_key_values.0.key"].shape == (1, 1, 0, 8)
        assert "Unknown symbolic dimension 'mystery_dim'" in caplog.text

    def test_tokenizer_adapter_returns_int32_ndarray(self) -> None:
        raw = Mock()
        raw.encode.return_value = Mock(ids=[4, 5, 6])
        adapter = model.TokenizerAdapter(raw, bos_token_id=1)

        result = adapter.encode("hello")

        assert adapter.bos_token_id == 1
        assert result.dtype == np.int32
        np.testing.assert_array_equal(result, np.array([4, 5, 6], dtype=np.int32))


class TestBosTokenResolution:
    @staticmethod
    def _load_fallback(
        tmp_path: Path,
        *,
        token_to_id: Any = None,
    ) -> tuple[model.ModelContext, Mock]:
        fake_raw = Mock()
        fake_raw.compile.return_value = fake_raw
        fake_raw.token_to_id.return_value = token_to_id
        with (
            _patch_snapshot(tmp_path),
            patch("tokenizers.Tokenizer.from_file", return_value=fake_raw),
        ):
            return (
                model.load_model("fake/model", backend="onnxruntime_optimized"),
                fake_raw,
            )

    def test_fallback_tokenizer_resolves_bos_from_config_json(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(
            tmp_path,
            config={**_MINIMAL_HF_CONFIG, "bos_token_id": 0},
        )
        ctx, _raw = self._load_fallback(tmp_path)

        assert ctx.bos_token_id == 0
        assert isinstance(ctx.tokenizer, model.TokenizerAdapter)
        assert ctx.tokenizer.bos_token_id == 0

    def test_fallback_tokenizer_resolves_bos_from_tokenizer_config_string(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": "<|bos|>"}),
        )
        ctx, fake_raw = self._load_fallback(tmp_path, token_to_id=42)

        assert ctx.bos_token_id == 42
        fake_raw.token_to_id.assert_called_once_with("<|bos|>")

    def test_fallback_tokenizer_resolves_bos_from_tokenizer_config_dict(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": {"content": "<s>", "special": True}}),
        )
        ctx, fake_raw = self._load_fallback(tmp_path, token_to_id=1)

        assert ctx.bos_token_id == 1
        fake_raw.token_to_id.assert_called_once_with("<s>")

    def test_fallback_tokenizer_respects_explicit_null_bos_in_tokenizer_config(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(
            tmp_path,
            config={**_MINIMAL_HF_CONFIG, "bos_token_id": 151643},
        )
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": None}),
        )
        ctx, _raw = self._load_fallback(tmp_path)

        assert ctx.bos_token_id is None

    def test_fallback_tokenizer_returns_none_when_no_bos_configured(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(
            tmp_path,
            config={**_MINIMAL_HF_CONFIG, "bos_token_id": None},
        )
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": None}),
        )
        ctx, _raw = self._load_fallback(tmp_path)

        assert ctx.bos_token_id is None

    def test_fallback_tokenizer_handles_token_to_id_error_gracefully(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": "<|missing|>"}),
        )
        fake_raw = Mock()
        fake_raw.compile.return_value = fake_raw
        fake_raw.token_to_id.side_effect = RuntimeError("unknown token")
        with (
            _patch_snapshot(tmp_path),
            patch("tokenizers.Tokenizer.from_file", return_value=fake_raw),
        ):
            ctx = model.load_model("fake/err", backend="onnxruntime_optimized")

        assert ctx.bos_token_id is None

    def test_fallback_tokenizer_reads_genai_config_when_hf_missing_bos(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (onnx_dir / "genai_config.json").write_text(
            json.dumps({"model": {"bos_token_id": 7}}),
        )
        ctx, _raw = self._load_fallback(tmp_path)

        assert ctx.bos_token_id == 7

    def test_genai_backend_ignores_synthesized_zero_bos_when_hf_has_none(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(
            tmp_path,
            config={**_MINIMAL_HF_CONFIG, "bos_token_id": None},
        )
        fake_og_tok = Mock()
        fake_og_tok.bos_token_id = 0
        fake_og_tok.to_token_id.return_value = -1

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", return_value=Mock()),
            patch("onnxruntime_genai.Tokenizer", return_value=fake_og_tok),
            model.load_model("fake/synth-no-bos", backend="onnxruntime_genai") as ctx,
        ):
            assert ctx.bos_token_id is None

    def test_genai_backend_uses_repo_genai_config_bos_token_id(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (onnx_dir / "genai_config.json").write_text(
            json.dumps({"model": {"bos_token_id": 128000}}),
        )
        fake_og_tok = Mock()
        fake_og_tok.bos_token_id = 128000

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", return_value=Mock()),
            patch("onnxruntime_genai.Tokenizer", return_value=fake_og_tok),
            model.load_model("fake/repo-genai", backend="onnxruntime_genai") as ctx,
        ):
            assert ctx.bos_token_id == 128000

    def test_genai_backend_falls_back_to_og_tokenizer_bos_when_repo_config_exists(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path, config=_MINIMAL_HF_CONFIG)
        (onnx_dir / "genai_config.json").write_text("{}")
        fake_og_tok = Mock()
        fake_og_tok.bos_token_id = 5

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", return_value=Mock()),
            patch("onnxruntime_genai.Tokenizer", return_value=fake_og_tok),
            model.load_model("fake/og-bos", backend="onnxruntime_genai") as ctx,
        ):
            assert ctx.bos_token_id == 5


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
        fake_encoded = Mock()
        fake_encoded.ids = [1, 2, 3]
        fake_raw_tokenizer.encode.return_value = fake_encoded
        fake_raw_tokenizer.compile.return_value = fake_raw_tokenizer

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=RuntimeError("unsupported")),
            patch(
                "tokenizers.Tokenizer.from_file",
                return_value=fake_raw_tokenizer,
            ) as mock_from_file,
        ):
            ctx = model.load_model("fake/model")

        mock_from_file.assert_called_once_with(str(root_tokenizer))
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)
        np.testing.assert_array_equal(
            ctx.tokenizer.encode("hi"),
            np.array([1, 2, 3], dtype=np.int32),
        )

    @pytest.mark.parametrize(
        "backend",
        ["onnxruntime_optimized", "onnxruntime_baseline"],
    )
    def test_non_genai_backend_skips_og_model_and_staging(
        self,
        tmp_path: Path,
        backend: str,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path)

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model") as mock_og_model,
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
        ):
            ctx = model.load_model("fake/smollm", backend=backend)

        mock_og_model.assert_not_called()
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)

    def test_genai_backend_explicitly_loads_og_model(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path)
        (onnx_dir / "genai_config.json").write_text("{}")
        fake_og_model = Mock()
        fake_og_tok = Mock()

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", return_value=fake_og_model) as mock_model,
            patch("onnxruntime_genai.Tokenizer", return_value=fake_og_tok),
        ):
            ctx = model.load_model("fake/genai", backend="onnxruntime_genai")

        mock_model.assert_called_once_with(str(onnx_dir))
        assert ctx.og_model is fake_og_model
        assert ctx.tokenizer is fake_og_tok

    def test_raises_runtime_error_when_no_tokenizer_available(
        self,
        tmp_path: Path,
    ) -> None:
        with (
            _patch_snapshot(tmp_path),
            pytest.raises(RuntimeError, match="Failed to initialize any tokenizer"),
        ):
            model.load_model("fake/empty", backend="onnxruntime_optimized")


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

        result = model._build_genai_config(hf_cfg)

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
            **_MINIMAL_HF_CONFIG,
            "eos_token_id": [128001, 128009],
        }

        result = model._build_genai_config(hf_cfg)

        assert result is not None
        assert result["model"]["eos_token_id"] == [128001, 128009]
        assert result["model"]["pad_token_id"] == 128001
        assert result["model"]["decoder"]["head_size"] == 64
        assert result["model"]["decoder"]["num_key_value_heads"] == 4
        assert result["model"]["context_length"] == 2048

    def test_build_genai_config_handles_null_optional_fields_and_empty_eos(
        self,
    ) -> None:
        hf_cfg = {
            **_MINIMAL_HF_CONFIG,
            "num_key_value_heads": None,
            "max_position_embeddings": None,
            "head_dim": None,
            "bos_token_id": None,
            "eos_token_id": [],
            "pad_token_id": None,
        }

        result = model._build_genai_config(hf_cfg)

        assert result is not None
        assert result["model"]["bos_token_id"] == 0
        assert result["model"]["eos_token_id"] == 0
        assert result["model"]["pad_token_id"] == 0
        assert result["model"]["context_length"] == 2048
        assert result["model"]["decoder"]["num_key_value_heads"] == 4
        assert result["model"]["decoder"]["head_size"] == 64

    def test_build_genai_config_rejects_indivisible_head_size_or_zero(self) -> None:
        assert (
            model._build_genai_config(
                {**_MINIMAL_HF_CONFIG, "hidden_size": 250},
            )
            is None
        )
        assert (
            model._build_genai_config(
                {**_MINIMAL_HF_CONFIG, "head_dim": 0},
            )
            is None
        )

    def test_build_genai_config_returns_none_when_incomplete(self) -> None:
        assert model._build_genai_config({"model_type": "llama"}) is None

    def test_load_model_stages_genai_config_when_missing_and_cleans_up_on_exit(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(
            tmp_path,
            extra_onnx_files=("model.onnx_data", "model.onnx.data_0", "model_q4.onnx"),
            config={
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
        )
        (tmp_path / "README.md").write_text("docs")
        (tmp_path / ".gitattributes").write_text("*")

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
            assert (staged / "model.onnx.data_0").exists()
            assert (staged / "tokenizer.json").exists()
            assert not (staged / "model_q4.onnx").exists()
            assert not (staged / "README.md").exists()
            assert not (staged / ".gitattributes").exists()
            return fake_og_model

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=fake_model_cls),
            patch("onnxruntime_genai.Tokenizer", return_value=fake_og_tok),
            model.load_model("fake/smollm") as ctx,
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
        _write_minimal_hf_repo(tmp_path, flat=True)

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", return_value=Mock()) as mock_model,
            patch("onnxruntime_genai.Tokenizer", return_value=Mock()),
            model.load_model("fake/flat") as ctx,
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
        (onnx_dir / "model_q4f16.onnx.data").write_bytes(b"data")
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
            assert (p / "model_q4f16.onnx.data").exists()
            assert (p / "tokenizer.json").exists()
            return Mock()

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=fake_model_cls),
            patch("onnxruntime_genai.Tokenizer", return_value=Mock()),
            model.load_model("fake/existing-cfg") as ctx,
        ):
            assert calls[0] == onnx_dir
            assert Path(ctx.model_path) == calls[1]
            assert calls[1] != onnx_dir

        assert not calls[1].exists()

    def test_load_model_stages_relative_subdir_decoder_filename(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        existing_cfg = {"model": {"decoder": {"filename": "onnx/model.onnx"}}}
        (tmp_path / "genai_config.json").write_text(json.dumps(existing_cfg))
        (onnx_dir / "model.onnx").write_bytes(b"onnx")
        (onnx_dir / "model.onnx.data").write_bytes(b"data")
        (tmp_path / "tokenizer.json").write_text("{}")

        calls: list[Path] = []

        def fake_model_cls(path: str) -> Mock:
            p = Path(path)
            calls.append(p)
            if len(calls) == 1:
                msg = "External data path validation failed: escapes model directory"
                raise RuntimeError(msg)
            assert (p / "genai_config.json").exists()
            assert (p / "onnx" / "model.onnx").exists()
            assert (p / "onnx" / "model.onnx.data").exists()
            assert (p / "tokenizer.json").exists()
            return Mock()

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=fake_model_cls),
            patch("onnxruntime_genai.Tokenizer", return_value=Mock()),
            model.load_model("fake/rel-subdir") as ctx,
        ):
            assert calls[0] == tmp_path
            assert Path(ctx.model_path) == calls[1]

        assert not calls[1].exists()

    def test_load_model_logs_when_default_onnx_missing_for_synthesis(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _write_minimal_hf_repo(tmp_path, onnx_filename="model_q4f16.onnx")

        with (
            _patch_snapshot(tmp_path),
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
        ):
            ctx = model.load_model("fake/quantized-only")

        assert ctx.og_model is None
        assert "Cannot synthesize genai_config.json" in caplog.text

    def test_load_model_cleans_up_staged_dir_and_falls_back_on_og_error(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path)
        staged_paths: list[Path] = []
        fake_raw_tokenizer = Mock()

        def failing_model(path: str) -> Mock:
            staged_paths.append(Path(path))
            msg = "unsupported graph"
            raise RuntimeError(msg)

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=failing_model),
            patch("tokenizers.Tokenizer.from_file", return_value=fake_raw_tokenizer),
        ):
            ctx = model.load_model("fake/unsupported")

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()
        assert ctx.og_model is None
        assert ctx.model_path == str(onnx_dir)

    def test_load_model_cleans_up_staged_dir_when_og_tokenizer_fails(
        self,
        tmp_path: Path,
    ) -> None:
        _write_minimal_hf_repo(tmp_path)
        staged_paths: list[Path] = []

        def capture_model(path: str) -> Mock:
            staged_paths.append(Path(path))
            return Mock()

        with (
            _patch_snapshot(tmp_path),
            patch("onnxruntime_genai.Model", side_effect=capture_model),
            patch(
                "onnxruntime_genai.Tokenizer",
                side_effect=RuntimeError("bad tokenizer"),
            ),
            pytest.raises(RuntimeError, match="bad tokenizer"),
        ):
            model.load_model("fake/bad-tok")

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()


class TestPositionIdsAndContextLength:
    @pytest.mark.parametrize(
        ("inputs", "expected"),
        [
            ([("input_ids", "tensor(int64)")], None),
            (
                [("input_ids", "tensor(int64)"), ("position_ids", "tensor(int64)")],
                np.int64,
            ),
            (
                [("input_ids", "tensor(int64)"), ("position_ids", "tensor(int32)")],
                np.int32,
            ),
        ],
    )
    def test_position_ids_dtype_detection(
        self,
        inputs: list[tuple[str, str]],
        expected: type[np.integer] | None,
    ) -> None:
        metas = []
        for name, typ in inputs:
            m = Mock()
            m.name = name
            m.type = typ
            metas.append(m)
        fake_session = Mock()
        fake_session.get_inputs.return_value = metas

        ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        with patch("onnxruntime.InferenceSession", return_value=fake_session):
            first = ctx.position_ids_dtype
            second = ctx.position_ids_dtype

        expected_dtype = np.dtype(expected) if expected is not None else None
        assert first == expected_dtype
        assert second == expected_dtype
        fake_session.get_inputs.assert_called_once()

    def test_load_model_populates_max_context_length_from_config(
        self,
        tmp_path: Path,
    ) -> None:
        cfg = dict(_MINIMAL_HF_CONFIG, max_position_embeddings=4096)
        _write_minimal_hf_repo(tmp_path, config=cfg)

        with (
            _patch_snapshot(tmp_path),
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
        ):
            ctx = model.load_model("fake/ctx", backend="onnxruntime_optimized")

        assert ctx.max_context_length == 4096

    def test_load_model_populates_max_context_length_from_genai_config(
        self,
        tmp_path: Path,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(tmp_path)
        (onnx_dir / "genai_config.json").write_text(
            json.dumps({"model": {"context_length": 2048}}),
        )

        with (
            _patch_snapshot(tmp_path),
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
        ):
            ctx = model.load_model("fake/genai-ctx", backend="onnxruntime_optimized")

        assert ctx.max_context_length == 2048


class TestDownloadPatterns:
    def test_selects_default_onnx_and_shards_skipping_other_variants(self) -> None:
        repo_files = [
            "README.md",
            ".gitattributes",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "onnx/model.onnx",
            "onnx/model.onnx_data",
            "onnx/model.onnx.data",
            "onnx/model.onnx.data_0",
            "onnx/model_fp16.onnx",
            "onnx/model_fp16.onnx_data",
            "onnx/model_q4.onnx",
            "onnx/model_q4.onnx_data",
            "onnx/genai_config.json",
        ]
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/smol",
                backend="onnxruntime_optimized",
            )

        assert plan is not None
        assert plan.model_subdir == "onnx"
        assert "onnx/model.onnx" in plan.patterns
        assert "onnx/model.onnx_data" in plan.patterns
        assert "onnx/model.onnx.data" in plan.patterns
        assert "onnx/model.onnx.data_0" in plan.patterns
        assert "config.json" in plan.patterns
        assert "tokenizer.json" in plan.patterns
        assert "tokenizer_config.json" in plan.patterns
        assert "onnx/genai_config.json" not in plan.patterns
        assert "onnx/model_fp16.onnx" not in plan.patterns
        assert "onnx/model_q4.onnx" not in plan.patterns
        assert "README.md" not in plan.patterns

    def test_selects_root_model_onnx_fallback(self) -> None:
        repo_files = ["config.json", "tokenizer.json", "model.onnx", "model_q4.onnx"]
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/flat",
                backend="onnxruntime_optimized",
            )

        assert plan is not None
        assert plan.model_subdir is None
        assert "model.onnx" in plan.patterns
        assert "model_q4.onnx" not in plan.patterns

    @pytest.mark.parametrize("backend", ["onnxruntime_genai", None])
    def test_uses_nested_genai_config_for_genai_or_default_backend(
        self,
        tmp_path: Path,
        backend: str | None,
    ) -> None:
        repo_files = [
            "config.json",
            "tokenizer.json",
            "onnx/model.onnx",
            "onnx/model.onnx_data",
            "onnxruntime/cpu_and_mobile/cpu-int4/genai_config.json",
            "onnxruntime/cpu_and_mobile/cpu-int4/model.onnx",
            "onnxruntime/cuda/cuda-int4/genai_config.json",
            "onnxruntime/cuda/cuda-int4/model.onnx",
        ]
        gc_path = tmp_path / "genai_config.json"
        gc_path.write_text(
            json.dumps({"model": {"decoder": {"filename": "model.onnx"}}}),
        )
        with (
            patch("huggingface_hub.HfApi") as mock_api_cls,
            patch("huggingface_hub.hf_hub_download", return_value=str(gc_path)),
        ):
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan("fake/qwen3", backend=backend)

        assert plan is not None
        assert plan.model_subdir == "onnxruntime/cpu_and_mobile/cpu-int4"
        assert "onnxruntime/cpu_and_mobile/cpu-int4/genai_config.json" in plan.patterns
        assert "onnxruntime/cpu_and_mobile/cpu-int4/model.onnx" in plan.patterns
        assert "onnxruntime/cuda/cuda-int4/model.onnx" not in plan.patterns
        assert "onnx/model.onnx" not in plan.patterns

    def test_prefers_default_onnx_over_nested_genai_for_ort_backend(self) -> None:
        repo_files = [
            "config.json",
            "tokenizer.json",
            "onnx/model.onnx",
            "onnx/model.onnx_data",
            "onnxruntime/cpu_and_mobile/cpu-int4/genai_config.json",
            "onnxruntime/cpu_and_mobile/cpu-int4/model.onnx",
        ]
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/qwen3",
                backend="onnxruntime_optimized",
            )

        assert plan is not None
        assert plan.model_subdir == "onnx"
        assert "onnx/model.onnx" in plan.patterns
        assert "onnx/model.onnx_data" in plan.patterns
        assert "onnxruntime/cpu_and_mobile/cpu-int4/model.onnx" not in plan.patterns

    def test_normalizes_root_genai_config_dot_slash_filename(
        self,
        tmp_path: Path,
    ) -> None:
        repo_files = [
            "config.json",
            "tokenizer.json",
            "genai_config.json",
            "model.onnx",
        ]
        gc_path = tmp_path / "genai_config.json"
        gc_path.write_text(
            json.dumps({"model": {"decoder": {"filename": "./model.onnx"}}}),
        )
        with (
            patch("huggingface_hub.HfApi") as mock_api_cls,
            patch("huggingface_hub.hf_hub_download", return_value=str(gc_path)),
        ):
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/dot-slash",
                backend="onnxruntime_genai",
            )

        assert plan is not None
        assert "genai_config.json" in plan.patterns
        assert "model.onnx" in plan.patterns

    def test_ignores_stale_genai_decoder_filename_and_excludes_stale_config(
        self,
        tmp_path: Path,
    ) -> None:
        repo_files = [
            "config.json",
            "tokenizer.json",
            "genai_config.json",
            "onnx/model_q4f16.onnx",
            "onnx/model_q4f16.onnx_data",
        ]
        gc_path = tmp_path / "genai_config.json"
        # Points at nonexistent model.onnx (matches Qwen3-0.6B-DQ-ONNX quirk).
        gc_path.write_text(
            json.dumps({"model": {"decoder": {"filename": "model.onnx"}}}),
        )
        with (
            patch("huggingface_hub.HfApi") as mock_api_cls,
            patch("huggingface_hub.hf_hub_download", return_value=str(gc_path)),
        ):
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/qwen3-dq",
                backend="onnxruntime_genai",
            )

        assert plan is not None
        assert plan.model_subdir == "onnx"
        assert "onnx/model_q4f16.onnx" in plan.patterns
        assert "onnx/model_q4f16.onnx_data" in plan.patterns
        assert "genai_config.json" not in plan.patterns

    def test_returns_none_on_hf_hub_download_error(self) -> None:
        repo_files = [
            "config.json",
            "tokenizer.json",
            "genai_config.json",
            "onnx/model.onnx",
        ]
        with (
            patch("huggingface_hub.HfApi") as mock_api_cls,
            patch(
                "huggingface_hub.hf_hub_download",
                side_effect=OSError("transient error"),
            ),
        ):
            mock_api_cls.return_value.list_repo_files.return_value = repo_files
            plan = model._discover_download_plan(
                "fake/transient",
                backend="onnxruntime_genai",
            )

        assert plan is None

    def test_returns_none_on_hf_api_error(self) -> None:
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.list_repo_files.side_effect = OSError("offline")
            plan = model._discover_download_plan(
                "fake/offline",
                backend="onnxruntime_optimized",
            )

        assert plan is None

    def test_load_model_uses_nested_model_subdir_from_download_plan(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        nested = tmp_path / "onnxruntime" / "cpu_and_mobile" / "cpu-int4"
        nested.mkdir(parents=True)
        (nested / "model.onnx").write_bytes(b"onnx")
        (nested / "genai_config.json").write_text(
            json.dumps(
                {
                    "model": {
                        "context_length": 4096,
                        "decoder": {"filename": "model.onnx"},
                    },
                },
            ),
        )
        (tmp_path / "tokenizer.json").write_text("{}")

        plan = model._DownloadPlan(
            patterns=[
                "tokenizer.json",
                "onnxruntime/cpu_and_mobile/cpu-int4/genai_config.json",
                "onnxruntime/cpu_and_mobile/cpu-int4/model.onnx",
            ],
            model_subdir="onnxruntime/cpu_and_mobile/cpu-int4",
        )
        monkeypatch.setattr(
            model,
            "_discover_download_plan",
            lambda *_args, **_kwargs: plan,
        )
        with (
            patch(
                "perplexity_calculator.model.snapshot_download",
                return_value=str(tmp_path),
            ) as mock_dl,
            patch("onnxruntime_genai.Model") as mock_og_model,
            patch("onnxruntime_genai.Tokenizer") as mock_og_tok,
        ):
            mock_og_tok.return_value.to_token_id.return_value = None
            mock_og_tok.return_value.bos_token_id = None
            ctx = model.load_model("fake/repo", backend=None)

        mock_dl.assert_called_once_with(
            repo_id="fake/repo",
            allow_patterns=plan.patterns,
        )
        mock_og_model.assert_called_once_with(str(nested))
        assert ctx.model_path == str(nested)
        assert ctx.max_context_length == 4096

    def test_prefers_known_fallback_order_when_default_missing(self) -> None:
        files = [
            "config.json",
            "tokenizer.json",
            "onnx/model_bnb4.onnx",
            "onnx/model_fp16.onnx",
            "onnx/model_q4.onnx",
        ]
        fake_api = Mock()
        fake_api.list_repo_files.return_value = files
        with patch("huggingface_hub.HfApi", return_value=fake_api):
            plan = model._discover_download_plan(
                "fake/no-default",
                backend="onnxruntime_optimized",
            )

        assert plan is not None
        assert "onnx/model_fp16.onnx" in plan.patterns
        assert "onnx/model_bnb4.onnx" not in plan.patterns


class TestModelCompatAndLifecycle:
    def test_close_releases_runtimes_and_blocks_ort_reload(self) -> None:
        temp_dir = tempfile.TemporaryDirectory(prefix="ppl-close-")
        staged = Path(temp_dir.name)
        with model.ModelContext(
            model_path=str(staged),
            tokenizer=Mock(),
            og_model=Mock(),
            _temp_dir=temp_dir,
        ) as ctx:
            ctx._ort_session = Mock()
            ctx._empty_past_key_values = {"past_key_values.0.key": np.zeros((1, 0))}
            ctx._position_ids_checked = True
            ctx._position_ids_dtype = np.dtype(np.int64)
            ctx._has_use_cache_branch = True

        assert not staged.exists()
        assert ctx.og_model is None
        assert ctx._ort_session is None
        assert ctx._empty_past_key_values is None
        assert ctx._position_ids_dtype is None
        assert ctx._position_ids_checked is False
        assert ctx._has_use_cache_branch is None
        with pytest.raises(RuntimeError, match="closed"):
            _ = ctx.ort_session
        ctx.close()  # idempotent

    @pytest.mark.parametrize(
        "fallback_name",
        ["decoder_model_merged.onnx", "model_q4.onnx"],
    )
    def test_ort_session_falls_back_to_known_onnx_filenames(
        self,
        tmp_path: Path,
        fallback_name: str,
    ) -> None:
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        onnx_path = onnx_dir / fallback_name
        onnx_path.write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(onnx_dir), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            _ = ctx.ort_session

        mock_session.assert_called_once_with(str(onnx_path))

    def test_ort_session_does_not_fallback_when_genai_config_exists(
        self,
        tmp_path: Path,
    ) -> None:
        (tmp_path / "genai_config.json").write_text(
            json.dumps({"model": {"decoder": {"filename": "missing.onnx"}}}),
        )
        (tmp_path / "model_q4.onnx").write_bytes(b"onnx")

        ctx = model.ModelContext(model_path=str(tmp_path), tokenizer=Mock())
        with patch("onnxruntime.InferenceSession") as mock_session:
            _ = ctx.ort_session

        mock_session.assert_called_once_with(str(tmp_path / "missing.onnx"))

    def test_has_use_cache_branch_detection(self) -> None:
        fake_meta = Mock()
        fake_meta.name = "use_cache_branch"
        fake_session = Mock()
        fake_session.get_inputs.return_value = [fake_meta]

        ctx = model.ModelContext(model_path="/fake", tokenizer=Mock())
        with patch("onnxruntime.InferenceSession", return_value=fake_session):
            assert ctx.has_use_cache_branch is True
            assert ctx.has_use_cache_branch is True
        fake_session.get_inputs.assert_called_once()

    def test_unsupported_model_type_falls_back_and_cleans_up(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        onnx_dir = _write_minimal_hf_repo(
            tmp_path,
            config={**_MINIMAL_HF_CONFIG, "model_type": "gpt_neox"},
        )
        monkeypatch.setattr(
            model,
            "_discover_download_plan",
            lambda *_args, **_kwargs: None,
        )
        staged_paths: list[Path] = []

        def reject_gpt_neox(path: str) -> Mock:
            staged_paths.append(Path(path))
            msg = "Unsupported model_type in config.json: gpt_neox"
            raise RuntimeError(msg)

        with (
            patch(
                "perplexity_calculator.model.snapshot_download",
                return_value=str(tmp_path),
            ),
            patch("onnxruntime_genai.Model", side_effect=reject_gpt_neox),
            patch("tokenizers.Tokenizer.from_file", return_value=Mock()),
            model.load_model("fake/pythia") as ctx,
        ):
            assert ctx.og_model is None
            assert ctx.model_path == str(onnx_dir)

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()

    def test_build_genai_config_preserves_deep_layer_counts(self) -> None:
        hf_cfg = {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_size": 576,
            "max_position_embeddings": 4096,
            "model_type": "llama",
            "num_attention_heads": 9,
            "num_hidden_layers": 80,
            "num_key_value_heads": 3,
            "vocab_size": 65536,
        }

        result = model._build_genai_config(hf_cfg)

        assert result is not None
        decoder = result["model"]["decoder"]
        assert decoder["num_hidden_layers"] == 80
        assert decoder["num_key_value_heads"] == 3
        assert decoder["head_size"] == 64
