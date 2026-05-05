import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline import (
    DataIngestor,
    DifyOrchestrator,
    MediaAssembler,
    PipelineConfig,
    PipelineError,
    SceneTemplateRenderer,
    SubtitleGenerator,
)


# --- SceneTemplateRenderer._sanitize_expression ---

def test_sanitize_sin():
    result, extras = SceneTemplateRenderer._sanitize_expression("sin(x)")
    assert "np.sin(x)" in result
    assert extras == []


def test_sanitize_caret_to_pow():
    result, _ = SceneTemplateRenderer._sanitize_expression("x^2")
    assert "x**2" in result


def test_sanitize_pi_and_e():
    result, _ = SceneTemplateRenderer._sanitize_expression("pi * e")
    assert "np.pi" in result
    assert "np.e" in result


def test_sanitize_injection_returns_fallback():
    bad_cases = ["__import__('os')", "os.system('rm')", "[][]", "sin[x]"]
    for expr in bad_cases:
        result, _ = SceneTemplateRenderer._sanitize_expression(expr)
        assert result == "np.sin(x)", f"Expected fallback for: {expr!r}, got: {result!r}"


def test_sanitize_empty_returns_fallback():
    result, _ = SceneTemplateRenderer._sanitize_expression("")
    assert result == "np.sin(x)"


def test_sanitize_extra_symbols_detected():
    _, extras = SceneTemplateRenderer._sanitize_expression("a * sin(x) + b")
    assert "a" in extras
    assert "b" in extras


# --- SceneTemplateRenderer._coerce_range ---

def test_coerce_range_valid():
    result = SceneTemplateRenderer._coerce_range([-3, 3, 1], [0, 1, 1])
    assert result == [-3.0, 3.0, 1.0]


def test_coerce_range_wrong_length():
    result = SceneTemplateRenderer._coerce_range([1, 2], [0.0, 1.0, 0.5])
    assert result == [0.0, 1.0, 0.5]


def test_coerce_range_non_numeric():
    result = SceneTemplateRenderer._coerce_range(["a", "b", "c"], [0.0, 1.0, 0.5])
    assert result == [0.0, 1.0, 0.5]


def test_coerce_range_none():
    result = SceneTemplateRenderer._coerce_range(None, [-1.0, 1.0, 0.5])
    assert result == [-1.0, 1.0, 0.5]


# --- SceneTemplateRenderer._coerce_color ---

def test_coerce_color_hex():
    result = SceneTemplateRenderer._coerce_color("#ff0000")
    assert result == "Color('#ff0000')"


def test_coerce_color_named():
    result = SceneTemplateRenderer._coerce_color("blue")
    assert result == "BLUE"


def test_coerce_color_empty():
    result = SceneTemplateRenderer._coerce_color("")
    assert result == "Color('#00b0ff')"


# --- SceneTemplateRenderer._fmt_num ---

def test_fmt_num_integer():
    assert SceneTemplateRenderer._fmt_num(3.0) == "3"


def test_fmt_num_float():
    result = SceneTemplateRenderer._fmt_num(1.5)
    assert result == "1.5"


def test_fmt_num_trailing_zeros_stripped():
    result = SceneTemplateRenderer._fmt_num(1.500)
    assert "0" not in result.split(".")[1] if "." in result else True


# --- SubtitleGenerator._format_time ---

def test_format_time_zero():
    assert SubtitleGenerator._format_time(0.0) == "00:00:00,000"


def test_format_time_one_minute():
    assert SubtitleGenerator._format_time(61.5) == "00:01:01,500"


def test_format_time_one_hour():
    assert SubtitleGenerator._format_time(3661.5) == "01:01:01,500"


# --- MediaAssembler._escape_for_ffmpeg ---

def test_escape_ffmpeg_colons(tmp_path):
    path = tmp_path / "subtitles.srt"
    path.touch()
    escaped = MediaAssembler._escape_for_ffmpeg(path)
    assert "\\:" in escaped


def test_escape_ffmpeg_brackets(tmp_path):
    bracket_dir = tmp_path / "[clips]"
    bracket_dir.mkdir()
    path = bracket_dir / "sub.srt"
    path.touch()
    escaped = MediaAssembler._escape_for_ffmpeg(path)
    assert "\\[" in escaped
    assert "\\]" in escaped


# --- DataIngestor.load ---

def test_data_ingestor_no_source():
    ingestor = DataIngestor(None)
    data = ingestor.load()
    assert "title" in data
    assert "content" in data
    assert "narration" in data


def test_data_ingestor_json(tmp_path):
    f = tmp_path / "input.json"
    f.write_text('{"title": "测试", "content": "内容"}', encoding="utf-8")
    ingestor = DataIngestor(f)
    data = ingestor.load()
    assert data["title"] == "测试"


def test_data_ingestor_missing_file(tmp_path):
    ingestor = DataIngestor(tmp_path / "nonexistent.json")
    with pytest.raises(PipelineError):
        ingestor.load()


def test_data_ingestor_unsupported_extension(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c")
    ingestor = DataIngestor(f)
    with pytest.raises(PipelineError):
        ingestor.load()


# --- DifyOrchestrator._coerce_script_payload ---

def _make_orchestrator():
    return DifyOrchestrator("https://example.com", None, None)


def test_coerce_payload_direct_scenes():
    orch = _make_orchestrator()
    payload = {"scenes": [{"type": "title", "text": "hi"}]}
    result = orch._coerce_script_payload(payload)
    assert result is not None
    assert "scenes" in result


def test_coerce_payload_nested():
    orch = _make_orchestrator()
    payload = {"data": {"result": {"scenes": []}}}
    result = orch._coerce_script_payload(payload)
    assert result is not None


def test_coerce_payload_stringified_json():
    orch = _make_orchestrator()
    import json
    payload = json.dumps({"scenes": [{"type": "body", "text": "ok"}]})
    result = orch._coerce_script_payload(payload)
    assert result is not None
    assert "scenes" in result


def test_coerce_payload_no_scenes_returns_none():
    orch = _make_orchestrator()
    result = orch._coerce_script_payload({"data": "nothing useful"})
    assert result is None


def test_coerce_payload_none():
    orch = _make_orchestrator()
    assert orch._coerce_script_payload(None) is None


# --- DifyOrchestrator._fallback_script ---

def test_fallback_script_has_scenes_and_narration():
    orch = _make_orchestrator()
    result = DifyOrchestrator._fallback_script({"title": "测试", "content": "内容"})
    assert "scenes" in result
    assert isinstance(result["scenes"], list)
    assert len(result["scenes"]) > 0
    assert "narration" in result


# --- DifyOrchestrator._compose_prompt ---

def test_compose_prompt_empty():
    assert DifyOrchestrator._compose_prompt({}) == ""


def test_compose_prompt_partial():
    result = DifyOrchestrator._compose_prompt({"title": "标题"})
    assert "标题" in result
    assert "内容" not in result


def test_compose_prompt_full():
    result = DifyOrchestrator._compose_prompt({"title": "T", "content": "C", "narration": "N"})
    assert "T" in result
    assert "C" in result
    assert "N" in result


# --- PipelineConfig._resolve_optional_path ---

def test_resolve_optional_path_none():
    result = PipelineConfig._resolve_optional_path(None)
    assert result is None


def test_resolve_optional_path_empty():
    result = PipelineConfig._resolve_optional_path("")
    assert result is None


def test_resolve_optional_path_valid(tmp_path):
    result = PipelineConfig._resolve_optional_path(str(tmp_path))
    assert result == tmp_path.resolve()
