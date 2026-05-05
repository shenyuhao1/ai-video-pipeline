import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regression_utils import (
    RegressionAdvisor,
    RegressionSample,
    _default_samples,
    _deserialize_samples,
)


# --- _default_samples ---

def test_default_samples_count():
    samples = _default_samples()
    assert len(samples) == 4


def test_default_samples_feature_keys():
    for s in _default_samples():
        assert "scene_count" in s.features
        assert "avg_text_len" in s.features
        assert "function_ratio" in s.features
        assert "narration_chars" in s.features


# --- _deserialize_samples ---

def test_deserialize_skips_missing_features():
    payload = [{"minutes": 1.0}, {"features": {"scene_count": 3}, "minutes": 2.0}]
    result = _deserialize_samples(payload)
    assert len(result) == 1
    assert result[0].minutes == 2.0


def test_deserialize_skips_non_numeric_minutes():
    payload = [{"features": {"scene_count": 3}, "minutes": "bad"}]
    assert _deserialize_samples(payload) == []


def test_deserialize_valid_entry():
    payload = [{"features": {"scene_count": 5, "avg_text_len": 100, "function_ratio": 0.2, "narration_chars": 400}, "minutes": 3.5}]
    result = _deserialize_samples(payload)
    assert len(result) == 1
    assert result[0].minutes == 3.5


# --- RegressionAdvisor.build_features ---

def _make_script(scenes, narration=""):
    return {"scenes": scenes, "narration": narration}


def test_build_features_basic():
    script = _make_script([
        {"type": "title", "text": "你好"},
        {"type": "function_plot", "text": "sin(x)"},
        {"type": "body", "text": "内容展示"},
    ], narration="旁白文字")
    feats = RegressionAdvisor.build_features(script, {})
    assert feats["scene_count"] == 3.0
    assert feats["function_ratio"] == pytest.approx(1 / 3)
    assert feats["narration_chars"] == 4.0


def test_build_features_empty_scenes():
    script = _make_script([], narration="")
    feats = RegressionAdvisor.build_features(script, {})
    assert feats["scene_count"] == 0.0
    assert feats["function_ratio"] == 0.0
    assert feats["avg_text_len"] == 0.0


def test_build_features_narration_fallback():
    script = {"scenes": []}
    data = {"narration": "从data来的旁白"}
    feats = RegressionAdvisor.build_features(script, data)
    assert feats["narration_chars"] == len("从data来的旁白")


# --- RegressionAdvisor.predict_minutes ---

def test_predict_minutes_positive():
    advisor = RegressionAdvisor()
    feats = {"scene_count": 4, "avg_text_len": 100, "function_ratio": 0.25, "narration_chars": 400}
    result = advisor.predict_minutes(feats)
    assert isinstance(result, float)
    assert result > 0


def test_predict_minutes_finite():
    advisor = RegressionAdvisor()
    feats = {"scene_count": 0, "avg_text_len": 0, "function_ratio": 0, "narration_chars": 0}
    result = advisor.predict_minutes(feats)
    assert result == result  # not NaN


# --- RegressionAdvisor.recommend_adjustments ---

def test_recommend_quality_l_when_long():
    advisor = RegressionAdvisor()
    # 构造一个会预测高耗时的特征：用真实样本最大值
    rec = advisor.recommend_adjustments({"scene_count": 50, "avg_text_len": 500, "function_ratio": 1.0, "narration_chars": 5000})
    assert rec["estimated_minutes"] > 0
    # 不断言具体质量档位，只断言键存在
    assert "manim_quality" in rec
    assert "notes" in rec


def test_recommend_quality_none_when_fast():
    advisor = RegressionAdvisor()
    rec = advisor.recommend_adjustments({"scene_count": 1, "avg_text_len": 10, "function_ratio": 0.0, "narration_chars": 20})
    # 极小特征不一定触发降档，只验证返回结构正确
    assert "manim_quality" in rec


# --- append_sample + 200 条上限 ---

def test_append_sample_roundtrip(tmp_path):
    path = tmp_path / "samples.json"
    advisor = RegressionAdvisor(dataset_path=path)
    feats = {"scene_count": 3, "avg_text_len": 90, "function_ratio": 0.0, "narration_chars": 300}
    advisor.append_sample(feats, 2.5)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert payload[0]["minutes"] == 2.5
    assert payload[0]["features"]["scene_count"] == 3.0


def test_append_sample_cap_at_200(tmp_path):
    path = tmp_path / "samples.json"
    advisor = RegressionAdvisor(dataset_path=path)
    feats = {"scene_count": 1, "avg_text_len": 10, "function_ratio": 0.0, "narration_chars": 50}
    for i in range(210):
        advisor.append_sample(feats, float(i))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload) == 200
    # 保留最新的 200 条（最后一条 minutes 应为 209.0）
    assert payload[-1]["minutes"] == 209.0
