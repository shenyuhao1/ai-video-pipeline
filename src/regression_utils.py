from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_FEATURE_NAMES = ("scene_count", "avg_text_len", "function_ratio", "narration_chars")
_MAX_SAMPLE_HISTORY = 200


def _deserialize_samples(payload: List[Dict[str, Any]]) -> List["RegressionSample"]:
    samples: List[RegressionSample] = []
    for entry in payload:
        features = entry.get("features")
        minutes = entry.get("minutes")
        if not isinstance(features, dict):
            continue
        try:
            value = float(minutes)
        except (TypeError, ValueError):
            continue
        samples.append(RegressionSample(features=features, minutes=value))
    return samples


def _default_samples() -> List["RegressionSample"]:
    baseline = [
        {
            "features": {"scene_count": 3, "avg_text_len": 90, "function_ratio": 0.0, "narration_chars": 320},
            "minutes": 1.8,
        },
        {
            "features": {"scene_count": 5, "avg_text_len": 140, "function_ratio": 0.2, "narration_chars": 540},
            "minutes": 3.6,
        },
        {
            "features": {"scene_count": 7, "avg_text_len": 110, "function_ratio": 0.4, "narration_chars": 800},
            "minutes": 5.1,
        },
        {
            "features": {"scene_count": 9, "avg_text_len": 180, "function_ratio": 0.5, "narration_chars": 1120},
            "minutes": 8.4,
        },
    ]
    return [RegressionSample(**sample) for sample in baseline]


@dataclass
class RegressionSample:
    features: Dict[str, float]
    minutes: float


class RegressionAdvisor:
    """Lightweight linear regression helper for pipeline tuning."""

    def __init__(self, dataset_path: Optional[Path] = None) -> None:
        self.dataset_path = dataset_path
        self.samples = self._load_samples_from_source()
        self._weights = self._train_weights()

    def _load_samples_from_source(self) -> List[RegressionSample]:
        if self.dataset_path and self.dataset_path.exists():
            try:
                payload = json.loads(self.dataset_path.read_text(encoding="utf-8"))
                samples = _deserialize_samples(payload) if isinstance(payload, list) else []
                if samples:
                    return samples
            except Exception as err:  # pragma: no cover - defensive IO
                logging.warning("Failed to read regression dataset: %s", err)
        return _default_samples()

    def refresh(self) -> None:
        self.samples = self._load_samples_from_source()
        self._weights = self._train_weights()

    def append_sample(self, features: Dict[str, float], minutes: float) -> None:
        if not self.dataset_path:
            return
        record = {
            "features": {name: float(features.get(name, 0.0)) for name in _FEATURE_NAMES},
            "minutes": float(minutes),
            "timestamp": time.time(),
        }
        try:
            payload: List[Dict[str, Any]]
            if self.dataset_path.exists():
                raw = json.loads(self.dataset_path.read_text(encoding="utf-8"))
                payload = raw if isinstance(raw, list) else []
            else:
                if self.dataset_path.parent:
                    self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
                payload = []
            payload.append(record)
            if len(payload) > _MAX_SAMPLE_HISTORY:
                payload = payload[-_MAX_SAMPLE_HISTORY:]
            self.dataset_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.samples = _deserialize_samples(payload)
            self._weights = self._train_weights()
        except Exception as err:  # pragma: no cover - filesystem variability
            logging.warning("Failed to append regression sample: %s", err)

    def _train_weights(self) -> np.ndarray:
        if not self.samples:
            return np.zeros(len(_FEATURE_NAMES) + 1)
        matrix: List[List[float]] = []
        targets: List[float] = []
        for sample in self.samples:
            matrix.append([float(sample.features.get(name, 0.0)) for name in _FEATURE_NAMES])
            targets.append(float(sample.minutes))
        X = np.array(matrix, dtype=float)
        ones = np.ones((X.shape[0], 1), dtype=float)
        design = np.hstack([X, ones])
        y = np.array(targets, dtype=float)
        weights, *_ = np.linalg.lstsq(design, y, rcond=None)
        return weights

    def predict_minutes(self, features: Dict[str, float]) -> float:
        vector = np.array([float(features.get(name, 0.0)) for name in _FEATURE_NAMES], dtype=float)
        extended = np.append(vector, 1.0)
        if self._weights.size != extended.size:
            return float(vector.mean() / 60 + 2)
        return float(np.dot(extended, self._weights))

    def recommend_adjustments(self, features: Dict[str, float]) -> Dict[str, Any]:
        estimate = max(0.5, self.predict_minutes(features))
        recommendation: Dict[str, Any] = {"estimated_minutes": estimate}
        if estimate >= 8:
            recommendation["manim_quality"] = "l"
        elif estimate >= 4:
            recommendation["manim_quality"] = "m"
        else:
            recommendation["manim_quality"] = None
        recommendation["notes"] = (
            "预计渲染时长较长，建议降低画质以缩短时间"
            if recommendation["manim_quality"]
            else "预计渲染负载正常，可保持当前画质"
        )
        return recommendation

    @staticmethod
    def build_features(script: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, float]:
        scenes = script.get("scenes", []) or []
        scene_count = float(len(scenes))
        text_lengths = [len((scene.get("text") or "").strip()) for scene in scenes if scene.get("text")]
        avg_text = float(sum(text_lengths) / len(text_lengths)) if text_lengths else 0.0
        function_scenes = [scene for scene in scenes if (scene.get("type") or "").lower() in {"function_plot", "plot", "graph", "function"}]
        narration_source = script.get("narration") or data.get("narration") or ""
        features = {
            "scene_count": scene_count,
            "avg_text_len": avg_text,
            "function_ratio": float(len(function_scenes)) / scene_count if scene_count else 0.0,
            "narration_chars": float(len(narration_source)),
        }
        return features
