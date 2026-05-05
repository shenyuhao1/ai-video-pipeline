import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from regression_utils import RegressionAdvisor

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover
    requests = None


class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails."""


@dataclass
class PipelineConfig:
    workspace: Path
    data_source: Optional[Path] = None
    music_track: Optional[Path] = None
    dify_api_url: str = "https://api.dify.ai/v1"
    dify_api_key: Optional[str] = None
    dify_workflow_id: Optional[str] = None
    dify_input_field: str = "prompt"
    dify_user_id: str = "pipeline-runner"
    tts_model: str = "tts_models/zh-CN/baker/tacotron2-DDC-GST"
    whisper_model: str = "base"
    use_whisper: bool = False
    manim_quality: str = "l"  # l, m, h, k map to Manim presets
    manim_output_name: str = "manim_clip"

    @classmethod
    def from_env(cls, args: argparse.Namespace) -> "PipelineConfig":
        workspace = Path(__file__).resolve().parents[1]
        data_source = cls._resolve_optional_path(args.data or os.getenv("DATA_SOURCE_PATH"))
        music_track = cls._resolve_optional_path(args.music or os.getenv("MUSIC_TRACK"))
        return cls(
            workspace=workspace,
            data_source=data_source,
            music_track=music_track,
            dify_api_url=os.getenv("DIFY_API_URL", "https://api.dify.ai/v1"),
            dify_api_key=os.getenv("DIFY_API_KEY"),
            dify_workflow_id=os.getenv("DIFY_WORKFLOW_ID"),
            dify_input_field=os.getenv("DIFY_INPUT_FIELD", "prompt"),
            dify_user_id=os.getenv("DIFY_USER_ID", "pipeline-runner"),
            tts_model=os.getenv("TTS_MODEL_ID", "tts_models/zh-CN/baker/tacotron2-DDC-GST"),
            whisper_model=os.getenv("WHISPER_MODEL_ID", "base"),
            use_whisper=getattr(args, "use_whisper", False) or os.getenv("USE_WHISPER", "").lower() in ("1", "true", "yes"),
            manim_quality=os.getenv("MANIM_QUALITY", "l"),
            manim_output_name=os.getenv("MANIM_OUTPUT_NAME", "manim_clip"),
        )

    @staticmethod
    def _resolve_optional_path(value: Optional[str]) -> Optional[Path]:
        if not value:
            return None
        return Path(value).expanduser().resolve()


@dataclass
class PipelinePaths:
    workspace: Path
    artifacts: Path = field(init=False)
    scene_file: Path = field(init=False)
    raw_video: Path = field(init=False)
    narration_wav: Path = field(init=False)
    subtitles: Path = field(init=False)
    final_video: Path = field(init=False)
    media_root: Path = field(init=False)

    def __post_init__(self) -> None:
        self.artifacts = self.workspace / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.scene_file = self.artifacts / "generated_scene.py"
        self.raw_video = self.artifacts / "manim_raw.mp4"
        self.narration_wav = self.artifacts / "narration.wav"
        self.subtitles = self.artifacts / "subtitles.srt"
        self.final_video = self.artifacts / "final_video.mp4"
        self.media_root = self.workspace / "media"
        self.media_root.mkdir(parents=True, exist_ok=True)


class DataIngestor:
    def __init__(self, source: Optional[Path]) -> None:
        self.source = source

    def load(self) -> Dict[str, Any]:
        if not self.source:
            return {
                "title": "AI视频自动化演示",
                "content": "演示从数据到视频的自动化流水线。",
                "narration": "欢迎观看，本视频由AI自动生成，包括动画、解说、字幕和配乐。",
            }
        if not self.source.exists():
            raise PipelineError(f"Data file not found: {self.source}")
        if self.source.suffix.lower() == ".json":
            return json.loads(self.source.read_text(encoding="utf-8"))
        raise PipelineError(f"Unsupported data source: {self.source}")


class DifyOrchestrator:
    def __init__(
        self,
        api_url: str,
        api_key: Optional[str],
        workflow_id: Optional[str],
        input_field: str = "prompt",
        user_id: str = "pipeline-runner",
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.workflow_id = workflow_id
        self.input_field = input_field or "prompt"
        self.user_id = user_id or "pipeline-runner"

    def generate_script(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.api_key and self.workflow_id and requests:
            try:
                payload = {
                    "inputs": self._build_inputs(data),
                    "response_mode": "blocking",
                    "user": self._resolve_user(data),
                }
                headers = {"Authorization": f"Bearer {self.api_key}"}
                url = f"{self.api_url}/workflows/{self.workflow_id}/run"
                response = requests.post(url, json=payload, headers=headers, timeout=120)
                response.raise_for_status()
                result = response.json()
                script = self._coerce_script_payload(result)
                if script and "scenes" in script:
                    return script
            except Exception as err:  # pragma: no cover - network variability
                detail = ""
                if hasattr(err, "response") and getattr(err, "response") is not None:
                    try:
                        detail = f" Response: {err.response.text}"
                    except Exception:  # pragma: no cover
                        detail = ""
                logging.warning("Falling back to local script generator: %s%s", err, detail)
        return self._fallback_script(data)

    def _build_inputs(self, data: Dict[str, Any]) -> Dict[str, Any]:
        inputs: Dict[str, Any] = {
            "title": data.get("title"),
            "content": data.get("content"),
            "narration": data.get("narration"),
        }
        composed = self._compose_prompt(data)
        inputs[self.input_field] = composed
        return {key: value for key, value in inputs.items() if value}

    def _resolve_user(self, data: Dict[str, Any]) -> str:
        return data.get("user_id") or self.user_id

    @staticmethod
    def _compose_prompt(data: Dict[str, Any]) -> str:
        parts = []
        if data.get("title"):
            parts.append(f"标题：{data['title']}")
        if data.get("content"):
            parts.append(f"内容：{data['content']}")
        if data.get("narration"):
            parts.append(f"旁白：{data['narration']}")
        if not parts:
            return ""
        return "\n".join(parts)

    def _coerce_script_payload(self, payload: Any) -> Optional[Dict[str, Any]]:
        if payload is None:
            return None

        queue: List[Any] = [payload]
        while queue:
            current = queue.pop(0)
            if current is None:
                continue
            if isinstance(current, str):
                stripped = current.strip()
                if not stripped:
                    continue
                try:
                    current = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
            if isinstance(current, dict):
                scenes = current.get("scenes")
                if isinstance(scenes, list):
                    return current
                for key in ("data", "result", "output", "outputs"):
                    if key in current:
                        queue.append(current[key])
            elif isinstance(current, list):
                queue.extend(current)
        return None

    @staticmethod
    def _fallback_script(data: Dict[str, Any]) -> Dict[str, Any]:
        title = data.get("title", "自动化视频")
        content = data.get("content", "展示流水线能力")
        narration = data.get("narration", content)
        return {
            "scenes": [
                {"type": "title", "text": title},
                {
                    "type": "function_plot",
                    "text": "正弦节奏",
                    "expression": "sin(x)",
                    "x_range": [-6.5, 6.5, 1],
                    "y_range": [-1.2, 1.2, 0.5],
                    "color": "#00b0ff",
                },
                {"type": "body", "text": content},
            ],
            "narration": narration,
        }


class SceneTemplateRenderer:
    ALLOWED_FUNCTIONS = ("sin", "cos", "tan", "exp", "log", "sqrt", "abs")

    def __init__(self, paths: PipelinePaths) -> None:
        self.paths = paths

    def write(self, script: Dict[str, Any]) -> Path:
        code = self._build_scene_code(script)
        self.paths.scene_file.write_text(code, encoding="utf-8")
        return self.paths.scene_file

    @staticmethod
    def _build_scene_code(script: Dict[str, Any]) -> str:
        lines: List[str] = [
            "from manim import *",
            "from manim.utils.color import ManimColor as Color",
            "import numpy as np",
            "",
            "class AutoScene(Scene):",
            "    def construct(self):",
        ]
        lines.append("        self.camera.background_color = '#0b0f19'")
        lines.append("        title = Text('自动演示', font_size=68).to_edge(UP)")
        lines.append("        self.play(FadeIn(title))")
        lines.append("        self.wait(0.5)")
        lines.append("        self.play(FadeOut(title))")
        for idx, entry in enumerate(script.get("scenes", []), start=1):
            text = entry.get("text") or entry.get("desc") or ""
            scene_type = (entry.get("type") or "body").lower()
            safe_text = json.dumps(text)
            lines.extend(SceneTemplateRenderer._build_visual_block(scene_type, safe_text, idx, entry))
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _build_visual_block(scene_type: str, safe_text: str, idx: int, entry: Dict[str, Any]) -> List[str]:
        block: List[str] = [f"        # scene {idx}: {scene_type}"]
        if scene_type == "title":
            block.append("        headline = Text(" + safe_text + ", font_size=72, color=YELLOW)\n")
            block.append("        self.play(Write(headline))")
            block.append("        self.wait(0.5)")
            block.append("        self.play(FadeOut(headline))")
            return block

        if scene_type == "equation":
            block.append("        try:")
            block.append("            brace = SurroundingRectangle(MathTex(" + safe_text + "), color=BLUE)")
            block.append("            formula = MathTex(" + safe_text + ").scale(1.1)")
            block.append("            group = VGroup(formula, brace)")
            block.append("            self.play(Create(brace))")
            block.append("            self.play(Write(formula))")
            block.append("            self.play(group.animate.shift(UP*0.5))")
            block.append("            self.wait(0.5)")
            block.append("            self.play(FadeOut(group))")
            block.append("        except Exception:")
            block.append("            fallback = Text(" + safe_text + ", font_size=48, color=BLUE)")
            block.append("            self.play(Write(fallback))")
            block.append("            self.wait(0.5)")
            block.append("            self.play(FadeOut(fallback))")
            return block

        if scene_type in {"function_plot", "plot", "function", "graph"}:
            block.extend(SceneTemplateRenderer._build_function_plot_block(entry, safe_text))
            return block

        block.append("        box = RoundedRectangle(corner_radius=0.3, height=3, width=6, fill_color=WHITE, fill_opacity=0.08)")
        block.append("        paragraph = Paragraph(" + safe_text + ", alignment='center', line_spacing=0.8).scale(0.7)")
        block.append("        group = VGroup(box, paragraph)")
        block.append("        group.arrange(DOWN, buff=0.4)")
        block.append("        self.play(FadeIn(box))")
        block.append("        self.play(Write(paragraph))")
        block.append("        self.wait(0.5)")
        block.append("        self.play(FadeOut(group))")
        return block

    @staticmethod
    def _build_function_plot_block(entry: Dict[str, Any], safe_text: str) -> List[str]:
        expression = entry.get("expression") or entry.get("formula") or entry.get("func") or "sin(x)"
        expression, extra_symbols = SceneTemplateRenderer._sanitize_expression(expression)
        x_range = SceneTemplateRenderer._coerce_range(entry.get("x_range"), [-6.5, 6.5, 1])
        y_range = SceneTemplateRenderer._coerce_range(entry.get("y_range"), [-1.2, 1.2, 0.5])
        color_expr = SceneTemplateRenderer._coerce_color(entry.get("color") or "#00b0ff")
        block: List[str] = []
        block.extend(SceneTemplateRenderer._build_parameter_assignments(extra_symbols, entry))
        block.append(
            "        axes = Axes(x_range=[%s, %s, %s], y_range=[%s, %s, %s], x_length=10, y_length=5, axis_config={'include_tip': False})"
            % (
                SceneTemplateRenderer._fmt_num(x_range[0]),
                SceneTemplateRenderer._fmt_num(x_range[1]),
                SceneTemplateRenderer._fmt_num(x_range[2]),
                SceneTemplateRenderer._fmt_num(y_range[0]),
                SceneTemplateRenderer._fmt_num(y_range[1]),
                SceneTemplateRenderer._fmt_num(y_range[2]),
            )
        )
        block.append("        self.play(Create(axes))")
        block.append(f"        plot = axes.plot(lambda x: {expression}, color={color_expr})")
        block.append("        self.play(Create(plot), run_time=2)")
        block.append("        caption = Text(" + safe_text + ", font_size=36).next_to(axes, DOWN)")
        block.append("        self.play(FadeIn(caption))")
        block.append("        self.wait(1)")
        block.append("        self.play(FadeOut(VGroup(plot, caption, axes)))")
        return block

    @staticmethod
    def _sanitize_expression(expr: str) -> Tuple[str, List[str]]:
        cleaned = (expr or "").strip()
        if not cleaned:
            return "np.sin(x)", []
        cleaned = cleaned.replace("^", "**")
        if not re.fullmatch(r"[0-9A-Za-z_+\-*/().\s]*", cleaned):
            return "np.sin(x)", []
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned)
        reserved = {
            "x",
            "np",
            "pi",
            "e",
        } | set(SceneTemplateRenderer.ALLOWED_FUNCTIONS)
        func_pattern = re.compile(r"(?<![.])\b(sin|cos|tan|exp|log|sqrt|abs)\b")
        cleaned = func_pattern.sub(lambda m: f"np.{m.group(1)}", cleaned)
        cleaned = re.sub(r"(?<![.])\bpi\b", "np.pi", cleaned)
        cleaned = re.sub(r"(?<![.])\be\b", "np.e", cleaned)
        extras = sorted({token for token in tokens if token not in reserved})
        return cleaned or "np.sin(x)", extras

    @staticmethod
    def _build_parameter_assignments(symbols: List[str], entry: Dict[str, Any]) -> List[str]:
        if not symbols:
            return []
        params = entry.get("parameters") if isinstance(entry.get("parameters"), dict) else {}
        lines: List[str] = []
        for name in symbols:
            raw = params.get(name, 1.0)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = 1.0
            lines.append(f"        {name} = {value}")
        return lines

    @staticmethod
    def _coerce_range(value: Any, default: List[float]) -> List[float]:
        if isinstance(value, (list, tuple)) and len(value) == 3:
            try:
                return [float(value[0]), float(value[1]), float(value[2])]
            except (TypeError, ValueError):
                return default
        return default

    @staticmethod
    def _coerce_color(value: str) -> str:
        if not value:
            return "Color('#00b0ff')"
        if value.startswith("#"):
            return f"Color('{value}')"
        return value.upper()

    @staticmethod
    def _fmt_num(value: float) -> str:
        if value.is_integer():
            return str(int(value))
        return f"{value:.3f}".rstrip("0").rstrip(".")


class ManimRenderer:
    QUALITY_FOLDERS = {
        "l": "480p15",
        "m": "720p30",
        "h": "1080p60",
        "k": "1440p60",
    }

    def __init__(self, paths: PipelinePaths, config: PipelineConfig) -> None:
        self.paths = paths
        self.config = config

    def render(self, scene_file: Path) -> Path:
        quality_flag = f"-q{self.config.manim_quality}" if len(self.config.manim_quality) == 1 else f"-{self.config.manim_quality}"
        cmd = [
            sys.executable,
            "-m",
            "manim",
            quality_flag,
            str(scene_file),
            "AutoScene",
            "-o",
            self.config.manim_output_name,
        ]
        logging.info("Running Manim: %s", " ".join(cmd))
        utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        subprocess.run(cmd, check=True, cwd=self.paths.workspace, env=utf8_env)
        rendered = self._locate_rendered_clip(scene_file)
        shutil.copy2(rendered, self.paths.raw_video)
        return self.paths.raw_video

    def _locate_rendered_clip(self, scene_file: Path) -> Path:
        folder = self.QUALITY_FOLDERS.get(self.config.manim_quality, "480p15")
        candidate = (
            self.paths.workspace
            / "media"
            / "videos"
            / scene_file.stem
            / folder
            / f"{self.config.manim_output_name}.mp4"
        )
        if not candidate.exists():
            raise PipelineError(f"Manim output not found: {candidate}")
        return candidate


class SpeechSynthesizer:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._tts = None

    def synthesize(self, text: str, output_path: Path) -> Path:
        if not text:
            raise PipelineError("Narration text is empty.")
        self._ensure_model()
        self._tts.tts_to_file(text=text, file_path=str(output_path))
        return output_path

    def _ensure_model(self) -> None:
        if self._tts:
            return
        from collections import defaultdict
        from torch.serialization import add_safe_globals
        from TTS.api import TTS
        from TTS.utils.radam import RAdam

        add_safe_globals([RAdam, defaultdict, dict])
        self._tts = TTS(self.model_id)


class SubtitleGenerator:
    # 中文断句符号
    _SPLIT_RE = re.compile(r"(?<=[。！？…\.\!\?])\s*")

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._model = None

    def generate(self, audio_path: Path, output_path: Path) -> Path:
        """Whisper 语音识别生成字幕（可选，精确但慢）。"""
        self._ensure_model()
        segments, _ = self._model.transcribe(str(audio_path))
        with output_path.open("w", encoding="utf-8") as handle:
            for idx, segment in enumerate(segments, start=1):
                handle.write(f"{idx}\n{self._format_time(segment.start)} --> {self._format_time(segment.end)}\n{segment.text}\n\n")
        return output_path

    def generate_from_text(self, text: str, audio_path: Path, output_path: Path) -> Path:
        """直接从旁白文字生成字幕，按句子均分音频时长，无需 Whisper。"""
        try:
            from pydub import AudioSegment
            duration_sec = len(AudioSegment.from_file(str(audio_path))) / 1000.0
        except Exception:
            duration_sec = max(len(text) * 0.3, 3.0)  # 粗估：每字 0.3 秒

        sentences = [s.strip() for s in self._SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            sentences = [text.strip()] if text.strip() else [""]

        per_char = duration_sec / max(sum(len(s) for s in sentences), 1)
        cursor = 0.0
        with output_path.open("w", encoding="utf-8") as handle:
            for idx, sentence in enumerate(sentences, start=1):
                seg_dur = max(len(sentence) * per_char, 0.5)
                end = min(cursor + seg_dur, duration_sec)
                handle.write(f"{idx}\n{self._format_time(cursor)} --> {self._format_time(end)}\n{sentence}\n\n")
                cursor = end
        return output_path

    def _ensure_model(self) -> None:
        if self._model:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(self.model_id)

    @staticmethod
    def _format_time(seconds: float) -> str:
        ms = int((seconds - int(seconds)) * 1000)
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"


class MediaAssembler:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path

    def assemble(
        self,
        video_path: Path,
        narration_path: Path,
        subtitles_path: Path,
        music_path: Optional[Path] = None,
    ) -> Path:
        if not subtitles_path.exists():
            raise PipelineError(f"Subtitle file missing: {subtitles_path}")
        cmd = ["ffmpeg", "-y", "-i", str(video_path), "-i", str(narration_path)]
        filter_segments: List[str] = []
        audio_target = "[aout]"
        if music_path:
            if not music_path.exists():
                raise PipelineError(f"Music track missing: {music_path}")
            cmd += ["-i", str(music_path)]
            filter_segments.append("[1:a]volume=1[a1]")
            filter_segments.append("[2:a]volume=0.4[a2]")
            filter_segments.append("[a1][a2]amix=inputs=2:duration=longest[aout]")
        else:
            filter_segments.append("[1:a]anull[aout]")
        filter_segments.append(self._build_subtitle_filter(subtitles_path))
        cmd += ["-filter_complex", ";".join(filter_segments)]
        cmd += ["-map", "[vout]", "-map", audio_target, "-c:a", "aac", "-shortest", str(self.output_path)]
        logging.info("Running FFmpeg: %s", " ".join(cmd))
        utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        subprocess.run(cmd, check=True, env=utf8_env)
        return self.output_path

    @staticmethod
    def _build_subtitle_filter(subtitles_path: Path) -> str:
        escaped = MediaAssembler._escape_for_ffmpeg(subtitles_path)
        style = "FontName=MicrosoftYaHei,Fontsize=38,MarginV=80,PrimaryColour=&H00FFFFFF&"
        return f"[0:v]subtitles=filename='{escaped}':force_style='{style}'[vout]"

    @staticmethod
    def _escape_for_ffmpeg(path: Path) -> str:
        value = path.resolve().as_posix()
        value = value.replace("'", r"\'")
        for char in (":", "[", "]"):
            value = value.replace(char, f"\\{char}")
        return value


class VideoPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.paths = PipelinePaths(config.workspace)
        self.ingestor = DataIngestor(config.data_source)
        self.orchestrator = DifyOrchestrator(
            config.dify_api_url,
            config.dify_api_key,
            config.dify_workflow_id,
            config.dify_input_field,
            config.dify_user_id,
        )
        self.scene_renderer = SceneTemplateRenderer(self.paths)
        self.manim_renderer = ManimRenderer(self.paths, config)
        self.synthesizer = SpeechSynthesizer(config.tts_model)
        self.subtitle_generator = SubtitleGenerator(config.whisper_model)
        self.assembler = MediaAssembler(self.paths.final_video)
        dataset_candidate = self.config.workspace / "data" / "regression_samples.json"
        self.advisor = RegressionAdvisor(dataset_candidate)

    def run(self, data_override: Optional[Dict[str, Any]] = None, use_regression: bool = False) -> Path:
        original_quality = self.config.manim_quality
        start_time = time.time()
        features: Optional[Dict[str, float]] = None
        try:
            data = data_override or self.ingestor.load()
            logging.info("Data ingested: %s", data.get("title"))
            script = self.orchestrator.generate_script(data)
            logging.info("Script ready with %d scene(s)", len(script.get("scenes", [])))
            features = RegressionAdvisor.build_features(script, data)
            if use_regression:
                self._maybe_apply_regression(script, data, features)
            scene_file = self.scene_renderer.write(script)
            video_path = self.manim_renderer.render(scene_file)
            audio_path = self.synthesizer.synthesize(script.get("narration", ""), self.paths.narration_wav)
            narration_text = script.get("narration", "")
            if self.config.use_whisper:
                logging.info("Subtitle mode: Whisper (speech recognition)")
                subtitle_path = self.subtitle_generator.generate(audio_path, self.paths.subtitles)
            else:
                logging.info("Subtitle mode: text-based (fast)")
                subtitle_path = self.subtitle_generator.generate_from_text(narration_text, audio_path, self.paths.subtitles)
            final_video = self.assembler.assemble(
                video_path=video_path,
                narration_path=audio_path,
                subtitles_path=subtitle_path,
                music_path=self.config.music_track,
            )
            self._record_regression_sample(features, start_time)
            logging.info("Pipeline finished: %s", final_video)
            return final_video
        finally:
            self.config.manim_quality = original_quality

    def _maybe_apply_regression(self, script: Dict[str, Any], data: Dict[str, Any], features: Optional[Dict[str, float]] = None) -> None:
        try:
            scoped_features = features or RegressionAdvisor.build_features(script, data)
            recommendation = self.advisor.recommend_adjustments(scoped_features)
        except Exception as err:
            logging.warning("Regression optimization skipped: %s", err)
            return
        estimate = recommendation.get("estimated_minutes")
        quality = recommendation.get("manim_quality")
        logging.info("Regression estimate %.2f min. %s", estimate or 0.0, recommendation.get("notes", ""))
        if quality and quality != self.config.manim_quality:
            logging.info("Adjusting Manim quality %s -> %s", self.config.manim_quality, quality)
            self.config.manim_quality = quality

    def _record_regression_sample(self, features: Optional[Dict[str, float]], start_time: float) -> None:
        if not features:
            return
        duration_minutes = max(0.01, (time.time() - start_time) / 60)
        try:
            self.advisor.append_sample(features, duration_minutes)
            logging.info("Regression sample logged (%.2f min)", duration_minutes)
        except Exception as err:
            logging.warning("Failed to log regression sample: %s", err)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end video automation pipeline")
    parser.add_argument("--data", help="Path to structured input (JSON)")
    parser.add_argument("--music", help="Optional background music track")
    parser.add_argument("--use-regression", action="store_true", help="Enable regression-based parameter tuning")
    parser.add_argument("--use-whisper", action="store_true", help="Use Whisper speech recognition for subtitles (slower but more accurate)")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config = PipelineConfig.from_env(args)
    pipeline = VideoPipeline(config)
    try:
        result = pipeline.run(use_regression=args.use_regression)
        print(f"全自动视频生成完成：{result}")
    except subprocess.CalledProcessError as err:
        raise PipelineError(f"External command failed: {err}") from err


if __name__ == "__main__":
    main()
