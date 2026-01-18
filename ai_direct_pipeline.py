"""Standalone pipeline that lets an AI model output Manim instructions directly.

The user only needs to provide a video theme. The AI is prompted (via a Dify-like
workflow) to return strictly JSON with two fields:
- "manim_code": lines that can live inside Scene.construct()
- "narration": Chinese narration text that matches the visuals

If the remote call fails or returns malformed data, a local fallback script is used.
The rest of the media stages (TTS, subtitles, FFmpeg mux) reuse the components from
pipeline.py so we keep audio/subtitle behavior consistent with the main pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover
    requests = None

from pipeline import (  # noqa: E402
    MediaAssembler,
    PipelineConfig,
    PipelineError,
    PipelinePaths,
    SpeechSynthesizer,
    SubtitleGenerator,
)

AI_DIRECT_API_URL = "https://api.qingyuntop.top"
AI_DIRECT_API_KEY = "sk-ROjppeB3ALIwToLfm7v30KTwAUBdBDEsKzeztK8AOI8F63Xr"
SAFE_TOKENS = (
    "Text",
    "Paragraph",
    "MathTex",
    "VGroup",
    "FadeIn",
    "FadeOut",
    "Write",
    "Create",
    "Transform",
    "BarChart",
    "Axes",
    "Line",
    "Dot",
    "Circle",
    "Square",
    "Rectangle",
    "RoundedRectangle",
    "Graph",
    "ValueTracker",
    "self.play",
    "self.wait",
    "self.add",
)
FORBIDDEN_SNIPPETS = (
    "import ",
    "os.",
    "sys.",
    "subprocess",
    "eval(",
    "exec(",
    "open(",
    "__",
)


class AIDirector:
    """Requests full Manim instructions from an AI workflow with fallbacks."""

    def __init__(self, user_id: str = "ai-direct") -> None:
        self.api_url = AI_DIRECT_API_URL.rstrip("/")
        self.api_key = AI_DIRECT_API_KEY
        self.workflow_id = os.getenv("AI_DIRECT_WORKFLOW_ID") or os.getenv("DIFY_WORKFLOW_ID")
        self.user_id = user_id

    def request_script(self, theme: str) -> Dict[str, Any]:
        if self.api_key and self.workflow_id and requests:
            try:
                payload = {
                    "inputs": {"theme": theme, "instructions": self._prompt_contract()},
                    "response_mode": "blocking",
                    "user": self.user_id,
                }
                headers = {"Authorization": f"Bearer {self.api_key}"}
                url = f"{self.api_url}/workflows/{self.workflow_id}/run"
                logging.info("Calling AI director via %s", url)
                resp = requests.post(url, json=payload, headers=headers, timeout=120)
                resp.raise_for_status()
                data = self._coerce_payload(resp.json())
                if data and isinstance(data, dict) and {"manim_code", "narration"}.issubset(data):
                    return data
                logging.warning("AI response missing mandatory fields, using fallback")
            except Exception as exc:  # pragma: no cover - network variability
                logging.warning("AI request failed (%s), using fallback", exc)
        else:
            logging.info("AI credentials missing or requests unavailable, using fallback")
        return self._fallback(theme)

    @staticmethod
    def _prompt_contract() -> str:
        return (
            "请严格只输出 JSON 对象，包含 manim_code 与 narration 两个字段。\n"
            "manim_code 仅允许写在 Scene.construct 方法内可运行的 Manim 代码，禁止 import/系统调用。\n"
            "函数绘图请使用 Axes + axes.plot(lambda x: 表达式, color=...)，并可直接使用 np（系统已提供）。\n"
            "中文标题/标签使用 Text；只有纯 ASCII 数学公式才可用 MathTex，避免中文进入 MathTex。\n"
            "使用 self.play(Create/Write/FadeIn 等) 并合理插入 self.wait，确保画面持续存在。 narration 为匹配画面的中文旁白，总时长 20-40 秒。"
        )

    @staticmethod
    def _coerce_payload(payload: Any) -> Optional[Dict[str, Any]]:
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
                if "manim_code" in current and "narration" in current:
                    return current
                for key in ("data", "result", "output", "outputs"):
                    if key in current:
                        queue.append(current[key])
            elif isinstance(current, list):
                queue.extend(current)
        return None

    @staticmethod
    def _fallback(theme: str) -> Dict[str, Any]:
        lines = [
            f"title = Text('主题：{theme}', font_size=60).to_edge(UP)",
            "self.play(FadeIn(title))",
            "self.wait(0.6)",
            "axes = Axes(x_range=[-6.5, 6.5, 1], y_range=[-1.2, 1.2, 0.5], x_length=10, y_length=5, axis_config={'include_tip': False})",
            "self.play(Create(axes))",
            "curve = axes.plot(lambda x: np.sin(x), color=BLUE)",
            "self.play(Create(curve), run_time=2)",
            "label = Text('y = sin(x)', font_size=36, color=BLUE).next_to(axes, DOWN)",
            "self.play(FadeIn(label))",
            "self.wait(1)",
            "self.play(FadeOut(VGroup(curve, axes, label, title)))",
        ]
        narration = f"即使未能连接 AI，也会用正弦函数展示“{theme}”的核心节奏。"
        return {"manim_code": "\n".join(lines), "narration": narration}


def sanitize_code(manim_code: str) -> str:
    code = manim_code.strip()
    if not code:
        raise PipelineError("AI 返回的 Manim 指令为空")
    code = code.replace("Title(", "Text(")
    for snippet in FORBIDDEN_SNIPPETS:
        if snippet in code:
            raise PipelineError(f"检测到禁止片段: {snippet}")
    if not any(token in code for token in SAFE_TOKENS):
        logging.warning("AI 指令未包含常见安全 token，渲染可能失败")
    return code


class AISceneRenderer:
    def __init__(self, paths: PipelinePaths, config: PipelineConfig) -> None:
        self.paths = paths
        self.config = config

    def write_scene(self, manim_code: str) -> Path:
        target = self.paths.artifacts / "generated_ai_scene.py"
        lines = [
            "from manim import *",
            "import numpy as np",
            "",
            "class AutoAIScene(Scene):",
            "    def construct(self):",
            "        self.camera.background_color = '#0b0f19'",
            "        try:",
        ]
        for raw_line in manim_code.splitlines():
            lines.append(f"            {raw_line}")
        lines += [
            "        except Exception as e:",
            "            title = Text('渲染异常，已使用函数图像兜底', font_size=42, color=YELLOW).to_edge(UP)",
            "            self.play(FadeIn(title))",
            "            axes = Axes(",
            "                x_range=[-6.5, 6.5, 1],",
            "                y_range=[-1.2, 1.2, 0.5],",
            "                x_length=10,",
            "                y_length=5,",
            "                axis_config={'include_tip': False},",
            "            )",
            "            self.play(Create(axes))",
            "            curve = axes.plot(lambda x: np.sin(x), color=BLUE)",
            "            self.play(Create(curve), run_time=2)",
            "            self.wait(1)",
            "            self.play(FadeOut(VGroup(curve, axes, title)))",
            "        finally:",
            "            self.wait(0.3)",
        ]
        target.write_text("\n".join(lines), encoding="utf-8")
        return target

    def render(self, scene_file: Path) -> Path:
        quality = self.config.manim_quality
        quality_flag = f"-q{quality}" if len(quality) == 1 else f"-{quality}"
        cmd = [
            sys.executable,
            "-m",
            "manim",
            quality_flag,
            str(scene_file),
            "AutoAIScene",
            "-o",
            self.config.manim_output_name,
        ]
        logging.info("Running Manim (AI scene): %s", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=self.paths.workspace)
        rendered = self._locate_output(scene_file)
        shutil.copy2(rendered, self.paths.raw_video)
        return self.paths.raw_video

    def _locate_output(self, scene_file: Path) -> Path:
        folders = {"l": "480p15", "m": "720p30", "h": "1080p60", "k": "1440p60"}
        folder = folders.get(self.config.manim_quality, "480p15")
        candidate = (
            self.paths.workspace
            / "media"
            / "videos"
            / scene_file.stem
            / folder
            / f"{self.config.manim_output_name}.mp4"
        )
        if not candidate.exists():
            raise PipelineError(f"未找到 Manim 输出：{candidate}")
        return candidate


def build_config(music: Optional[str]) -> PipelineConfig:
    args = argparse.Namespace(data=None, music=music)
    return PipelineConfig.from_env(args)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI 直出 Manim 指令的独立流水线")
    parser.add_argument("--theme", required=True, help="视频主题（中文）")
    parser.add_argument("--music", help="可选背景音乐路径")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config = build_config(args.music)
    paths = PipelinePaths(config.workspace)

    director = AIDirector(user_id=config.dify_user_id)
    script = director.request_script(args.theme)
    manim_code = sanitize_code(script.get("manim_code", ""))

    renderer = AISceneRenderer(paths, config)
    scene_file = renderer.write_scene(manim_code)
    video_path = renderer.render(scene_file)

    synthesizer = SpeechSynthesizer(config.tts_model)
    narration = script.get("narration", "")
    audio_path = synthesizer.synthesize(narration, paths.narration_wav)

    subtitle_gen = SubtitleGenerator(config.whisper_model)
    subs_path = subtitle_gen.generate(audio_path, paths.subtitles)

    assembler = MediaAssembler(paths.final_video)
    final_video = assembler.assemble(
        video_path=video_path,
        narration_path=audio_path,
        subtitles_path=subs_path,
        music_path=config.music_track,
    )
    print(f"AI 直出视频生成完成：{final_video}")


if __name__ == "__main__":
    main()
