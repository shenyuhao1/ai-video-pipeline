from pathlib import Path

from pptx import Presentation
from pptx.util import Pt
from pptx.enum.text import PP_ALIGN


def add_slide(prs, title, bullet_points):
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    title_shape = slide.shapes.title
    body_shape = slide.shapes.placeholders[1]
    title_shape.text = title
    tf = body_shape.text_frame
    tf.clear()
    for point in bullet_points:
        p = tf.add_paragraph()
        p.text = point
        p.font.size = Pt(20)
        p.alignment = PP_ALIGN.LEFT
    tf.paragraphs[0].level = 0


SLIDES = [
    ("项目简介", [
        "AI驱动的自动视频生成工作流",
        "一键输入，自动生成动画视频",
        "支持文本、函数绘图、字幕、音频等多媒体集成"
    ]),
    ("系统整体架构", [
        "用户通过GUI输入需求",
        "Dify AI生成脚本",
        "Manim渲染动画",
        "FFmpeg合成视频",
        "支持多种场景类型"
    ]),
    ("技术栈与依赖", [
        "Python 3.11",
        "Manim Community 0.19.2",
        "Tkinter（GUI）",
        "Dify API",
        "FFmpeg",
        "Numpy/Scipy",
        "Shutil/OS"
    ]),
    ("主要功能模块", [
        "图形界面（GUI）：参数输入、缓存清理、特征日志查看",
        "AI脚本生成：多场景支持，自动JSON脚本",
        "动画渲染与合成：文本、公式、函数绘图",
        "健壮性与容错：自动降级、异常处理"
    ]),
    ("优化与智能参数调整", [
        "线性回归优化分支",
        "自动提取特征：场景数、文本长度、函数比例、旁白字数",
        "预测渲染时长，智能调整manim_quality",
        "用户可控，支持对比实验"
    ]),
    ("特征日志系统", [
        "自动记录每次运行特征与耗时",
        "日志文件自动积累，最多200条",
        "回归模型自更新，持续提升优化效果",
        "独立GUI按钮查看特征数据"
    ]),
    ("实验与对比", [
        "优化前后渲染时长、画质、资源消耗对比",
        "日志数据可视化",
        "用户体验反馈"
    ]),
    ("关键代码结构", [
        "pipeline.py：主流程与优化逻辑",
        "gui_app.py：界面与交互",
        "regression_utils.py：回归与日志",
        "代码注释清晰，易于扩展"
    ]),
    ("创新点与总结", [
        "全流程自动化与智能优化",
        "数据驱动自适应参数调整",
        "日志系统闭环，支持长期演进",
        "适合论文、竞赛、实际部署"
    ]),
]


def main() -> None:
    prs = Presentation()
    for title, points in SLIDES:
        add_slide(prs, title, points)
    output = Path(__file__).resolve().parents[1] / "project_presentation.pptx"
    prs.save(str(output))
    print(f"PPT已生成：{output}")


if __name__ == "__main__":
    main()
