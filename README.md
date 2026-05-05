# AI 视频自动化流水线

这是一个基于 Python 的 AI 视频生成项目，可以将用户输入的标题、内容和旁白转换为带动画、语音、字幕和可选背景音乐的视频。

## 功能特点

- 使用 Dify 工作流生成结构化动画脚本
- 使用 Manim 渲染数学动画和文本动画
- 使用 TTS 生成中文旁白音频
- 使用 faster-whisper 生成字幕文件
- 使用 FFmpeg 合成最终视频
- 提供 Tkinter 图形界面
- 支持线性回归估算渲染耗时并自动调整 Manim 画质

## 项目结构

```text
.
├── src/
│   ├── pipeline.py                 # 主流水线：数据读取、AI 编排、渲染、语音、字幕、合成
│   ├── gui_app.py                  # Tkinter 图形界面
│   ├── ai_direct_pipeline.py       # 实验性：AI 直接生成 Manim 指令的流水线
│   ├── regression_utils.py         # 线性回归特征提取和耗时预测
│   ├── generate_narration.py       # 单独生成旁白音频的工具
│   ├── generate_project_ppt.py     # 生成项目展示 PPT 的工具
│   └── scene.py                    # Manim 基础场景模板
├── scripts/
│   └── run_pipeline.ps1            # Windows PowerShell 启动脚本
├── tests/
│   ├── test_regression_utils.py    # 回归模块单元测试
│   └── test_pipeline_units.py      # 管道纯逻辑单元测试
├── docs/
│   ├── GUI_guide.md                # GUI 使用说明
│   └── paper.txt                   # 大作业论文
├── data/                           # 示例数据和回归样本数据
├── artifacts/                      # 运行时生成文件（gitignored）
├── media/                          # Manim 渲染缓存（gitignored）
├── requirements.txt                # Python 依赖
├── .env.example                    # 环境变量示例
└── README.md
```

## 环境要求

- Python 3.11
- FFmpeg
- LaTeX 环境，供 Manim 渲染公式使用
- 可访问 Dify API 的网络环境

## 安装依赖

```bash
python -m venv venv311
source venv311/Scripts/activate
pip install -r requirements.txt
```

Windows PowerShell 可以使用：

```powershell
.\venv311\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 配置环境变量

复制环境变量模板：

```bash
cp .env.example .env
```

然后在本机填写真实配置：

```env
DIFY_API_KEY=your_dify_api_key_here
DIFY_API_URL=https://api.dify.ai/v1
DIFY_WORKFLOW_ID=your_workflow_id_here
DIFY_INPUT_FIELD=prompt
DIFY_USER_ID=pipeline-runner
```

注意：`.env` 中包含密钥，不要提交到 Git。

## 启动 GUI

```bash
python src/gui_app.py
```

在界面中填写标题、内容提示词、旁白和 Dify 配置后，点击“运行流水线”。最终视频会生成到：

```text
artifacts/final_video.mp4
```

## 命令行运行

使用默认输入：

```bash
python src/pipeline.py
```

使用 JSON 数据文件：

```bash
python src/pipeline.py --data data/matrix_mul.json
```

启用线性回归优化：

```bash
python src/pipeline.py --data data/matrix_mul.json --use-regression
```

添加背景音乐：

```bash
python src/pipeline.py --data data/matrix_mul.json --music path/to/music.mp3
```

Windows PowerShell：

```powershell
.\scripts\run_pipeline.ps1 --data data/matrix_mul.json --use-regression
```

## 输出文件说明

运行后会在 `artifacts/` 下生成：

- `generated_scene.py`：自动生成的 Manim 场景代码
- `manim_raw.mp4`：Manim 原始动画视频
- `narration.wav`：TTS 旁白音频
- `subtitles.srt`：字幕文件
- `final_video.mp4`：最终合成视频

## 常见问题

### Dify API 调用失败

请检查：

- `DIFY_API_KEY` 是否正确
- `DIFY_WORKFLOW_ID` 是否正确
- `DIFY_INPUT_FIELD` 是否和工作流输入字段一致
- 网络是否可以访问 Dify API

### Manim 渲染失败

请检查：

- Python 版本是否为 3.11
- Manim 是否安装成功
- FFmpeg 是否在系统 PATH 中
- 如果使用公式，LaTeX 环境是否可用

### 语音或字幕生成很慢

TTS 和 Whisper 模型首次运行需要加载模型，耗时较长是正常现象。

## 安全说明

真实 API Key 只应通过环境变量或本地 `.env` 文件配置，不应写入源码、脚本或 README。
