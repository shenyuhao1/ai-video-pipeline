# 请在运行前设置以下环境变量，或在本机创建 .env 文件并手动 source
# 不要把真实 Key 写在此文件中
if (-not $env:DIFY_API_KEY) {
    Write-Error "请先设置环境变量 DIFY_API_KEY"
    exit 1
}

& "${PSScriptRoot}\..\venv311\Scripts\python.exe" "${PSScriptRoot}\..\src\pipeline.py" $args
