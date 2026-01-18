$env:DIFY_API_KEY = "app-rZfkSyMKG5RElOFXu2HO4YtB"
$env:DIFY_API_URL = "https://api.dify.ai/v1"
$env:DIFY_WORKFLOW_ID = "2b6657df-5795-48d8-bb7a-1eb8d49c80a3"
$env:DIFY_INPUT_FIELD = "ceshi"
$env:DIFY_USER_ID = "pipeline-runner"

& "${PSScriptRoot}\venv311\Scripts\python.exe" "${PSScriptRoot}\pipeline.py"
