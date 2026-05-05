# Contributing

感谢你有兴趣为本项目做贡献！以下是参与方式。

## 提交 Issue

- 使用 Issue 模板描述 Bug 或新功能需求
- Bug 报告请附上：操作系统、Python 版本、复现步骤、完整错误日志

## 提交 Pull Request

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feat/your-feature`
3. 保证测试通过：`pytest tests/`
4. 提交时写清楚改了什么、为什么改
5. 发起 Pull Request，描述变更内容

## 开发环境

```bash
python -m venv venv
source venv/Scripts/activate   # Windows: venv\Scripts\activate.bat
pip install -r requirements.txt
pytest tests/
```

## 代码规范

- 使用 Python 3.11+
- 新功能请附带对应的单元测试（放在 `tests/`）
- 不要在源码中硬编码 API Key，一律通过环境变量传入

## 许可

提交代码即表示你同意将贡献内容以 GPL v3 协议授权。
