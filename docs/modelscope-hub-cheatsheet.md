# 发布和固定 StreamVox 模型

[返回 README](../README.md) · [SDK 构建与发布](development.md) · [模型许可](model-licenses.md) · [下载与固定版本](usage.md#模型下载与固定版本)

本页供模型维护者使用。安装 SDK 或选择 Breeze 实时版时，直接使用 `TTSEngine` 就能下载已有模型。SDK 版本由 GitHub 标签标识，模型版本由 ModelScope 仓库的完整提交和清单摘要标识。只改文档或推理代码时无需重复上传权重。

## 发布前检查

1. 在 ModelScope 确认目标仓库、已有分支、可见性和对应的模型许可。模型、派生权重和 SDK 可能使用不同条款。
2. 单独准备发布目录。核对 `manifest.json`、清单内的全部运行文件、模型卡、`configuration.json` 和随附的许可与署名文件。不要把整个工作区、个人录音、音色目录、下载缓存或令牌放入发布目录。
3. 记录上游来源、转换脚本、量化方式、验证结果和兼容的最低 SDK 版本。不同设备需要独立权重时，先看[模型版本选择](model-adapter-guide.md#同一模型何时需要独立版本)。

## 上传到已有模型仓库

下面的示例对应项目锁定的 [ModelScope 1.30.0](https://github.com/modelscope/modelscope/tree/v1.30.0)。使用具备目标仓库写权限的[访问令牌](https://modelscope.cn/my/myaccesstoken)，通过环境变量 `MODELSCOPE_API_TOKEN` 提供。将 `MODEL_REPO_ID` 设为实际的 `namespace/model-name`。调用 `upload_folder` 会向指定分支提交文件。

```python
import os
from pathlib import Path

from modelscope.hub.api import HubApi

repo = os.environ["MODEL_REPO_ID"]
bundle = Path("./model-bundle").resolve(strict=True)
api = HubApi()
api.login(access_token=os.environ["MODELSCOPE_API_TOKEN"])
api.upload_folder(
    repo_id=repo,
    folder_path=bundle,
    path_in_repo="",
    revision="master",
    commit_message="更新模型权重、清单和使用说明",
)
```

若只更新模型卡，在已登录的同一环境里单独执行下段即可。

```python
api.upload_file(
    repo_id=repo,
    path_or_fileobj=bundle / "README.md",
    path_in_repo="README.md",
    revision="master",
    commit_message="更新模型说明",
)
```

## 固定提交与验收

目录上传可能产生多次提交。等所有批次完成，再读取目标分支的最终提交。以下命令在已配置 Git 访问权限的终端运行。

```sh
git ls-remote "https://www.modelscope.cn/$MODEL_REPO_ID.git" refs/heads/master
shasum -a 256 ./model-bundle/manifest.json
```

- 按完整提交下载远端清单，与本地原始字节的 SHA-256 对比。检查文件树、大小和摘要。公开模型还要验证未登录时可从空目录下载，并能离线加载、创建音色和生成完整音频。
- **通用权重**使用 `from streamvox.assets import download_model`，同时提供 `variant="universal"`、40 位 `revision` 和 64 位 `expected_manifest_sha256`。[固定下载示例](usage.md#手动下载选择分支或锁定版本)
- **Apple 原生权重**记录到 [apple-models.json](../streamvox/assets/apple-models.json)。核对安装 ID、最低 SDK、统一内存和 Metal 条件、清单以及每个运行文件的大小与摘要。[离线安装检查](macos.md#从离线目录安装)
- **回退**时，在另一目录安装验证过的旧提交，关闭现有引擎后再切换路径。保存原用户音色和当前清单，以便对照。
