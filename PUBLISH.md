# 发布到 GitHub

建议创建独立仓库 `ridge-scaling-leakage-lab`，个人主页仓库继续用于个人介绍。

## 首次发布

1. 登录 GitHub，打开 [创建仓库页面](https://github.com/new)。仓库名填 `ridge-scaling-leakage-lab`，选 Public。项目已经有 README、.gitignore 和 MIT LICENSE，创建时无需再次生成这些文件。
2. 解压本项目 ZIP，进入其中的 `ridge-scaling-leakage-lab` 文件夹。
3. 在空仓库页面选择 **uploading an existing file**，或从 **Add file → Upload files** 进入。拖入文件夹内部的文件和子文件夹。最外层应该直接看到 README.md、ridge_lab.py、results 等。
4. 输入提交说明，例如 `Add reproducible ridge and leakage experiments`，点击 **Commit changes**。检查 README 中三张图片和表格是否显示。
5. Notebook 打开时应能看到已执行的输出；如果 GitHub 的 Notebook 预览暂时失败，报告及图片仍可独立阅读。
6. 仓库右侧 About 可写：`从一元回归推导到可复现模拟：岭回归偏差—方差、特征缩放与时间序列信息泄露。`
7. 在个人主页 README 添加指向这个仓库的链接。用户名为 absxbdhhhcb 时，链接为 `https://github.com/absxbdhhhcb/ridge-scaling-leakage-lab`；此地址只有在你实际创建仓库后才存在。

文件上传界面可能忽略隐藏文件或隐藏目录，发布后检查 `.gitignore` 与 `.github/workflows/checks.yml`。缺少它们不影响本地研究运行；需要启用 CI 时，可在 GitHub 中新建准确路径的文件并粘贴内容。CI 配置随项目提供，云端运行状态要在实际推送后才能确认。

## 后续修改

先在本地运行测试及实验，再提交代码和对应结果。每次提交写清楚改动原因，例如 `Compare constant and changing feature variance`。不要上传虚拟环境、账户密钥或其他个人文件。本项目 ZIP 已排除缓存和本地运行环境。

## 发布前的自我说明

代码与文稿由 AI 辅助搭建，作者当前正在逐段学习与复现。`MY_RESEARCH_NOTES.md` 记录作者自己的扩展与理解。可先作为学习作品发布，待能独立解释核心实现后，再作为面试项目详细介绍。
