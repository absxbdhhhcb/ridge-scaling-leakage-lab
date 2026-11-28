# Ridge, Scaling & Leakage Lab

**从一元线性回归出发，检验特征缩放、正则化与时间序列预测中的信息边界。**

这是一个可复现的模拟研究作品：显式推导、NumPy 实现、独立求解对照、已执行 Notebook 与研究记录。全部数据由已公开的参数与种子生成，不包含真实市场回测。

## 一个值得检验的问题

训练行没有混入未来标签，是否就没有信息泄露？如果提前使用未来特征做标准化，误差一定会变小吗？

本项目隔离并检验预处理影响正则化的机制。模拟实际运行结果如下，数值为目标预测 MSE：

| 真实斜率 | 训练均值 | OLS | 训练期标准化 Ridge | 故意泄露 Ridge |
|---|---|---|---|---|
| 0 | 1.004983 | 1.026827 | 1.020196 | 1.009882 |
| 0.7 | 12.878599 | 1.026827 | 1.270892 | 3.018750 |

![时间序列对照](figures/03_time_series.png)

两种 Ridge 使用相同训练样本、相同标签和相同固定惩罚。区别仅在标准化参数的拟合范围。每个场景使用 300 条路径与 4 个扩展训练窗口。

真实斜率为 0 时，故意泄露版本的平均 MSE 更低；四个对照中平均 MSE 最低的是 Training_mean。

真实斜率为 0.7 时，故意泄露版本的平均 MSE 更高；四个对照中平均 MSE 最低的是 OLS。

## 从哪里开始

| 你想做什么 | 打开什么 |
|---|---|
| 先读懂 15 行核心计算 | [ridge_lab.py](ridge_lab.py) 与 [学习路线](LEARNING_GUIDE.md) |
| 补齐一元回归到岭回归的推导 | [MATH.md](MATH.md) |
| 分段运行并观察实际输出 | [已执行 Notebook](notebooks/01_ridge_leakage.ipynb) |
| 查看研究设计、实际结果和局限 | [RESEARCH_REPORT.md](RESEARCH_REPORT.md) |
| 记录自己的预测和扩展 | [MY_RESEARCH_NOTES.md](MY_RESEARCH_NOTES.md) |
| 首次发布到 GitHub | [PUBLISH.md](PUBLISH.md) |
| 学会浏览、编辑、提交与查看历史 | [GitHub 入门指南](GITHUB_GUIDE.md) |

## 在本地复现

建议 Python 3.11 或 3.12。以下命令在项目目录运行；Windows PowerShell 可以直接执行。

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python run_experiments.py
```

macOS/Linux 将 `.venv\Scripts\python` 换成 `.venv/bin/python`。实验无需下载数据，正常运行数秒至数十秒，视电脑性能而定。

若要从空内核重新生成 Notebook 和报告：

```text
.venv\Scripts\python -m pip install -r requirements-notebook.txt
.venv\Scripts\python build_deliverables.py
```

已提交的 Notebook 可以直接查看，无需先安装环境。`build_deliverables.py` 会执行实验并重建 README 与报告；修改配置后应重新检查文字解释是否仍成立。

## 实验结构

1. 收缩路径：改变 lambda，观察拟合直线和样本中心。
2. 偏差—方差：固定设计重复 10,000 次，比较理论与模拟斜率均值、方差、MSE。
3. 坐标不变性：中心化、OLS 缩放、有效惩罚及 lambda 补偿。
4. 时间序列实验：训练期标准化与故意泄露标准化，在相同扩展窗口上配对比较。
5. 未来扰动：固定训练行与待预测输入，检查修改未来数据能否改变当前预测。

![收缩路径](figures/01_shrinkage.png)

![偏差与方差](figures/02_bias_variance.png)

测试将解析公式与增广最小二乘解独立对照，并检查预测不变性、时间边界及输入约束。本次本地 9 项测试通过，Notebook 共 9 个代码单元实际执行。GitHub Actions 配置已提供，云端运行状态在发布后确认。

## 研究边界与作者说明

固定 lambda 的单变量实验用于隔离机制。自由截距可以吸收中心化变化；尺度通过有效惩罚 lambda×s² 改变 Ridge。单变量中补偿 lambda 可以抵消尺度变化，因此不能把此结果无条件推广到所有调参流程。

这是 AI 辅助的学习研究仓库，作者正在逐段复现与扩展。个人研究笔记尚待填写。它展示的是可核查的数学与实验设计；真实金融预测能力需要之后的数据研究验证。

本项目 Ridge 使用 SSE+lambda×斜率² 约定，参考 [scikit-learn Ridge 目标函数](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)；训练期拟合预处理遵循 [官方数据泄露指南](https://scikit-learn.org/stable/common_pitfalls.html)。本项目全部模拟参数、数据生成方式和解释见报告。

代码与文档采用 [MIT License](LICENSE)。
