# 从一元回归到标准化泄露：完整推导

本文的公式使用普通字符，直接阅读即可。`*` 表示乘法，`^2` 表示平方，`sum(...)` 表示对全部训练样本求和；下标用 `_` 表示。

## 1. 模型、参数与估计量

训练样本的生成模型为：

```text
y_i = alpha + beta*x_i + e_i，i = 1, ..., n
```

alpha 是真实截距，beta 是真实斜率，e_i 是误差。真实参数与根据样本计算的估计值需要区分：下文用 beta_OLS 和 beta_R 表示估计出来的斜率。模拟中可以指定真实参数；真实市场数据通常不能直接观察它们。

求期望时，我们给定整组特征 X，假设 `E(e_i | X) = 0`。求简单方差公式时，再要求误差的条件方差都是 sigma^2，不同样本误差的条件协方差为零。这里不要求正态性；本项目模拟使用独立正态误差。

定义以下训练样本统计量：

```text
x_bar = sum(x_i) / n                     特征的样本均值
y_bar = sum(y_i) / n                     目标的样本均值
lxx = sum((x_i-x_bar)^2)                 特征离均差的平方和，要求大于 0
lxy = sum((x_i-x_bar)*(y_i-y_bar))        特征与目标离均差的乘积和
lyy = sum((y_i-y_bar)^2)                 目标离均差的平方和
```

注意：lxx 是平方和，不是方差。本项目标准化使用的方差为 lxx/n。

## 2. 岭回归究竟改变了哪一步？

拟合直线 a+b*x。采用平方误差**求和**（SSE）的约定，截距不受惩罚：

```text
Q(a,b) = sum((y_i-a-b*x_i)^2) + lambda*b^2
lambda >= 0
```

lambda 是惩罚强度，lambda*b^2 是惩罚项。先对 a 求偏导并令其为零：

```text
dQ/da = -2*sum(y_i-a-b*x_i) = 0
sum(y_i) - n*a - b*sum(x_i) = 0
a = y_bar - b*x_bar
```

代回目标函数，展开平方：

```text
Q(b) = sum(((y_i-y_bar) - b*(x_i-x_bar))^2) + lambda*b^2
     = lyy - 2*b*lxy + b^2*lxx + lambda*b^2
     = lyy - 2*b*lxy + (lxx+lambda)*b^2
```

再对 b 求导并令其为零：

```text
dQ/db = -2*lxy + 2*(lxx+lambda)*b = 0

beta_R = lxy / (lxx+lambda)
alpha_R = y_bar - beta_R*x_bar
```

二阶导数为 `2*(lxx+lambda) > 0`，所以得到唯一最小值。预测函数就是把估计值放进直线：

```text
预测值 = alpha_R + beta_R*x
```

lambda=0 时得到普通最小二乘回归（OLS）：

```text
beta_OLS = lxy/lxx
c = lxx/(lxx+lambda)
beta_R = c*beta_OLS
```

c 大于零且不超过 1，说明岭回归把斜率向零收缩。所有拟合直线都经过样本中心 (x_bar,y_bar)，但收缩不保证预测误差下降。

如果目标采用平方误差**平均值**（MSE），惩罚参数需要换算：

```text
MSE = SSE/n
lambda_SSE = n*lambda_MSE
```

本项目采用 SSE 约定。在扩展窗口中固定 SSE 惩罚 50，相当于 MSE 惩罚 50/n，随训练样本数增加而减小。

## 3. 无偏性、偏差与方差

由模型和离均差的性质，可以展开得到：

```text
sum(x_i-x_bar) = 0
sum((x_i-x_bar)*x_i) = lxx

lxy = beta*lxx + sum((x_i-x_bar)*e_i)
beta_OLS = beta + sum((x_i-x_bar)*e_i)/lxx
```

给定 X 后，误差的条件期望为零，因此：

```text
E(beta_OLS | X) = beta

Var(beta_OLS | X)
  = sigma^2 * sum((x_i-x_bar)^2)/lxx^2
  = sigma^2/lxx
```

对于预先固定的 lambda，c 也是给定 X 后的常数：

```text
E(beta_R | X) = c*beta
偏差 = E(beta_R | X)-beta = (c-1)*beta

Var(beta_R | X)
  = c^2 * sigma^2/lxx
  = sigma^2*lxx/(lxx+lambda)^2
```

将估计误差拆开，平方后取条件期望，交叉项为零：

```text
beta_R-beta
  = (beta_R-E(beta_R | X)) + (E(beta_R | X)-beta)

斜率估计的 MSE = 偏差平方 + 方差

E((beta_R-beta)^2 | X)
  = (c-1)^2*beta^2 + sigma^2*lxx/(lxx+lambda)^2
```

这是斜率估计的 MSE。预测未来 y 的 MSE 还涉及截距、未来 x 的分布和未来噪声。如果 lambda 是用同一批标签调出来的随机量，不能直接套用上述固定 lambda 的期望公式。

## 4. 标准化到底改了什么？

先分清原始特征和标准化后的特征：

```text
x       原始特征
mu      用于标准化的均值
s       用于标准化的标准差，必须大于 0
z       标准化后的特征

z = (x-mu)/s
```

例如 mu=100、s=2 时，原始值 x=102 会变成 z=1。

现在使用 z 拟合直线。标准化坐标中的系数用 a、b，换回原始坐标后用 A、B：

```text
预测值 = a + b*z
       = a + b*(x-mu)/s
       = a + (b/s)*x - b*mu/s
       = (a-b*mu/s) + (b/s)*x

A = a-b*mu/s      原始坐标中的截距
B = b/s           原始坐标中的斜率

所以 b = s*B
```

最后这一步是关键：标准化坐标中的斜率 b，是原始斜率 B 的 s 倍。惩罚项也要换算：

```text
原来的惩罚项 = lambda*b^2
             = lambda*(s*B)^2
             = lambda*s^2*B^2
```

用原始 x 表示，同一个优化问题成为：

```text
Q(A,B) = sum((y_i-A-B*x_i)^2) + (lambda*s^2)*B^2
```

它与第 2 节形式相同，只是原始斜率的惩罚强度从 lambda 变成 lambda*s^2。于是：

```text
B = lxy/(lxx+lambda*s^2)
A = y_bar-B*x_bar
```

**只改变 mu，保持 s 和 lambda 不变**：自由且不受惩罚的截距可以吸收坐标平移，原始坐标中的预测不变。

**改变 s，保持 lambda 不变**：原始斜率受到的惩罚改变，预测通常也会改变。lambda=0 时就是 OLS，非零尺度变换也不改变原始坐标中的预测。若截距固定或受惩罚，需要重新检查这些结论。

单变量中可以通过同步换算 lambda 补偿尺度变化：

```text
lambda_2 = lambda_1*(s_1/s_2)^2
lambda_2*s_2^2 = lambda_1*s_1^2
```

有效惩罚相同，预测就相同。本项目固定 lambda，是为了隔离尺度作用，并非声称所有调参流程都会出现相同差异。多变量相对尺度发生不同变化时，一般无法用单个 lambda 同时补偿。

## 5. 泄露发生在哪里？用数字算一遍

假设此刻只能看到两个训练样本：

```text
x = [-1,1]
y = [-2,2]
x_bar = 0，y_bar = 0

lxx = (-1)^2+1^2 = 2
lxy = (-1)*(-2)+1*2 = 4
```

标准化采用总体标准差（ddof=0），因此：

```text
训练期标准差 s = sqrt(lxx/n) = sqrt(2/2) = 1
```

sqrt 表示平方根。固定 lambda=1，使用此刻可见的训练数据标准化：

```text
B = 4/(2+1*1^2) = 4/3，约为 1.3333
A = 0

对同一个原始输入 x=1：预测值约为 1.3333
```

假设后来出现两个更大的特征值 [-sqrt(7),sqrt(7)]。与训练特征合并后，四个数的均值仍为零，标准差变为：

```text
全历史标准差 s = sqrt((1+1+7+7)/4) = 2
```

如果在当时拟合时，就提前使用这个未来才能知道的 s=2，但回归训练样本和 lambda 完全不变：

```text
B = 4/(2+1*2^2) = 4/6，约为 0.6667
A = 0

对同一个原始输入 x=1：预测值约为 0.6667
```

**未来标签没有进入回归，但未来特征通过标准差改变了当前模型。** 这就是此处的预处理信息泄露。例子特意保持均值不变，让尺度的作用单独显现。

这是教学小例子；完整实验采用第 6 节的时间序列设计。是否泄露要按当时的信息边界判断。预测误差既可能变小，也可能变大；某次预测恰好没变，也不能证明流程没有使用未来信息。

## 6. 项目的时间边界

数据第 t 行包含特征 x_t 和要预测的下一期目标 y_(t+1)。假设在时刻 t 决策之前，x_t 和 y_t 已公布，因此最多训练到第 t-1 行，其标签为 y_t。

首次拟合时刻为 160：

| 用途 | 行索引 | 最晚标签时刻 |
|---|---|---|
| 训练 | 0—159 | 160 |
| 冻结模型预测的第一块 | 160—239 | 240，仅事后评分 |

安全版本只使用训练特征计算标准化参数。故意泄露版本用全部 x_0 至 x_479 计算标准化参数，回归拟合仍然只使用训练行和标签。

完整模拟中，后半段的特征创新标准差从 1 增加到 4。提前使用未来尺度，往往使早期拟合的有效惩罚变强：没有真实信号时可能减少噪声拟合，有信号时也可能压掉有用信号。实际误差对照见研究报告。

模型的公布时点、独立目标噪声、线性结构与单步预测都是简化。真实金融研究还需要核实数据公布滞后、修订版本和重叠标签。

## 7. 参考资料

- [scikit-learn Ridge：目标函数及惩罚参数](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)。本项目用 NumPy 显式实现一元公式，未调用 sklearn 拟合器。
- [scikit-learn：预处理与数据泄露](https://scikit-learn.org/stable/common_pitfalls.html)。先划分样本，再仅在训练数据上学习预处理参数。

推导与数值实验为本项目的教学研究内容，未使用上述文档的示例数据。
