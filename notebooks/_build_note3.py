"""Builds notebooks/note3_method.ipynb (unexecuted). Executed afterwards by nbconvert in a Slurm job."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================================
md(r"""
# 笔记 3：Model and Estimation（Section 4）的写作底稿

这份笔记把 **Section 4（Model and Estimation）** 用到的模型、推导、估计和检验集中在一处，供你梳理思路、自己写作。

- **每一节的结构：** 先给出完整推导（比论文详细得多，便于你自己把握），再用真实数据或模拟给出对应的数字，最后用"**写作要点**"说明哪些式子应进正文、哪些进附录、哪些可以不写。
- **口径：** v2 主规格，即 (d+1) PPS 候选集、方案 A（首次采纳）、24 小时会话。v2.1 把惯性组拆成**自供给**和**习惯**两组（§9），结果在 `results/tables/v2/v2s_*`。
- **代码：** 单元格已经运行过，输出就是结果。要重跑，在计算节点上执行 `jupyter nbconvert --execute`，大约需要 32 GB 内存。第 9 节的部分结果来自仍在运行的作业，重跑会自动读入新完成的部分。
- **符号：** 与草稿 `ec_adoption/sections/4_method.tex` 一致：$k$ 是一次选择（首次采纳），$\mathcal M_k$ 是市场，$\mathcal D_k$ 是抽样的候选集，$\pi_{kl}$ 是候选 $l$ 的入选概率，$x_{kl}$ 是特征，$\theta$ 是系数。

**目录**
0. 写作思路：这一节要讲清什么、按什么顺序讲、哪些式子进正文
1. 选择模型：从随机效用到条件 logit
2. 候选集抽样与修正（含三种抽样设计的对比）
3. 估计：似然、梯度、Hessian 与计算
4. 推断：按作者聚类的标准误与乘数 bootstrap
5. 样本外评价：留出集指标
6. 分解：Shapley 值
7. 通用质量的上界：枢纽固定效应
8. 方法能否区分机制：恢复检验
9. v2.1：样本、分组与加权的扩展
10. 重复选择与留存的模型（Section 5/6 和附录 E 用）
11. 式子清单：正文 / 附录 / 不写
12. 数字核对与草稿需要修改的地方
13. EC 审稿人可能的追问与回答

**第二部分（2026-11-30，新叙事）：** 14. 连接核与函数族；15. 有界吸引力与稀释；16. 回放、闭环与一步拟合的局限；17. 漂移恒等式、流量函数与方向命题；18. 合格解释、机制审计与集中度量；19. 相图；20. 网络层面 Shapley；21. 平台干预、构成回归与赢家；22. 式子清单与追问。第一部分的第 6–8 节现在只服务附录 F。
""")

md(r"""
## 0. 写作思路

### 0.1 这一节的任务
Section 4 要让 EC 读者接受四件事：
1. **模型是标准的、可解释的。** 每次首次采纳是从市场中选一个父模型的离散选择，用条件 logit 描述；流行（优先连接）和"均匀连接"是它的特例。读者应该能一眼看出 $\theta$ 的含义。
2. **几十万个备选的计算问题被正确地解决了。** 对备选抽样，并用 $-\log\pi$ 修正，在 logit 下是精确的（Proposition）。按 degree 抽样不只是效率问题：均匀抽样会改变估计的权重。
3. **"流行 vs 适合"的结论来自一个不依赖顺序的分解。** 各组特征相关，所以用 Shapley 值分配似然增益；推断按作者聚类。
4. **结论不是测量缺失造成的，方法本身能区分机制。** 用枢纽固定效应给"通用质量"一个上界；在已知机制生成的选择上重跑分解，能把机制分开。

### 0.2 建议的段落顺序（与草稿一致，增加一处）

| # | 小节 | 一句话主张 | 核心式子 | 关键数字 | 本笔记 |
|---|---|---|---|---|---|
| 4.1 | 选择模型 | 首次采纳 = 条件 logit；均匀连接与优先连接是特例；$\theta$ 是描述性的权重 | (1) logit | — | §1 |
| 4.2 | 抽样 | 泊松 PPS 抽样，$\pi\propto d+1$；修正后的 logit 是精确的条件似然 | (2) $\pi$；Prop. 1 (3) | $S=300$；每个候选集约 8.5 个 $\pi=1$；27% 的被选父模型 $\pi=1$ | §2 |
| 4.3 | 估计与推断 | 全量数据，GPU 分桶；按作者聚类；乘数 bootstrap | （可选）加权似然 | 3,520 万行；6.2 万位训练作者；50 次 bootstrap | §3、§4 |
| 4.4 | 分解 | 似然增益的 Shapley 分解，样本内和留出集都报告 | (4) $G(\mathcal S)$、Shapley | $2^5=32$ 次拟合 | §5、§6 |
| 4.5 | 质量上界 | 500 个枢纽固定效应吸收全部不变属性；外部质量解释其中多少 | FE 模型、份额拆分 | FE 份额 42%；外部质量解释 7% | §7 |
| 4.6 | 恢复检验 | 已知机制生成的选择上重跑分解，能分开机制 | （文字） | SF 96.9% 流行；QF 94.0% 适合 | §8 |
| *新* | 样本与权重 | 主结果按选择加权、只用首次采纳；其他口径放 Section 5 的稳健性 | （文字或一行权重式） | 见 §9 | §9 |

### 0.3 主文放什么、附录放什么
- **正文的式子控制在 5–6 个：** logit、$\pi$ 的定义、修正后的 logit（Proposition）、$G(\mathcal S)$ 与 Shapley 值、FE 模型。§11 有完整的清单和理由。
- **附录 B：** Proposition 的证明、$c_k$ 的求解、分层与均匀设计的 $\log q$、作者历史的处理。
- **附录 C：** 梯度与 Hessian（凹性）、聚类标准误、设计效应、合成 PA 恢复、机制恢复、全量与 10% 样本对照。
- **附录 D/E：** 质量上界的噪声校正、留存模型、嵌套 logit 不可识别的证据。

### 0.4 EC 读者在这一节最可能追问的问题
（§13 有更完整的清单和建议的回答。）
- **IIA 的问题：** 抽样修正依赖 logit；如果偏好有异质性（混合 logit），修正还精确吗？
- **流行度是内生的：** degree 和不可观测的质量相关，$\theta_{\log d}$ 能解释为"跟风"吗？
- **选择集：** 开发者真的会考虑几十万个模型吗？考虑集（consideration set）的问题怎么处理？
- **Shapley 分解的单位：** "似然增益的份额"是什么意思？为什么不用"多少选择是流行驱动的"？
""")

# =====================================================================================================================
code(r"""
import os, sys, re, json, glob, pickle, warnings
os.environ.setdefault("ACMEC_DATA_ROOT", "/net/spaces/jevans/klab/caroyf/data/ACMEC")
sys.path.insert(0, "/home/caroyf/myproject/ACMEC/src")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")

DATA = "/net/spaces/jevans/klab/caroyf/data/ACMEC"
TAB = f"{DATA}/results/tables/v2"
CH = f"{DATA}/processed/choices/v2_pps"
REPO = "/home/caroyf/myproject/ACMEC"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; GRAY = "#8a8984"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

def show(df, n=None):
    display(df if n is None else df.head(n))
def tab(name):
    return pd.read_csv(f"{TAB}/{name}.csv")
def pct(x, d=1):
    return f"{100 * x:.{d}f}%"
P5 = pickle.load(open(f"{CH}/v2_samples/P5/fit.pkl", "rb"))
print("main config:", P5["cfg"]); print("info:", P5["info"])
""")

# =====================================================================================================================
md(r"""
## 1. 选择模型：从随机效用到条件 logit

### 1.1 设定
首次采纳 $k$ 由作者 $a(k)$ 在时刻 $t_k$ 做出，从市场 $\mathcal M_k$ 中选一个父模型 $j_k$。市场 = 与子模型同模态、在 $t_k$ 之前创建、作者此前没用过的全部模型（Section 3）。作者对候选 $l$ 的效用为
$$U_{kl} = \theta^\top x_{kl} + \varepsilon_{kl}, \qquad \varepsilon_{kl} \overset{iid}{\sim} \text{Gumbel}(0,1).$$
$x_{kl}$ 随候选和时间变化；需求匹配和自供给 / 习惯特征还随作者变化。

### 1.2 推导：Gumbel 误差 ⇒ logit
令 $V_{kl} = \theta^\top x_{kl}$。Gumbel 分布的 CDF 是 $F(\varepsilon) = \exp(-e^{-\varepsilon})$，密度是 $f(\varepsilon) = e^{-\varepsilon}\exp(-e^{-\varepsilon})$。选 $j$ 的概率是 $j$ 的效用最大的概率：
$$
P(j) = \int f(\varepsilon_j) \prod_{l \ne j} F(\varepsilon_j + V_j - V_l)\, d\varepsilon_j
= \int e^{-\varepsilon} \exp\!\Big(-e^{-\varepsilon} \sum_{l} e^{-(V_j - V_l)}\Big) d\varepsilon .
$$
（$l=j$ 这一项正好是 $f$ 里的 $\exp(-e^{-\varepsilon})$。）令 $u = e^{-\varepsilon}$，$A = \sum_l e^{V_l - V_j}$，积分变为 $\int_0^\infty e^{-uA} du = 1/A$，所以
$$
P(j \mid \mathcal M_k) = \frac{\exp(\theta^\top x_{kj})}{\sum_{l\in\mathcal M_k}\exp(\theta^\top x_{kl})}. \tag{1}
$$

### 1.3 这个模型说了什么、没说什么
- **特例：**
  - $\theta = 0$：**均匀连接**，每个已存在的模型被选的概率相同，为 $1/|\mathcal M_k|$。
  - 只有 $\log d$ 和 $\mathbb 1[d>0]$：**优先连接**。$P \propto d^{\alpha}$（$d>0$），$\alpha = \theta_{\log d}$。$\alpha=1$ 是线性的 Barabási–Albert 模型。
  - 这正是 Overgoor, Benson & Ugander (2019) 的观点：物理学里的增长机制都是条件 logit 的特例，可以在一个似然下比较。
- **识别：** 只有**同一选择内跨候选**的差异能识别 $\theta$。只随作者变化、不随候选变化的变量（作者经验、是否机构）会在分子分母中相消，不能直接进入，只能通过与候选特征的交互进入。所以作者异质性在本文中通过两条路径处理：一是需求匹配特征本身（作者历史 × 候选），二是 v2.1 的按作者类型分开估计（§9）。
- **尺度：** Gumbel 的方差固定为 $\pi^2/6$，所以 $\theta$ 的单位是"相对于误差标准差"。不同样本之间系数的绝对大小不能直接比较，但**同一模型内**的相对大小和似然份额可以比较。
- **IIA：** 任意两个候选的概率比 $P(j)/P(l) = e^{V_j - V_l}$ 与其他候选无关。这一性质是 §2 抽样修正精确成立的关键，也是被批评最多的地方（§13）。
- **描述性的解释：** 本文把 $\theta$ 解释为"选择与哪些信号共变的最佳概括"，而不是因果效应。流行度与不可观测的质量相关，这一点由 §7 的上界处理。

### 1.4 系数的含义（主规格，无 FE）
下面的表给出主模型 P5 的系数、聚类标准误和 bootstrap 区间。几个读法：
- $\log d$：在已被使用的模型之间，$P \propto d^{\hat\alpha}$。$\hat\alpha$ 远小于 1，是**次线性**的优先连接。
- $\mathbb 1[d>0]$：从"没人用过"到"有人用过"，概率乘以 $e^{\hat\theta}$。这是一个巨大的**外延边际**。
- 二值特征：$e^{\hat\theta}$ 是其他特征不变时的概率比。
""")

code(r"""
cf = tab("v2s_P5_clogit")
cf["odds_ratio"] = np.exp(cf.coef)
cols = [c for c in ["param", "group", "coef", "se_cl", "z", "lo", "hi", "odds_ratio", "coef_fe", "se_cl_fe"] if c in cf]
show(cf[cols].round(3))
a = cf.set_index("param").coef
print(f"sub-linear PA: P ∝ d^{a['log_deg']:.3f} among used models; first use multiplies odds by e^{a['has_deg']:.2f} = {np.exp(a['has_deg']):.0f}")
""")

md(r"""
**写作要点：**
- **正文：** 只写 (1)，以及一句"$\theta=0$ 是均匀连接，只有 $\log d$ 时是优先连接"。Gumbel 推导是教科书内容，直接引用 McFadden (1974) 和 Train (2009)，不写。
- **把 $\theta$ 定位为描述性的权重：** 草稿已经这样写了，建议保留并指向 Discussion。这是 EC 审稿人会首先追问的地方。
- **次线性优先连接 + 巨大的外延边际：** 这个结果很直观，但它属于结果，建议放在 Section 5 第一段，不放在方法里。
""")

# =====================================================================================================================
md(r"""
## 2. 候选集抽样与修正

### 2.1 问题
训练集有 11.75 万次首次选择，每次的市场中位数约 34.5 万个模型。在完整市场上计算 (1) 需要约 $4\times10^{10}$ 个（选择，候选）对，在计算上不可行。所以从每个市场中抽一个候选集 $\mathcal D_k\subset\mathcal M_k$。

### 2.2 抽样方案（主规格：泊松 PPS）：$\pi$ 和 $c$ 从哪里来

**第一步：我们想要什么。** 越热门的模型越应该被抽中，因为它们是开发者真正比较的竞争者。具体地说，希望入选概率**与 degree + 1 成正比**：
$$\pi_{kl}\ \propto\ d_{kl}+1 .$$
（$d_{kl}$ 是 $l$ 在 $t_k$ 之前的 degree。$+1$ 是为了让 degree 为 0 的模型也有正的概率，因为修正要求每个模型的入选概率都大于 0。）

**第二步："成正比"只规定了比例，没有规定大小。** 它只说 degree 为 99 的模型被抽中的概率是 degree 为 0 的 100 倍，并没有说概率具体是多少。要把"成正比"写成等式，需要一个比例常数 $c_k$：
$$\pi_{kl} = c_k\,(d_{kl}+1).$$
**$c_k$ 就是这个比例常数，即"每单位 $(d+1)$ 的入选概率"。** degree 为 0 的模型入选概率是 $c_k$，degree 为 9 的是 $10c_k$。$c_k$ 越大，所有概率越大，候选集越大。

**第三步：概率不能超过 1。** 最热门的模型可能有 $c_k(d+1)>1$，这时截断为 1，表示它们必然入选：
$$\pi_{kl}=\min\{1,\ c_k (d_{kl} + 1)\}. \tag{2}$$

**第四步：选 $c_k$，使候选集大约有 $S=300$ 个候选。** 每个模型独立地决定是否入选（泊松抽样）。候选集的期望大小等于入选概率之和：令 $I_l=\mathbb 1[l\in\mathcal D_k]$，则 $|\mathcal D_k|=\sum_l I_l$；期望的线性性（不需要独立）给出
$$E|\mathcal D_k|=\sum_l E[I_l]=\sum_l\pi_{kl}.$$
例如三个模型的入选概率是 1、0.5、0.1，平均入选 1.6 个。令期望大小等于 300：
$$\sum_{l\in\mathcal M_k}\min\{1,\ c_k(d_{kl}+1)\}=300 .$$
式中除 $c_k$ 外都是已知的（每个模型的 degree），所以这是**一个只含未知数 $c_k$ 的方程，解出它就确定了概率的大小**。具体解法见 §2.5。

**为什么每次选择都有自己的 $c_k$：** 每次选择发生在不同时刻，市场的规模和 degree 分布都不同。要让每次都约有 300 个候选，就要为每次选择重新解一次。市场越大，$c_k$ 越小。

**最后：** 被选中的父模型 $j_k$ 总是加入 $\mathcal D_k$。如果它没被抽中，就把它补进去，其 $\pi$ 仍用它自己的值。

### 2.3 Proposition 1（抽样修正）及其证明
**命题：** 在 (1) 和抽样方案 (2) 下，
$$
P(j \mid \mathcal D_k) = \frac{\exp(\theta^\top x_{kj} - \log \pi_{kj})}{\sum_{l \in \mathcal D_k}\exp(\theta^\top x_{kl} - \log\pi_{kl})}. \tag{3}
$$
最大化 $\sum_k \log P(j_k\mid\mathcal D_k)$ 得到 $\theta$ 的一致估计。

**证明（McFadden 1978 的"正条件"论证）：**
1. **给定 $j$ 被选中，抽到某个集合 $\mathcal D \ni j$ 的概率。** 除 $j$ 以外的每个 $l$ 独立入选；$j$ 不论是否被抽中都会出现在 $\mathcal D$ 中，所以
$$ q(\mathcal D \mid j) = \prod_{l\in\mathcal D\setminus\{j\}}\pi_l \prod_{l\notin\mathcal D}(1-\pi_l). $$
2. **任意两个 $j, l\in\mathcal D$ 的比值。** 两式的乘积只在"$j$ 和 $l$ 各自那一项"上不同：$q(\mathcal D\mid j)$ 含 $\pi_l$ 而不含 $\pi_j$，$q(\mathcal D\mid l)$ 反之。所以
$$ \frac{q(\mathcal D\mid j)}{q(\mathcal D\mid l)} = \frac{\pi_l}{\pi_j}. $$
3. **贝叶斯公式。** 研究者观察到 $\mathcal D$ 和 $j$，则
$$
P(j\mid\mathcal D) = \frac{P(j)\,q(\mathcal D\mid j)}{\sum_{l\in\mathcal D}P(l)\,q(\mathcal D\mid l)}
= \frac{e^{V_j}\,q(\mathcal D\mid j)}{\sum_{l\in\mathcal D}e^{V_l}\,q(\mathcal D\mid l)}.
$$
用第 2 步把每个 $q(\mathcal D\mid l)$ 写成 $q(\mathcal D\mid j)\,\pi_j/\pi_l$：分母变为 $q(\mathcal D\mid j)\,\pi_j\sum_{l\in\mathcal D}e^{V_l}/\pi_l$，分子可以写成 $q(\mathcal D\mid j)\,\pi_j\,e^{V_j}/\pi_j$。公因子 $q(\mathcal D\mid j)\pi_j$ 相消，得到 $P(j\mid\mathcal D)=\frac{e^{V_j}/\pi_j}{\sum_{l\in\mathcal D}e^{V_l}/\pi_l}$，即 (3)。
4. **一致性。** (3) 是关于观测数据 $(j_k,\mathcal D_k)$ 的**正确设定的条件似然**。对所有 $j\in\mathcal D$ 都有 $q(\mathcal D\mid j)>0$，即正条件性质。所以标准的 M 估计论证给出一致性和渐近正态性（McFadden 1978；Train 2009 §3.7）。$\square$

**要点：** 证明在第 3 步用到了 $P(j) \propto e^{V_j}$，也就是 IIA。在混合 logit 下，$P(j)$ 不再是这种形式，修正只是近似（Guevara & Ben-Akiva 2013）。§9 按作者类型分开估计，部分回应了异质性的问题。

### 2.4 $-\log\pi$ 偏移的两个直观解释
- **Horvitz–Thompson：** $\sum_{l\in\mathcal D}e^{V_l}/\pi_l$ 是全市场分母 $\sum_{l\in\mathcal M}e^{V_l}$ 的无偏估计。抽中概率低的候选代表更多没被抽中的同类。
- **基准模型：** 在 $\theta=0$ 时，(3) 给每个抽中的候选权重 $1/\pi$。也就是说，"均匀连接"在抽样后仍然是"全市场每个模型等概率"。所以似然增益 $\ell(\hat\theta)-\ell(0)$ 有清楚的含义（§5、§6）。

### 2.5 求解 $c_k$：$\sum_l\pi_{kl}=S$ 是怎么解出来的

**第一步：回顾要解的方程（§2.2 第四步）。** 期望的候选集大小等于入选概率之和（期望的线性性），所以
$$E|\mathcal D_k| = \sum_{l\in\mathcal M_k}\Pr(l\in\mathcal D_k) = \sum_{l\in\mathcal M_k}\pi_{kl}.$$
令它等于目标大小 $S=300$，就得到一个只含一个未知数 $c_k$ 的方程：
$$\Sigma(c) \equiv \sum_{l\in\mathcal M_k}\min\{1,\ c\,(d_{kl}+1)\} = S.$$
（被选父模型若没被抽中会被补入，所以实际的平均大小略大于 $S$。方案 A 删去了作者历史，所以平均为 299.5。）

**第二步：按 degree 分组。** $\pi$ 只依赖于 degree，所以把市场按 degree 值分组：degree 为 $\delta$ 的模型有 $n_\delta$ 个（$\delta=0,1,2,\dots$，权重 $\delta+1$）。方程变为
$$\Sigma(c) = \sum_{\delta} n_\delta\,\min\{1,\ c(\delta+1)\} = S.$$

**第三步：$\Sigma(c)$ 的形状。** 每一项 $\min\{1, c(\delta+1)\}$ 都是 $c$ 的分段线性函数：
- $c < 1/(\delta+1)$ 时它等于 $c(\delta+1)$，随 $c$ 线性增长；
- $c \ge 1/(\delta+1)$ 时它**饱和**为 1，即这一组的模型必然入选。

degree 越大，饱和得越早。所以对任意 $c$，饱和的总是 **degree 最大的若干组**。$\Sigma(c)$ 连续、单调递增，从 0 增长到 $|\mathcal M_k|$，所以当 $|\mathcal M_k| > S$ 时方程有唯一解。

**第四步：给定"哪些组饱和"，方程是线性的。** 把正 degree 从大到小排成 $\delta_1>\delta_2>\dots$，假设恰好前 $m$ 组饱和：
$$\Sigma(c) = \underbrace{\sum_{i\le m}n_{\delta_i}}_{\text{饱和组：每个模型贡献 }1} + c\underbrace{\Big(n_0 + \sum_{i>m}n_{\delta_i}(\delta_i+1)\Big)}_{\text{未饱和组：贡献 }c(\delta+1)} = S$$
$$\Rightarrow\quad c_m = \frac{S - \sum_{i\le m}n_{\delta_i}}{n_0 + \sum_{i>m}n_{\delta_i}(\delta_i+1)}.$$
这就是 2.5 节那个式子的来历：**分子**是"还没被必然入选的模型占用的名额"，**分母**是未饱和模型的总权重。

**第五步：找出正确的 $m$。** $c_m$ 只有在与"前 $m$ 组饱和"的假设自洽时才是解：
- 第 $m$ 组确实饱和：$c_m(\delta_m+1)\ge 1$；
- 第 $m+1$ 组确实没有饱和：$c_m(\delta_{m+1}+1) < 1$；
- 零 degree 组没有饱和：$c_m \le 1$。

从 $m=0$ 开始依次尝试，第一个满足条件的 $m$ 就给出 $c_k$。由于 $\Sigma$ 单调，这样的 $m$ 唯一。如果 $|\mathcal M_k|\le S$，则全部模型入选，$c=\infty$。

**实现：** replay 按时间顺序处理选择，增量维护每个模态的 degree 直方图 $\{n_\delta\}$。每次只需按上面的方法遍历一遍不同的 degree 值（`replay.py::_pps_c`，同一时刻、同一模态的选择共用一个 $c$）。degree 为 0 的模型先抽二项分布 $\mathrm{Bin}(n_0, c)$ 的个数，再用拒绝抽样取出具体模型，这样不必逐个遍历几十万个零 degree 模型。

**下面用一个小例子演示：** 3 个模型 degree 为 99，10 个为 9，1,000 个为 0，目标 $S=50$。
""")

code(r"""
def solve_c(hist, S):
    # hist: {degree: count}. Returns c with sum_delta n_delta * min(1, c (delta + 1)) = S (step 5 above).
    n0 = hist.get(0, 0)
    pos = sorted((d for d in hist if d > 0), reverse=True)
    if sum(hist.values()) <= S:
        return np.inf, []
    trace = []
    for m in range(len(pos) + 1):
        sat = sum(hist[d] for d in pos[:m])
        W = n0 + sum(hist[d] * (d + 1) for d in pos[m:])
        c = (S - sat) / W
        ok = (m == 0 or c * (pos[m - 1] + 1) >= 1) and (m == len(pos) or c * (pos[m] + 1) < 1) and c <= 1
        trace.append(dict(m=m, saturated_models=sat, unsaturated_weight=W, c=c, consistent=ok))
        if ok:
            return c, trace
    raise ValueError("no consistent m")

hist = {99: 3, 9: 10, 0: 1000}
c, trace = solve_c(hist, 50)
show(pd.DataFrame(trace).round(4))
pi = {d: min(1, c * (d + 1)) for d in hist}
print(f"c = {c:.5f}; pi: " + ", ".join(f"degree {d}: {p:.4f}" for d, p in pi.items()))
print(f"check: expected set size = {sum(hist[d] * pi[d] for d in hist):.4f} (target 50)")
""")

md(r"""
### 2.6 模拟演示：修正是否必要、PPS 是否更有效
下面在一个已知参数的合成市场上验证 Proposition 1：
- **市场：** 10,000 个模型，degree 服从重尾分布。效用 $V = 0.8\log(d+1) + 1.0\,x$，其中 $x$ 是随选择变化的"匹配"特征。
- **样本：** 每次重复生成 2,000 次选择（在完整市场上按 (1) 精确抽取），共重复 20 次。
- **四种估计：**
  1. 完整市场（基准）；
  2. PPS 抽样 + 修正（$E|\mathcal D|=100$）；
  3. 均匀抽样 + 修正（$|\mathcal D|\approx100$）；
  4. PPS 抽样但**不加修正**。

**预期：**
- 2、3 都无偏；
- 4 的 $\log(d+1)$ 系数应当偏低约 1，因为被省略的偏移 $-\log\pi = -\log c - \log(d+1)$ 恰好被这个系数吸收；匹配系数 $x$ 不受影响。
""")

code(r"""
def fit_logit(sets, k, iters=50):
    # Newton on padded arrays: sets = list of (X [n, k], offset [n], chosen index)
    m = max(len(o) for _, o, _ in sets)
    X = np.zeros((len(sets), m, k)); O = np.full((len(sets), m), -np.inf); ch = np.zeros(len(sets), int)
    for i, (x, o, c) in enumerate(sets):
        X[i, :len(o)] = x; O[i, :len(o)] = o; ch[i] = c
    rows = np.arange(len(sets))
    def evalf(th):
        v = X @ th + O
        mx = v.max(1, keepdims=True)
        e = np.exp(v - mx); den = e.sum(1, keepdims=True)
        ll = float((v[rows, ch] - mx[:, 0] - np.log(den[:, 0])).sum())
        return ll, e / den
    th = np.zeros(k)
    ll, p = evalf(th)
    for _ in range(iters):
        xb = (p[..., None] * X).sum(1)
        g = (X[rows, ch] - xb).sum(0)
        dx = X - xb[:, None, :]
        H = -np.einsum("cs,csi,csj->ij", p, dx, dx)
        step = -np.linalg.solve(H, g)       # Newton ascent direction (H negative definite)
        t = 1.0
        while True:                          # backtracking: the log-likelihood is concave
            ll_new, p_new = evalf(th + t * step)
            if ll_new >= ll - 1e-10 or t < 1e-6:
                break
            t /= 2
        th, ll, p = th + t * step, ll_new, p_new
        if np.abs(t * step).max() < 1e-8:
            break
    return th, np.sqrt(np.diag(np.linalg.inv(-H)))

rng = np.random.default_rng(0)
N, K, R, S = 10_000, 2_000, 20, 100
d = np.minimum(np.floor(rng.pareto(1.1, N) * 1.5), 5000).astype(int)
ld = np.log1p(d); theta = np.array([0.8, 1.0])
pi_unc = np.minimum(1, (d + 1) * S / (d + 1).sum())
for _ in range(30):   # solve c with saturation (eq. 2)
    c = (S - (pi_unc >= 1).sum()) / ((d + 1) * (pi_unc < 1)).sum()
    pi_unc = np.minimum(1, c * (d + 1))
res = {k: [] for k in ["full market", "PPS + correction", "uniform + correction", "PPS, no correction"]}
for r in range(R):
    sets = {k: [] for k in res}
    for _ in range(K):
        x = rng.normal(size=N)
        V = theta[0] * ld + theta[1] * x
        j = np.argmax(V + rng.gumbel(size=N))
        Xf = np.column_stack([ld, x])
        if r < 3:   # the full-market fit is slow; 3 replicates suffice for the benchmark
            sets["full market"].append((Xf, np.zeros(N), j))
        for name, pi in (("PPS", pi_unc), ("uniform", np.full(N, S / N))):
            take = rng.random(N) < pi; take[j] = True
            idx = np.flatnonzero(take); cpos = int(np.flatnonzero(idx == j)[0])
            if name == "PPS":
                sets["PPS + correction"].append((Xf[idx], -np.log(pi[idx]), cpos))
                sets["PPS, no correction"].append((Xf[idx], np.zeros(len(idx)), cpos))
            else:
                sets["uniform + correction"].append((Xf[idx], -np.log(pi[idx]), cpos))
    for k_, s_ in sets.items():
        if s_:
            res[k_].append(fit_logit(s_, 2)[0])
sim = pd.DataFrame({k: dict(mean_log_deg=np.mean([t[0] for t in v]), sd_log_deg=np.std([t[0] for t in v], ddof=1),
                            mean_x=np.mean([t[1] for t in v]), sd_x=np.std([t[1] for t in v], ddof=1), reps=len(v))
                    for k, v in res.items()}).T
print(f"truth: log(d+1) {theta[0]}, x {theta[1]}; pi = 1 for {(pi_unc >= 1).sum()} models")
show(sim.round(3))
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
names = list(res)
for a_, (col, lab_, tv) in zip(axs, [(0, "log(d+1)", theta[0]), (1, "match feature x", theta[1])]):
    for i, k_ in enumerate(names):
        v = np.array(res[k_])[:, col]
        a_.scatter(v, np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), s=10, color=C[i], alpha=0.7)
    a_.axvline(tv, color=GRAY, lw=1, ls="--")
    a_.set_xlabel(f"estimated coefficient on {lab_} (true {tv})")
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names); axs[0].invert_yaxis()
axs[0].set_title("Synthetic check of the sampling correction (one dot per replicate)", loc="left")
plt.tight_layout(); plt.show()
""")

md(r"""
**怎么读：**
- 修正后的两种抽样都围绕真值，与完整市场的估计一致。
- 不加修正时，$\log(d+1)$ 的系数系统性地偏低，偏差接近 1，就是被省略的偏移；匹配系数不受影响。
- **效率：** 在这个小市场里，两种设计对 $\log(d+1)$ 系数的精度相当；但均匀抽样下匹配系数 $x$ 的标准差约大 40%。原因是 PPS 把被选中概率高的候选（热门模型）放进候选集，被选者与"真正的竞争者"之间的对比更多，每次选择提供的信息更多。

在真实数据中，差别比这里大得多：市场是 34 万而不是 1 万，均匀抽出的候选集几乎从不包含热门模型。§2.8 显示，均匀设计的聚类标准误中位数是 PPS 的 2.2 倍，而且估计的权重本身也发生了变化。
""")

md(r"""
### 2.7 真实候选集的描述与 HT 检验
下面读取主规格候选集中的 `log_q`（即 $\log\pi$），描述三件事：
- 每个候选集里 $\pi=1$ 的候选有几个，被选父模型有多大比例落在 $\pi=1$ 的层；
- 被选父模型的 $\pi$ 的分布；
- **HT 检验：** $\hat N_k = 1 + \sum_{l\in\mathcal D_k\setminus\{j_k\}} 1/\pi_{kl}$ 应当是市场规模 $|\mathcal M_k|$ 的无偏估计。这里用"同模态、更早创建"的模型数作为 $|\mathcal M_k|$ 的近似；方案 A 还会去掉作者用过的父模型，这部分很小。
""")

code(r"""
from hfpa.v2data import load_choices
ch = load_choices("v2_pps")
ids = set(ch.index[ch.pair_first.to_numpy()])
parts = []
for f in sorted(glob.glob(f"{CH}/feats/*.parquet")):
    if f.endswith(".notext.parquet"):
        continue
    x = pd.read_parquet(f, columns=["choice_id", "chosen", "log_q", "author_reuse", "fe"])
    parts.append(x[x.choice_id.isin(ids) & (x.author_reuse == 0)])
R_ = pd.concat(parts, ignore_index=True)
R_["inv"] = np.exp(-R_.log_q.astype(np.float64))
g = R_.groupby("choice_id")
cs = pd.DataFrame({"size": g.size(), "certain": (R_.log_q == 0).groupby(R_.choice_id).sum(),
                   "ht": 1 + R_[R_.chosen == 0].groupby("choice_id").inv.sum()})
chosen_lq = R_[R_.chosen == 1].set_index("choice_id").log_q
cs["chosen_pi1"] = (chosen_lq.reindex(cs.index) == 0)
cs["holdout"] = ch.holdout.reindex(cs.index).to_numpy()
tr = cs[~cs.holdout]
print(f"choices {len(cs):,} (train {len(tr):,}); rows {len(R_):,} (train {int(tr['size'].sum()):,})")
print(f"set size: mean {cs['size'].mean():.1f}, median {cs['size'].median():.0f}; pi = 1 per set: mean "
      f"{cs.certain.mean():.2f} (all), {tr.certain.mean():.2f} (train)")
print(f"chosen parent has pi = 1: {pct(cs.chosen_pi1.mean())} (all), {pct(tr.chosen_pi1.mean())} (train)")
hub = R_.fe.to_numpy() > 0
print(f"rows of the 500 FE hubs: {hub.sum():,}; of these with pi < 1 (offset != 0): {pct((R_.log_q.to_numpy()[hub] < 0).mean())}")
# true market size: same modality, born before t
nodes = pd.read_parquet(f"{DATA}/processed/nodes/nodes.parquet", columns=["birth", "modality_code"])
true_n = np.zeros(len(cs))
cc = ch.reindex(cs.index)
for m, grp in cc.groupby("modality"):
    b = np.sort(nodes.birth.to_numpy()[nodes.modality_code.to_numpy() == m])
    true_n[cc.index.get_indexer(grp.index)] = np.searchsorted(b, grp.t.to_numpy(), "left")
cs["true_n"] = true_n
ratio = cs.ht / cs.true_n
print(f"HT market size / true market size: mean {ratio.mean():.3f}, median {ratio.median():.3f}, "
      f"5-95% [{ratio.quantile(.05):.3f}, {ratio.quantile(.95):.3f}]")
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(9, 3))
pi_ch = np.exp(chosen_lq.to_numpy())
axs[0].hist(np.log10(pi_ch), bins=60, color=C[0])
axs[0].set_xlabel("log10 inclusion probability of the chosen parent"); axs[0].set_ylabel("choices")
axs[0].set_title("Chosen parents: pi = 1 at the right edge", loc="left")
s_ = cs.sample(min(20000, len(cs)), random_state=0)
axs[1].scatter(s_.true_n, s_.ht, s=2, alpha=0.3, color=C[0])
lim = [s_.true_n.min(), s_.true_n.max()]
axs[1].plot(lim, lim, color=GRAY, lw=1, ls="--")
axs[1].set_xscale("log"); axs[1].set_yscale("log")
axs[1].set_xlabel("models in the market (same modality, born earlier)"); axs[1].set_ylabel("Horvitz-Thompson estimate")
axs[1].set_title("HT check of the sampling probabilities", loc="left")
plt.tight_layout(); plt.show()
""")

md(r"""
### 2.8 三种抽样设计的对比（回答"为什么第 9 节只有一种"）
replay 同时生成了三套候选集。它们都是**从全部市场中抽候选**，区别只在 $\pi$：

| 规格 | 抽样方式 | $\log q$（即 $\log\pi$） | 修正是否精确 |
|---|---|---|---|
| **v2_pps（主）** | 泊松抽样，$\pi=\min\{1,c(d+1)\}$，$E\lvert\mathcal D\rvert=300$ | $\log\pi_l$ | 精确（Prop. 1） |
| v2_strat | 分层：500 个枢纽全部纳入（$\pi=1$，**按最终 degree 选，用了未来信息**，沿用旧构造以便对照）；有 degree 层不放回抽 24 个；零 degree 层抽 24 个 | 层内 $\log(k_s/n_s)$ | 近似：层内是固定样本量的抽样，被选者补入后集合大小可变，McFadden 比值只近似成立 |
| v2_unif | 均匀抽 50 个（加上被选者和作者历史） | $\log(50/n)$ | 精确（对称设计） |

**结论：**
- **第 9 节（Section 3）只用一种是对的。** 它描述的是数据，而 HT 加权的市场均值在三种设计下估计的是同一个量。
- **三种设计的比较属于 Section 4 和稳健性部分。** 下表显示，PPS 和分层几乎一致；均匀抽样的适合份额明显更高。原因是均匀抽出的候选集几乎不含热门模型，流行特征缺少变异，部分解释力被错误地归给了匹配。这对应 Related Work 里说的："均匀设计会改变估计的权重，而不只是放宽区间"。
""")

code(r"""
rows = []
for spec in ["v2_pps", "v2_strat", "v2_unif"]:
    chk = json.load(open(f"{DATA}/processed/choices/{spec}/checks.json"))
    b = tab(f"{spec}_shapley_boot")
    b = b[b.partition == "pop / fit / inertia"].set_index("group")
    rows.append(dict(design=spec, mean_set_size=chk["mean_cands"], popularity=b.share["popularity"],
                     fit=b.share["fit (quality + match)"], inertia=b.share["inertia"],
                     ratio=b.share["ratio fit / popularity"], ratio_lo=b.lo["ratio fit / popularity"],
                     ratio_hi=b.hi["ratio fit / popularity"], boot_reps=int(b.reps.max())))
show(pd.DataFrame(rows).set_index("design").round(4))
co = {}
for spec in ["v2_pps", "v2_strat", "v2_unif"]:
    t = tab(f"{spec}_clogit"); t = t[t.model == "full"].set_index("param")
    co[spec] = t
K_ = ["log_deg", "has_deg", "lrec30", "major_org", "task_hist", "txt_sim", "same_author"]
cmp_ = pd.DataFrame({f"{s} coef": co[s].coef.reindex(K_) for s in co} | {f"{s} se_cl": co[s].se_cl.reindex(K_) for s in co})
show(cmp_.round(3))
print("SE ratio uniform / PPS (median over all coefficients):",
      round(float((co["v2_unif"].se_cl / co["v2_pps"].se_cl).median()), 2))
""")

md(r"""
**写作要点：**
- **正文：** (2)、Proposition 1 的式 (3)、证明的一句话版本（"给定 $j$ 被选中，两个成员的抽样概率比是 $\pi_l/\pi_j$"）、HT 和均匀基准的直观解释。草稿已经这样写了。
- **附录 B：** 完整证明、$c_k$ 的求解、分层与均匀设计的 $\log q$ 及其"近似成立"的说明、作者历史的处理。
- **数字要统一：** 每个候选集中 $\pi=1$ 的候选，草稿写 8.6 个。上面算出全部选择为 8.5、训练集单独另算；请以训练集或全部选择之一为准，统一口径。被选父模型 $\pi=1$ 的比例约 27%，这一点值得写进正文，它说明"热门者总在候选集里"的设计确实覆盖了大部分真实竞争者。
- **均匀设计的结果放在 Section 5 的稳健性部分**，在 4.2 末尾用一句话指过去。
- **合成演示（§2.6）不必进论文**，但"不加修正时 $\log d$ 的系数偏低约 1"是理解修正作用的好例子。如果审稿人问"修正到底有多重要"，可以放进附录 C。
""")

# =====================================================================================================================
md(r"""
## 3. 估计：似然、梯度、Hessian 与计算

### 3.1 目标函数
记 $v_{kl} = \theta^\top x_{kl} - \log\pi_{kl}$，$p_{kl} = e^{v_{kl}}/\sum_{m\in\mathcal D_k}e^{v_{km}}$。加权的对数似然是
$$\ell(\theta) = \sum_k w_k\Big[v_{kj_k} - \log\sum_{l\in\mathcal D_k}e^{v_{kl}}\Big].$$
主结果中 $w_k = 1$；作者等权和 bootstrap 时 $w_k$ 不为 1（§4、§9）。

### 3.2 梯度与 Hessian
偏移 $-\log\pi$ 不含 $\theta$，所以
$$\nabla\ell = \sum_k w_k\big(x_{kj_k} - \bar x_k\big),\qquad \bar x_k = \sum_{l}p_{kl}x_{kl},$$
$$\nabla^2\ell = -\sum_k w_k\sum_l p_{kl}(x_{kl}-\bar x_k)(x_{kl}-\bar x_k)^\top = -\sum_k w_k\,\mathrm{Cov}_{p_k}(x).$$
- Hessian 是负的加权协方差矩阵之和，所以 $\ell$ 是**凹函数**。
- 只要特征在候选集内不共线，最优解就唯一。
- 从任何起点出发都收敛到同一点，所以热启动只影响速度，不影响结果。这一点对 Shapley 的 32 次拟合和 bootstrap 很重要。

在一阶条件 $\nabla\ell = 0$ 下，被选父模型的平均特征等于模型预测的平均特征。这是一个"矩匹配"的直观解释。

### 3.3 固定效应模型（§7 用）
$$V_{kl} = \theta^\top x_{kl} + \sum_{h=1}^{500}\phi_h\,\mathbb 1[l = h].$$
- 500 个枢纽是留出切点 $t_h$ 时 degree 最高的 500 个模型，事前确定，与抽样无关。
- 非枢纽的 $\phi=0$，作为基准，所以 $\phi_h$ 是"相对于非枢纽"的不变吸引力。
- 加一个很小的 L2 惩罚 $\tfrac{\lambda}{2}\|\phi\|^2$（$\lambda=10^{-4}$），使很少出现在候选集里的枢纽在数值上可识别。

**为什么这个式子里没有 $-\log\pi$：** $V_{kl}$ 是**效用**，即模型对开发者行为的设定，与式 (1) 中的 $\theta^\top x_{kl}$ 对应。$-\log\pi_{kl}$ 不是效用的一部分，它是**研究者抽样**造成的修正，只在用抽样候选集计算似然时出现。所以带 FE 时，估计用的仍然是式 (3)：
$$P(j\mid\mathcal D_k) = \frac{\exp(V_{kj} - \log\pi_{kj})}{\sum_{l\in\mathcal D_k}\exp(V_{kl} - \log\pi_{kl})},\qquad V_{kl} = \theta^\top x_{kl} + \sum_h\phi_h\mathbb 1[l=h].$$
- Proposition 1 的证明对任意形式的 $V$ 都成立，只要求它是 logit。所以加入 FE 不改变修正。
- 在代码中，`log_q` 列作为偏移进入每一个模型，包括 FE 模型和 Shapley 的全部子集（`clogit.py` 中效用为 $X\theta + \phi_{fe} - \log q$）。
- FE 的枢纽是 $t_h$ 时的前 500 名，但它们在候选集中**大多不是** $\pi=1$：§2.7 的统计显示，枢纽所在的 429 万行中有 73.6% 的 $\pi<1$（较早的选择里这些模型的 degree 还不高；而且 $\pi=1$ 只覆盖每个候选集中约 8.5 个最热门的模型）。所以偏移和 FE 必须同时出现，不能省略。
- **写论文时的建议：** 在 4.5 写 FE 模型时加一句"estimated with the same offset as (3)"，避免读者产生同样的疑问。

**代码中偏移在哪里出现（核对 `clogit.py` 与 `v2_networks.py`）：**

| 环节 | 代码 | 偏移 |
|---|---|---|
| 所有模型的似然（无 FE、有 FE、Shapley 的全部子集、bootstrap） | `utility()`：`u = X @ θ − lq`，有 FE 时再加 `φ[fe]` | 加 |
| 均匀连接基准（$\theta=0$） | 同一函数，特征为空，`u = −lq` | 加 |
| 留出集平均对数似然 | 同上 | 加 |
| SIR 模拟与恢复检验 | `sir_probs()`：`v = u − log_q` | 加 |
| 留出集 top-k 命中率 | `evaluate()` 中 `lq` 置 0 | **不加**：top-k 评价的是行为模型对候选的排序，加偏移会让抽样概率低的冷门模型被人为排前 |

- **抽样只做一次：** 每个被抽中的候选（包括枢纽）都带着自己的 $\pi$。FE 只是给枢纽那一行多加一个参数 $\phi_h$，没有单独为 FE 抽样。
- **$\pi=1$ 的行偏移为 $-\log 1=0$，** 看起来像没加，其实是加了一个 0。

### 3.4 计算
- **数据结构：** 按候选集大小分桶（同一桶内大小相差不超过 10%），每桶补齐成一个张量，常驻 GPU。特征用 float32 存储，似然、梯度和 Hessian 用 float64 累加。
- **优化：** L-BFGS（强 Wolfe 线搜索），收敛后用解析 Hessian 计算标准误。
- **规模：** 训练集 3,520 万行，26 个特征。无 FE 的完整模型约 1 分钟；500 个 FE 的模型约 40 分钟，主要花在 526 维的 Hessian 和聚类标准误上；带 FE 的 Shapley 因为热启动而很快：四组口径下 32 次带 FE 的拟合约 8 分钟；v2.1 五组口径需要 64 次。
""")

code(r"""
info = P5["info"]
print(f"train choices {info['n_train']:,}; rows {info['rows_train']:,}; authors {info['authors']:,}; "
      f"features {len(P5['feats'])}; dropped constant {info['dropped']}")
print(f"log-likelihood: model {P5['nofe']['ll']:,.0f}; uniform attachment {P5['u0']:,.0f}; "
      f"pseudo-R2 = {1 - P5['nofe']['ll'] / P5['u0']:.3f}")
if "fe" in P5:
    print(f"with 500 FE: {P5['fe']['ll']:,.0f}; pseudo-R2 = {1 - P5['fe']['ll'] / P5['u0']:.3f}")
""")

md(r"""
**写作要点：**
- **正文：** 可以不写梯度和 Hessian，但应写一句"似然是凹的，所以每次重新拟合都收敛到唯一最优"。这句话为 Shapley 和 bootstrap 的热启动提供了理由。
- **计算细节**（分桶、GPU、L-BFGS）在正文用一两句就够了，草稿已经写了。EC 读者关心的是"全量数据、没有再抽样"，而不是实现细节。
- **FE 模型的式子放在 4.5 正文。** 惩罚项和"500 个事前确定"的细节可以放在附录。
""")

# =====================================================================================================================
md(r"""
## 4. 推断：按作者聚类的标准误与乘数 bootstrap

### 4.1 为什么要聚类
同一作者的选择高度相关：同一个项目、同样的偏好、批量上传。如果把选择当作独立的，标准误会被严重低估。

### 4.2 聚类稳健的三明治方差
令 $s_k = w_k(x_{kj_k}-\bar x_k)$ 为选择 $k$ 的得分，$H = -\nabla^2\ell(\hat\theta)$。按作者把得分加总，$S_a = \sum_{k: a(k)=a}s_k$，则
$$\widehat{\mathrm{Var}}(\hat\theta) = H^{-1}\Big(\sum_a S_aS_a^\top\Big)H^{-1}.$$
它对作者内任意形式的相关都稳健，要求作者之间独立、作者数足够多。训练集有约 6.2 万位作者，这一点没有问题。

### 4.3 设计效应：为什么全量数据的标准误只缩小到 10% 样本的 0.65
- 如果选择独立，样本量扩大 10 倍，标准误缩小到 $\sqrt{0.1}=0.32$。
- 如果同一作者的选择完全相关，有效样本量是作者数而不是选择数。方差与 $\sum_a n_a^2/N^2$ 成正比（$n_a$ 是作者 $a$ 的选择数，$N=\sum_a n_a$）。
- 下面计算这个量，以及主模型中聚类标准误与独立标准误之比。

### 4.4 乘数（贝叶斯）bootstrap
对 Shapley 份额这类导出量，三明治公式不适用。每次重复：
1. 每位作者抽一个权重 $\xi_a\sim\mathrm{Exp}(1)$，令 $w^*_k = w_k\,\xi_{a(k)}$；
2. 用 $w^*$ 重新拟合全部 32 个子集模型，从点估计热启动；
3. 重新计算 Shapley 份额与"适合/流行"比值。

一共 50 次重复，取 2.5% 和 97.5% 分位数作为区间。
- **为什么是 Exp(1)：** 归一化后的 Exp(1) 权重就是 Dirichlet(1,…,1)，即 Rubin (1981) 的贝叶斯 bootstrap。它等价于"按作者重抽样"的平滑版本，不会出现某个作者被抽到 0 次而导致特征不变的问题。
- **作者整体加权**，所以作者内的相关被保留下来，与聚类标准误的逻辑一致。
""")

code(r"""
tr_ids = np.unique(R_.choice_id[~ch.holdout.reindex(R_.choice_id).to_numpy()])
n_a = ch.author.reindex(tr_ids).value_counts().to_numpy()
N_ = n_a.sum()
print(f"train choices {N_:,} by {len(n_a):,} authors; mean {N_ / len(n_a):.2f}, max {n_a.max():,} per author")
print(f"sum n_a^2 / N = {np.sum(n_a.astype(float) ** 2) / N_:.1f}  (variance inflation if choices within an author "
      "were perfectly dependent; 1 if independent)")
v = tab("v2_pps_clogit"); v = v[v.model == "full"]
r = (v.se_cl / v.se)
print(f"cluster / iid SE in the main model: median {r.median():.2f}, range [{r.min():.2f}, {r.max():.2f}]  "
      f"-> variance inflation {r.median() ** 2:.1f}")
b = cf.dropna(subset=["lo"]) if "lo" in cf else None
if b is not None and len(b):
    w_boot = (b.hi - b.lo) / (2 * 1.96)
    print(f"bootstrap half-width / (1.96 x cluster SE): median {np.median(w_boot / b.se_cl):.2f}")
""")

md(r"""
**写作要点：**
- **正文：** 一句"标准误按作者聚类；导出量用按作者的乘数 bootstrap（每位作者一个 Exp(1) 权重，50 次）"。草稿已经这样写了。
- **设计效应**（为什么只缩小到 0.65）放在附录 C。它的价值是向审稿人说明：全量数据不是为了"更窄的区间"，而是为了不丢掉作者，结论不随抽样变化。
- **bootstrap 与聚类标准误的一致性**（上面的比值接近 1）可以在附录里一句话带过，说明两种推断方法相互印证。
""")

# =====================================================================================================================
md(r"""
## 5. 样本外评价：留出集指标

按时间把最后 10% 的选择留出。切点 $t_h$ = 2025-05-05 09:48:33。用训练集的估计 $\hat\theta$，在留出集上计算三个量：
- **平均对数似然** $\frac{1}{N_h}\sum_{k\in h}\log P(j_k\mid\mathcal D_k;\hat\theta)$；
- **相对均匀连接的增益**：平均对数似然减去 $\theta=0$ 时的平均对数似然。由于偏移的存在，均匀连接的 $\log P(j\mid\mathcal D)=-\log\pi_j-\log\sum_l 1/\pi_l\approx -\log|\mathcal M|$。增益约 6.6 nats，即真实父模型的概率比"随机猜"高 $e^{6.6}\approx 700$ 倍。
- **top-k 命中率**：按 $\hat\theta^\top x$ 排序（**不加** $-\log\pi$，同分时随机打破），被选父模型排在前 $k$ 名的比例。

两点说明：
- **留出集上的 Shapley 份额**用同样的 32 个子集模型计算，只是价值函数换成留出集的平均对数似然。一组特征只有在能预测**未来**选择时，才能在留出集上得分。
- **FE 在留出集上的份额**更有意义：FE 记住的是训练期的枢纽，留出期出现的新枢纽它不认识。所以 FE 在留出集上的份额，是"不变的枢纽属性"能解释多少的一个更保守的度量（§7）。
""")

code(r"""
h = P5["nofe"]["hold"]
print(f"holdout: mean ll {h['mean_ll']:.3f}; uniform {P5['u0h']:.3f}; gain {h['mean_ll'] - P5['u0h']:.3f} nats "
      f"(x{np.exp(h['mean_ll'] - P5['u0h']):,.0f}); top-1 {pct(h['top1'])}; top-10 {pct(h['top10'])}")
if "fe" in P5:
    hf = P5["fe"]["hold"]
    print(f"with FE: mean ll {hf['mean_ll']:.3f}; top-1 {pct(hf['top1'])}; top-10 {pct(hf['top10'])}")
""")

md(r"""
**写作要点：**
- **正文：** 一句话定义"留出集上的增益"，以及"份额在样本内和留出集上都报告"。top-k 是辅助指标，放在结果表里即可，不必在方法里定义。
- **"高 700 倍"这种直观的翻译**放在结果节的第一段，比单纯报告 pseudo-$R^2$ 更好理解。
""")

# =====================================================================================================================
md(r"""
## 6. 分解：Shapley 值

### 6.1 为什么需要
各组特征相关：流行的模型往往文档更完整，也更常匹配常见任务。所以"加入一组后似然增加多少"取决于先加了哪些组。先加流行再加匹配，匹配的增益很小；先加匹配，它的增益就大得多。任何一种固定顺序的嵌套模型比较都隐含着一个任意的顺序。

### 6.2 定义
令 $\mathcal G$ 为特征组的集合（v2.1：流行、通用质量、需求匹配、自供给、习惯，共 5 组），$\hat\theta_{\mathcal S}$ 是只含 $\mathcal S\subseteq\mathcal G$ 中各组的模型的最大似然估计。价值函数是相对均匀连接的似然增益：
$$G(\mathcal S) = \ell(\hat\theta_{\mathcal S}) - \ell(0),\qquad G(\emptyset) = 0.$$
组 $g$ 的 Shapley 值是它在所有加入顺序下边际贡献的平均：
$$
\phi_g = \sum_{\mathcal S\subseteq\mathcal G\setminus\{g\}}\frac{|\mathcal S|!\,(|\mathcal G|-|\mathcal S|-1)!}{|\mathcal G|!}\big[G(\mathcal S\cup\{g\}) - G(\mathcal S)\big]. \tag{4}
$$
份额是 $\phi_g/G(\mathcal G)$。

### 6.3 为什么是 Shapley：四条公理
- **有效性：** $\sum_g\phi_g = G(\mathcal G)$，份额加起来是 1。
- **对称性：** 两组如果在任何子集上贡献相同，份额就相同。
- **零贡献：** 加进任何子集都不改善似然的组，份额为 0。
- **可加性：** 对价值函数是线性的。

Shapley 值是唯一同时满足这四条的分配规则（Shapley 1953）。这为"不依赖顺序"提供了公理化的理由。

### 6.4 计算与粗粒度的划分
- **拟合次数：** 需要 $2^{|\mathcal G|}$ 次拟合（5 组为 32 次），每次从"少一组"的子集热启动。由于似然是凹的，热启动不影响结果。
- **粗粒度的划分**（流行 / 适合 / 自供给 / 习惯，其中适合 = 质量 + 匹配）：把"质量 ∪ 匹配"当作一个玩家，价值函数用对应并集的拟合，$v'(\mathcal T)=G(\cup\mathcal T)$。这需要的拟合已经全部包含在 32 次之中。
- **注意：** 粗粒度的"适合"份额**不等于**质量份额与匹配份额之和。两者的差别来自质量与匹配之间的交互。在本文数据中两者几乎相等，因为通用质量的贡献接近 0。

### 6.5 工作示例：主模型的 32 次拟合
下表列出每组的边际贡献：
- 最先加入时的贡献，$G(\{g\})$；
- 最后加入时的贡献，$G(\mathcal G)-G(\mathcal G\setminus\{g\})$；
- 在所有子集上的最小值和最大值；
- Shapley 值。

范围越宽，顺序的影响越大，任何一种嵌套比较都可能误导。
""")

code(r"""
from itertools import combinations
fits, groups = P5["fits"], P5["groups"]
players = list(groups)
Gf = lambda S: fits[frozenset(S)]["ll"] - fits[frozenset()]["ll"]
tot = Gf(players)
rows = []
from math import factorial
n = len(players)
for g in players:
    others = [p for p in players if p != g]
    marg, sh = [], 0.0
    for k in range(n):
        for S in combinations(others, k):
            m_ = Gf(list(S) + [g]) - Gf(S)
            marg.append(m_)
            sh += factorial(k) * factorial(n - k - 1) / factorial(n) * m_
    rows.append(dict(group=g, first=Gf([g]), last=tot - Gf(others), min=min(marg), max=max(marg), shapley=sh,
                     share=sh / tot))
W = pd.DataFrame(rows).set_index("group")
print(f"G(all groups) = {tot:,.0f} nats; sum of Shapley values = {W.shapley.sum():,.0f} (efficiency)")
show(W.round(0).assign(share=W.share.round(4)))
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 2.6))
lab = {"pop": "popularity", "qual": "general quality", "match": "demand match", "self": "self-supply", "habit": "habit"}
for i, (g, r_) in enumerate(W.iterrows()):
    ax.plot([r_["min"] / tot, r_["max"] / tot], [i, i], color=C[0], lw=2, solid_capstyle="round")
    ax.scatter([r_["first"] / tot], [i], color=C[1], s=30, zorder=3, label="added first" if i == 0 else None)
    ax.scatter([r_["last"] / tot], [i], color=C[2], s=30, zorder=3, label="added last" if i == 0 else None)
    ax.scatter([r_["share"]], [i], color="black", marker="|", s=200, zorder=4, label="Shapley share" if i == 0 else None)
ax.set_yticks(range(len(W))); ax.set_yticklabels([lab.get(g, g) for g in W.index]); ax.invert_yaxis()
ax.set_xlabel("marginal gain as a share of the full-model gain")
ax.set_title("Order dependence of the marginal gain (main model, 32 fits)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()
""")

code(r"""
sh = tab("v2s_P5_shapley")
sel = (sh.measure.isin(["in-sample", "holdout"])) & (sh.partition == "pop / fit / ...")
show(sh[sel][[c for c in ["measure", "variant", "group", "value", "share", "lo", "hi", "reps"] if c in sh]].round(4))
""")

md(r"""
**写作要点：**
- **正文：** $G(\mathcal S)$ 的定义和式 (4)，以及一句"Shapley 值是唯一满足有效性、对称性、零贡献和可加性的分配"。不需要写出公理的形式化表述。
- **工作示例（上图）很有说服力。** 例如，匹配组最先加入和最后加入时的贡献差别很大。建议在附录 C 放这张图，正文用一句话说明"顺序会改变结论，所以用 Shapley"。
- **份额的单位要讲清楚：** 这是"似然增益"的份额，不是"多少比例的选择是流行驱动的"。前者衡量的是"知道这组信号后，预测能力提高多少"。§13 有建议的表述。
- **草稿需要更新：** 草稿写的是"四组，$2^4=16$ 次拟合"。v2.1 主结果是五组（自供给与习惯拆开），需要 $2^5=32$ 次拟合；FE 作为第 6 个玩家时需要 64 次。
""")

# =====================================================================================================================
md(r"""
## 7. 通用质量的上界：枢纽固定效应

### 7.1 问题
benchmark 分数只覆盖少数模型（大部分候选的 `bench_na = 1`）。所以通用质量份额接近 0，可能是"开发者不在乎质量"，也可能只是"我们没测到质量"。

### 7.2 上界的构造
1. 在模型中加入 500 个枢纽的固定效应 $\phi_h$（§3.3）。$\phi_h$ 吸收枢纽**一切不随时间变化的属性**：不可观测的质量，也包括品牌、教程和默认地位。
2. 把 FE 作为 Shapley 的额外玩家，得到份额 $s_{FE}$。
3. **最宽的上界：** 把 $s_{FE}$ 全部算作质量，质量份额 $\le s_{qual}+s_{FE}$。这是任何不变的枢纽属性能贡献的最大份额。
4. **外部质量能解释多少：** 用枢纽的外部质量（Open LLM Leaderboard v2 平均分、Arena 评分，控制参数量和再分发账号）回归 $\hat\phi_h$。用解释的方差比例 $q$ 把 $s_{FE}$ 拆成质量部分 $q\,s_{FE}$ 和流行部分 $(1-q)\,s_{FE}$。

### 7.3 噪声校正的推导
$\hat\phi_h = \phi_h + e_h$，其中估计误差 $e_h$ 与真值不相关，方差为 $\sigma_h^2$（用 bootstrap 方差估计）。那么
$$\mathrm{Var}(\hat\phi) = \mathrm{Var}(\phi) + \overline{\sigma^2}\ \Rightarrow\ \widehat{\mathrm{Var}}(\phi) = \mathrm{Var}(\hat\phi) - \overline{\sigma^2}.$$
外部质量对真值的解释比例为
$$q = \frac{\mathrm{Var}(\hat b^\top z_h)}{\mathrm{Var}(\hat\phi) - \overline{\sigma^2}}.$$
（误差不进入拟合值的方差，所以分子不需要校正。）不校正时，分母偏大，$q$ 被低估，质量的上界偏松。只用 bootstrap 标准误小于 1 的枢纽。

### 7.4 一个需要在论文里坦白的近似
Shapley 份额对"把一个玩家拆成两部分"**不是线性的**。用 $q$ 按比例拆分 $s_{FE}$，等于假设 FE 中的质量部分与其余部分对似然增益的贡献与其方差成比例。严格的做法是把外部质量部分作为一个单独的玩家重新做 Shapley，但这需要所有枢纽都有外部质量，而覆盖率有限。建议在附录 D 说明这一点，并指出两个端点（$q=0$ 和 FE 全部算作质量）不依赖这个近似。
""")

code(r"""
show(tab("v2_bounds").round(4))
qe = tab("v2_quality_ext")
show(qe[[c for c in ["source", "controls", "hubs", "share_of_fe", "r2_noise_corrected", "quality_part_share",
                     "var_phi", "mean_noise"] if c in qe]].round(4))
""")

md(r"""
**写作要点：**
- **正文：** FE 模型的式子，以及"上界 = FE 份额全部算作质量"和"外部质量解释其中的 $q$"两句话。$q$ 的公式可以以一行的形式放进正文；噪声校正的推导放附录 D。
- **三档数字：**
  - 下界：无 FE，fit/pop = 0.057；
  - 外部质量校正后：0.078；
  - 最宽上界：0.90，即 FE 全部算作质量。

  这三档应该在 Section 5 用一张小表报告，方法节只定义。
- **留出集口径：** FE 在留出集上的份额更小，所以最宽上界在样本外更紧。这一点值得在正文提一句。
- **比例拆分的近似（§7.4）必须写。** 否则懂 Shapley 的审稿人会指出这一点。
""")

# =====================================================================================================================
md(r"""
## 8. 方法能否区分机制：恢复检验

### 8.0 这一节和前面的区别
| | §1–§7（估计） | §8（验证） |
|---|---|---|
| 已知 | 真实的选择 | 我们**自己设定**的"真实机制" |
| 未知 | 机制（系数、份额） | 方法能不能把这个机制找回来 |
| 流程 | 真实选择 → 估计 → 份额 | 设定的机制 → 生成假选择 → 用**同一套方法**估计 → 份额 → 与设定的机制对比 |

打个比方：前面是用秤称东西，这里是先用已知重量的砝码检查秤准不准。

**为什么需要：** 热门模型往往也匹配常见任务，各组特征相关。审稿人可以质疑"Shapley 分解会不会天生把功劳记到流行头上"。只有让真实机制已知，才能回答。

### 8.1 合成优先连接网络：检查整条代码管线
1. 用程序生成 8,000 个节点的网络，规则已知：新节点以权重 $d^{\alpha}$（$d>0$）或 $e^{\beta_0}$（$d=0$）连接已有节点，$\alpha=1$，$\beta_0=-1$。
2. 把它当成真实数据，跑**完全相同的代码**：重放时间顺序、计算 degree、抽候选集、算 $\log\pi$、估计条件 logit。
3. 检查 $\hat\alpha$ 是否接近 1。

管线中任何一处出错（degree 用了未来的边、$\pi$ 算错、修正漏了），$\hat\alpha$ 都会偏离 1。三种抽样设计下 $\hat\alpha$ 都在 1 的三个标准误之内；PPS 下每个节点的经验入选频率与 $\pi$ 一致。这些是 `tests/test_replay.py` 中的单元测试，不是研究结果。

### 8.2 在真实候选集上恢复已知机制
**不是**按特征组重新估计参数。分四步：

**第一步：设定"真实机制"，即效用。** 效用就是 §1 的 $V_{kl}=\theta^\top x_{kl}$。这里**不重新估计**，直接用主模型在真实数据上估出的系数 $\hat\theta$，只是保留不同的项：

| 情形 | 效用 $V_{kl}$ | 含义 |
|---|---|---|
| **SF** | $\sum_{f\in\text{流行组}}\hat\theta_f\,x_{kl,f}$ | 开发者**只看流行** |
| **QF** | $\hat\theta_{\text{qual}}\,\text{bench\_z}_{kl}+\sum_{f\in\text{匹配组}}\hat\theta_f\,x_{kl,f}+q_l$ | 开发者**只看质量和匹配**；$q_l$ 是枢纽 FE 中能被外部质量解释的部分（§7） |
| **FULL** | $\hat\theta^\top x_{kl}+\hat\phi_l$ | 完整的估计模型（含 FE） |

**第二步：生成假选择。** 对每一次真实的首次采纳 $k$：
- **不变：** 候选集 $\mathcal D_k$ 和每个候选的全部特征，都是真实数据；
- **换掉：** 真实的被选者 $j_k$。改为按设定的效用重新抽一个，抽中 $l$ 的概率是
$$P(l\mid\mathcal D_k) = \frac{\exp(V_{kl}-\log\pi_{kl})}{\sum_{m\in\mathcal D_k}\exp(V_{km}-\log\pi_{km})}.$$

这就是 SIR（sampling–importance–resampling）：按 HT 权重 $e^{V}/\pi$ 在样本上重抽，近似"在全市场上按 logit 抽取"。保留真实候选集和特征，是为了让各组特征的相关性与真实数据完全一样，检验的是方法**在真实的相关结构下**是否有效。

**第三步：** 把假选择当作真实数据，跑完整的分解（全部子集拟合 + Shapley），流程与主结果完全相同。

**第四步：** 与设定的机制对比。
- 如果分解能区分机制，SF 应当接近 100% 流行，QF 应当接近 100% 适合，FULL 应当恢复真实数据的份额。
- SF 和 QF 达不到 100%，是因为真实特征是相关的，一部分功劳"泄漏"给了相关的另一组。泄漏的大小（约 3–6%）本身就是分解误差的估计。
- **最重要的反证：** 当选择只由质量和匹配生成时（QF），分解**不会**制造出流行份额。所以真实数据中 92% 的流行份额不是方法的产物。

**与 Section 6 的关系：** SF 和 QF 也是增长网络的两个反事实。Section 6 用同样的效用生成整张网络、比较集中度；`v2_grow_recovery` 是带网络反馈的版本（SF 的 degree 随模拟更新）。
""")

code(r"""
for name in ["v2_networks_recovery", "v2_grow_recovery"]:
    t = tab(name)
    t = t[t.partition == "pop / fit / inertia"].pivot(index="network", columns="group", values="share")
    print(name); show(t.round(4))
""")

md(r"""
**写作要点：**
- **正文：** 4.6 用文字描述两个检验和三个数字（96.9% 流行、94.0% 适合、FULL 恢复 91.6 / 5.2 / 3.2）。草稿已经这样写了。SIR 的式子放在附录 C。
- **把"不会制造流行份额"作为这一小节的核心句。** 这是对"Shapley 分解偏向高方差特征"这类质疑最直接的回答。
- **待更新：** 恢复检验目前用的是四组口径。v2.1 主结果改为五组后，FULL 的恢复值应写成流行 / 适合 / 自供给 / 习惯四项。可以重跑，也可以在附录说明"自供给 + 习惯 = 原惯性组"。
""")

# =====================================================================================================================
md(r"""
## 9. v2.1：样本、分组与加权的扩展

这一节对应本轮补做的样本选择检验，决定 Section 4 末尾和 Section 5 的稳健性部分怎么写。

### 9.1 五组特征：惯性拆成自供给与习惯
- **自供给：** `same_author`，即候选是作者自己发布的模型。这在机构账号中是组织行为（在自家基座上继续开发），不是心理上的惯性。
- **习惯：** `author_reuse`（用过的父模型）、`author_family`（用过的家族）、`is_last`（上一次用的父模型）。
- **在首次采纳中**，`author_reuse` 和 `is_last` 恒为 0，习惯组只剩 `author_family`。完整模型的特征与四组时完全相同，所以系数不变（P4 与 v2 主表逐位一致），只是 Shapley 的玩家数从 4 变为 5。

### 9.2 三级样本
- **U：** 全部上传，42.3 万次；
- **D：** 24h 决策，19.9 万次，包含重复决策；
- **P：** 首次采纳，13.3 万次，主结果。

在 D 和 U 中，作者用过的父模型以 $\pi=1$ 进入候选集（`author_reuse=1` 的行保留）。**Proposition 1 仍然成立**：这些候选的入选概率是 1，比值论证不变。

### 9.3 扣除自身的流行度
在重复决策中，候选 $j$ 的 degree 包含作者 $a$ 自己此前以 $j$ 为父的子模型。令
$$o_{kj} = \#\{c:\ \text{parent}(c)=j,\ \text{author}(c)=a(k),\ \text{birth}(c)<t_k\},$$
用 $\tilde d_{kj} = d_{kj}-o_{kj}$ 替换 $d_{kj}$，对应地替换 $\log d$、$\mathbb 1[d>0]$ 和 $\log(1+r_{30})$。在 P 中 $o_{kj}\equiv 0$，结果不变；这本身就是一项检验，已经通过。

### 9.4 作者等权
$$w_k = \frac{N/A}{n_{a(k)}},$$
其中 $N$ 是选择数，$A$ 是作者数，$n_a$ 是作者 $a$ 的选择数。每位作者的总权重相同，平均权重为 1，所以对数似然的量级可比。点估计变成"典型作者"的行为，而不是"典型选择"的行为。推断仍按作者聚类，bootstrap 的权重是 $w_k\xi_{a(k)}$。

### 9.5 按作者类型分开估计与异质性检验
六类作者（大机构、再分发账号、其他组织、高产 / 中等 / 轻度个人）分别估计。异质性的似然比检验：
$$LR = 2\Big(\sum_\tau\ell_\tau - \ell_{\text{pooled}}\Big)\ \sim\ \chi^2\Big(\sum_\tau k_\tau - k\Big).$$
注意：logit 的尺度在各类型之间可以不同，所以 LR 拒绝"系数相同"，可能部分来自尺度的差异。**份额**不受尺度影响，比系数更适合跨类型比较。

### 9.6 事先确定的判断规则
主结果是 P5（P、五组、按选择加权）。其他口径如果同时满足以下两条，就称"对样本选择稳健"：
- 流行份额与主结果的差距不超过 10 个百分点；
- 适合/流行比值在主结果的 1/3 到 3 倍之间。
""")

code(r"""
rows = []
for f in sorted(glob.glob(f"{CH}/v2_samples/*/summary.pkl")):
    tag = f.split("/")[-2]
    S_ = pickle.load(open(f, "rb"))
    O = S_["shares"]
    O = O[(O.measure == "in-sample") & (O.variant == "no FE") & (O.partition == "pop / fit / ...")].set_index("group")
    cfg = S_["cfg"]
    r_ = dict(config=tag, sample=cfg["sample"], groups=cfg["groups"], weight=cfg["weight"],
              subset=cfg["atype"] or (f"drop top {cfg['drop_top']:.0%}" if cfg["drop_top"] else "all"),
              n_train=S_["info"]["n_train"], authors=S_["info"]["authors"])
    for g in ["popularity", "fit (quality + match)", "self-supply", "habit", "inertia", "ratio fit / popularity"]:
        if g in O.index:
            r_[g] = O.share[g]
    r_["boot_reps"] = int(O.reps.max()) if "reps" in O and O.reps.notna().any() else 0
    rows.append(r_)
RB = pd.DataFrame(rows).set_index("config")
if "ratio fit / popularity" not in RB or RB["ratio fit / popularity"].isna().any():
    RB["ratio fit / popularity"] = RB["fit (quality + match)"] / RB["popularity"]
m = RB.loc["P5"]
RB["d_pop_pts"] = 100 * (RB.popularity - m.popularity)
RB["ratio_vs_main"] = RB["ratio fit / popularity"] / m["ratio fit / popularity"]
RB["robust (rule)"] = (RB.d_pop_pts.abs() <= 10) & RB.ratio_vs_main.between(1 / 3, 3)
show(RB.round(4))
for name in ["v2s_hetero", "v2s_ladder"]:
    if os.path.exists(f"{TAB}/{name}.csv"):
        print(name); show(tab(name).round(4))
""")

md(r"""
**写作要点：**
- **Section 4 只需要定义**（五组、三级样本、作者等权、按类型估计、判断规则），结果放在 Section 5 的稳健性部分。建议在 4.4 末尾加一段"样本与权重"：说明主结果按选择加权、只用首次采纳，以及为什么。理由见笔记的讨论：首次采纳时作者依赖公开信号；重复选择的流行度被作者自己污染；状态依赖无法与持久偏好区分。
- **自供给 / 习惯的定义应在 Section 3 给出**（特征分组），Section 4 只说"五个玩家"。
- **判断规则要写明是事先确定的**，并如实报告哪些口径不满足。目前的结果是：所有偏离都朝"流行更主导"或"习惯挤占流行"的方向，没有任何口径让适合更重要。
- **跨类型比较用份额，不用系数**（尺度问题），这一点要在方法里说。
- 上表在作业全部完成后会包含 12 个类型配置和 U5；重跑本笔记即可更新。
""")

# =====================================================================================================================
md(r"""
## 10. 重复选择与留存的模型（Section 5/6 和附录 E 用）

### 10.0 这一节回答的是另一个问题
- **§1–§9 回答"开发者怎么挑父模型"：** 用首次采纳估计模型，再分解流行和适合。
- **§10 回答"挑得好不好"：** 作者第一次用了某个父模型之后，下一次还用不用它。继续用，说明这个父模型适合他（或者只是习惯）；用一次就换掉，可能说明不满意。所以"留下还是换"是"适合"的一个**事后证据**，比"孙模型数"更直接。

**时间顺序：** §10 在主模型估计完成之后做，用到主模型的系数（§1 的 $\hat\theta$），但和 §8 的验证无关。v2 先做了全部作者合在一起的版本，v2.1 又按作者类型分开做了一遍。

### 10.1 留下还是换
**要检验的假设：** 首次选择时匹配得越好的父模型，下一次越可能被继续使用。

**第一步：给每次首次选择的"匹配程度"打分。** 主模型里，一个候选的效用是各特征乘以系数之和。只取匹配组的那几项加起来，就是这个候选的"匹配得分"：
$$I_{\text{match},k} = \sum_{f\in\text{匹配组}}\hat\theta_f\,x_{kj_k,f}.$$
$j_k$ 是这次实际选中的父模型。同样可以算"流行得分" $I_{\text{pop},k}$、"自供给得分" $I_{\text{self},k}$ 等。这些得分就是**首次选择时，每一组特征让这个父模型显得多有吸引力**。

**第二步：看得分能否预测下一次是否留下。** 样本是此后还有下一次决策的首次采纳（75,016 次）。$R_k=1$ 表示下一次仍用同一个父模型。做一个普通的逻辑回归（$\Lambda$ 是 logistic 函数）：
$$\Pr(R_k=1) = \Lambda\big(\alpha + \beta_{\text{pop}}I_{\text{pop},k} + \beta_{\text{match}}I_{\text{match},k} + \dots + \gamma^\top z_k\big).$$
- $z_k$ 是控制变量：距下次决策的时间、下次任务是否相同、同家族是否出了新版本、作者经验。
- **关键是 $\beta_{\text{match}}$：** 大于 0，就说明匹配得越好越常留下。

### 10.2 作者固定效应：只在同一个作者内部比较
**问题：** 10.1 把所有作者混在一起，比较的是"不同作者的不同选择"。v2 的结果是 $\beta_{\text{match}}=-0.165$，即匹配越好越**不**留下，与直觉相反。

**原因是不同作者之间的构成差异**（我之前叫它"跨作者构成效应"）：
- 高产账号做过很多任务，候选与其"任务历史"重合的机会多，所以匹配得分普遍高；但它们是批量流水线，下一次几乎总是换（只有 2.8% 留下）。
- 轻度个人的匹配得分普遍低一些，但更常留下（36.6%）。
- 混在一起看，"匹配高"和"换掉"同时出现，于是系数为负。但这反映的是**谁在做选择**，而不是"匹配好导致换掉"。

**解决办法：** 只比较同一个作者自己的多次选择，即"同一个作者，匹配更好的那次是不是更常留下"。做法相当于给每个作者加一个自己的截距 $\alpha_a$（有的作者天生爱换，有的天生不换），让作者之间的差异不再进入比较。
- 作者有两万多个，直接估计两万多个截距会有偏（偶发参数问题）。条件 logit（Chamberlain 1980）用一个数学技巧把这些截距消掉，不用估计它们。
- 只有"既有留下也有换掉"的作者才提供信息。全部作者都留下或都换掉的，无从比较。

**结果：** 作者内部比较时，$\beta_{\text{match}}=+0.183$，方向变正，说明之前的负号是作者构成造成的。分类型看，轻度个人 +0.469，中等个人 +0.111，高产个人和组织不显著。

### 10.3 三分类：把"不留下"拆开
"下一次没用同一个父模型"包含两种完全不同的情况：
- **升级：** 换成同一家族的新版本（例如从 Llama-3 换到 Llama-3.1），这不代表不满意；
- **换掉：** 换成别的模型。

如果把两者都算作"不留下"，升级会被误读为不满意。所以用三个结果（留下 / 升级 / 换掉）的逻辑回归（多项 logit），分别看匹配得分对"升级"和"换掉"的影响。

### 10.4 福利是怎么定义的
**定义：** 如果作者当初选的是候选集中**匹配最好**的那个，而不是实际选的那个，下一次继续使用的概率会高多少。留存是"适合"的事后证据，所以用它衡量"没选到最匹配的"造成的损失。

**计算分三步：**
1. **匹配差距：** 在每次选择的候选中找到匹配得分最高的 $j^*$，差距 $\Delta_k = I_{\text{match}}(j^*) - I_{\text{match}}(\text{实际选的})\ge 0$。差距为 0 说明已经选到了最匹配的。
2. **换算成留存概率：** 10.2 的系数 $\beta_{\text{match}}$ 表示匹配得分每高 1，留下的对数几率高 $\beta$。换算成概率时乘以 $\bar p(1-\bar p)$，$\bar p$ 是平均留存率（逻辑回归的标准换算）：
$$\Delta\Pr(\text{留下}) \approx \beta_{\text{match}}\times\Delta_k\times\bar p(1-\bar p).$$
3. **平均：** 报告两个口径，"每次没选到最匹配的选择"的平均，以及"全部选择"的平均。

**个人作者的例子：** $\beta=0.221$，未选到最匹配时的平均差距 0.54，$\bar p=0.2825$：
$$0.221\times0.54\times0.2825\times0.7175\approx0.024,$$
即留存概率高 2.4 个百分点，相当于平均留存率的 8.6%。

**两点近似要在论文里写明：**
- 这是一阶近似，差距大时不精确；
- 作者固定效应模型不给出每个作者自己的留存率，所以用该类作者的平均留存率 $\bar p$ 来换算。

### 10.5 一个试过但不用的模型：两步选择
**想法：** 作者做重复决策时，可能分两步：
1. 先决定"用以前用过的"还是"试个新的"；
2. 再在选定的那一类里挑具体哪个。

（我之前把"以前用过的那些"叫"旧巢"，把"其余所有模型"叫"新巢"，这是嵌套 logit 的术语。）

**这个模型多了一个参数 $\lambda$，** 衡量同一类里的选项有多"可以互相替代"。例如作者常用的模型下架了，他是改用另一个用过的，还是去试新的。

**估计时遇到的困难：** 第一步需要知道"新的那一类"整体有多吸引人，也就是对几十万个模型的吸引力求和。我们只有约 300 个抽样候选，只能用加权的方式近似估计这个和：
$$\lambda\log\sum_{l\in\text{抽样的新模型}}\frac{1}{\pi_l}e^{V_l/\lambda}.$$

**结果不可信：**
- 估出 $\lambda\approx0.02$，意味着作者只在乎每一类里最好的那一个，这在行为上说不通。
- 为了检查，我们用已知 $\lambda=0.7$ 的模拟数据、50 万个模型的市场重跑这个方法，结果得到 0.10–0.47，标准误约 0.25，找不回真值；把抽样候选扩大 10 倍也没有用。

**原因：** 市场里有几十万个新模型，而作者用过的只有几个，所以第一步几乎总是"试新的"。第一步的结果几乎没有变化，数据里就没有关于 $\lambda$ 的信息。

**结论：** 不用这个模型，只用 10.1–10.3 这些更简单的模型。附录 E 保留这个论证：说明我们试过、为什么不可行，这对审稿人是有信息量的。
""")

code(r"""
for name in ["v2s_retention_bytype_outcomes", "v2s_retention_welfare"]:
    if os.path.exists(f"{TAB}/{name}.csv"):
        print(name); show(tab(name).round(4))
if os.path.exists(f"{TAB}/v2s_retention_bytype.csv"):
    rb = tab("v2s_retention_bytype")
    fe_ = rb[(rb.model == "conditional logit, author FE") & rb["var"].isin(["I_pop", "I_match", "I_self", "I_habit"])]
    print("author-FE conditional logit, group indices"); show(fe_.pivot(index="stratum", columns="var", values="coef").round(3))
    show(fe_.pivot(index="stratum", columns="var", values="z").round(1))
nc = tab("v2_nested_check")
show(nc[["lam_new_true", "lam_old_true", "market", "seed", "mean_set", "lam_new", "se_new", "lam_old", "se_old"]].round(3))
""")

md(r"""
**写作要点：**
- **这些模型都不进 Section 4 正文。** 留存的二元 logit 和作者 FE 的条件 logit 在 Section 5 或 6 用到时，用一个式子加一句"以作者的留存次数为条件，消去作者固定效应"即可。
- **福利的一阶近似（§10.4）**如果作为福利结果，需要在正文写出式子，并说明 $\bar p$ 是近似。
- **嵌套 logit 只放附录 E。** 草稿已经写了，建议保留"为什么不用"的论证，这是诚实且有信息量的。
""")

# =====================================================================================================================
md(r"""
## 11. 式子清单：正文 / 附录 / 不写

| # | 内容 | 建议位置 | 理由 |
|---|---|---|---|
| E1 | $U_{kl}=\theta^\top x_{kl}+\varepsilon_{kl}$ | 正文 4.1（行内） | 定义模型 |
| E2 | 条件 logit (1) | **正文 4.1** | 全文的核心 |
| E3 | Gumbel ⇒ logit 的积分推导 | 不写（引用） | 教科书内容 |
| E4 | $\pi_{kl}=\min\{1,c_k(d_{kl}+1)\}$ (2) | **正文 4.2** | 抽样设计是本文的方法贡献之一 |
| E5 | $c_k$ 的分段线性求解 | 附录 B | 实现细节 |
| E6 | 修正后的 logit (3)，Proposition 1 | **正文 4.2** | 正确性的核心 |
| E7 | $q(\mathcal D\mid j)$ 与比值 $\pi_l/\pi_j$ | 正文一句 + 附录 B 证明 | 让读者直观看到为什么成立 |
| E8 | 分层与均匀设计的 $\log q$ | 附录 B | 稳健性 |
| E9 | 加权对数似然 $\ell(\theta)$ | 正文 4.3（可选，行内） | 权重在 bootstrap 和作者等权中都会用到；写一次可以省掉后面的解释 |
| E10 | 梯度与 Hessian（凹性） | 附录 C；正文只写"凹的" | 为热启动提供理由 |
| E11 | FE 模型 $V=\theta^\top x+\sum_h\phi_h\mathbb 1[l=h]$ | **正文 4.5** | 质量上界的基础 |
| E12 | L2 惩罚 | 附录 D | 数值细节 |
| E13 | 聚类三明治方差 | 不写（引用 Cameron & Miller） | 标准方法 |
| E14 | 乘数 bootstrap 的权重 $w_k\xi_{a(k)}$ | 正文 4.3（行内） | 一句话即可 |
| E15 | 设计效应 $\sum_a n_a^2/N^2$ | 附录 C | 解释 SE 为何只缩小到 0.65 |
| E16 | 留出集增益的定义 | 正文 4.4（行内） | 份额的另一个口径 |
| E17 | $G(\mathcal S)$ 与 Shapley 值 (4) | **正文 4.4** | 结论的来源 |
| E18 | 粗粒度划分 $v'(\mathcal T)=G(\cup\mathcal T)$ | 正文一句 | "适合 = 质量 + 匹配"是怎么来的 |
| E19 | 质量份额的拆分 $q\,s_{FE}$ | 正文 4.5（一行） | 三档上界 |
| E20 | 噪声校正 $\mathrm{Var}(\hat\phi)-\overline{\sigma^2}$ | 附录 D | 推导 |
| E21 | SIR 抽取概率 | 附录 C | 恢复检验的细节 |
| E22 | 扣除自身的 degree $\tilde d$ | 附录 D 或 E | v2.1 稳健性 |
| E23 | 作者等权 $w_k=(N/A)/n_a$ | 正文 4.4 末尾（行内）或附录 D | 回应少数作者问题 |
| E24 | 异质性 LR 检验 | 附录 D | 稳健性 |
| E25 | 留存 logit、作者 FE 条件 logit | Section 5/6 正文（一个式子）+ 附录 E | 留存结果 |
| E26 | 留存福利 $\beta\Delta\bar p(1-\bar p)$ | 用作福利结果时写正文，否则附录 E | |
| E27 | 嵌套 logit 与 HT 包含值 | 附录 E | 说明为什么不用 |

**正文合计：** 编号公式 4–5 个（E2、E4、E6、E11、E17），其余是行内式。这和 EC 论文的常见篇幅一致。
""")

# =====================================================================================================================
md(r"""
## 12. 数字核对与草稿需要修改的地方
下面把 Section 4 草稿中写死的数字和宏与本笔记重算的值对照。
""")

code(r"""
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(f"{REPO}/ec_adoption/tables/numbers.tex").read()))
net = tab("v2_networks_recovery")
net = net[net.partition == "pop / fit / inertia"].set_index(["network", "group"]).share
chk_rows = [
    ("recSfPop", 100 * net[("SF-SIR", "popularity")]),
    ("recQfFit", 100 * net[("QF", "fit (quality + match)")]),
    ("recFullPop", 100 * net[("FULL", "popularity")]),
    ("recFullMatch", 100 * net[("FULL", "fit (quality + match)")]),
    ("recFullInertia", 100 * net[("FULL", "inertia")]),
    ("nFirst", int(ch.pair_first.sum())),
]
out = []
for k, v in chk_rows:
    out.append(dict(macro=k, in_paper=macros.get(k), recomputed=round(v, 1) if isinstance(v, float) else f"{v:,}"))
hard = [
    ("pi = 1 candidates per choice (text: 8.6)", f"{cs.certain.mean():.2f} all / {tr.certain.mean():.2f} train"),
    ("training rows (text: 35.2 million)", f"{info['rows_train'] / 1e6:.1f} million"),
    ("features (text: 26)", len(P5["feats"])),
    ("Shapley fits (text: 2^4 = 16)", f"2^{len(P5['groups'])} = {2 ** len(P5['groups'])} (v2.1)"),
    ("chosen parent with pi = 1", pct(cs.chosen_pi1.mean())),
]
for k, v in hard:
    out.append(dict(macro=k, in_paper="(hard-coded)", recomputed=v))
show(pd.DataFrame(out))
""")

md(r"""
**草稿 `4_method.tex` 需要修改的地方（请自己写作时处理）：**
1. **4.1 和 4.4：** "four groups" 改为五组（自供给、习惯）；"$2^4=16$ fits" 改为 32；FE 作为第 6 个玩家时为 64 次。
2. **4.2："8.6 candidates per choice have $\pi=1$"**，按上表统一口径。可以补一句"被选父模型中约 27% 的 $\pi=1$"。
3. **4.2 末尾：** 指向三种设计的对比（Section 5 或附录）。
4. **4.4 末尾新增"样本与权重"一段：** 主结果只用首次采纳、按选择加权，并说明理由；其他口径放在 Section 5。
5. **4.5：** 写出 FE 模型的式子，补一句比例拆分是近似（§7.4）。
6. **4.6：** 恢复检验的数字目前是四组口径，需要说明"自供给 + 习惯 = 原惯性组"，或者重跑恢复检验。
7. **Proposition 1 后：** 加一句"修正依赖 logit 的 IIA；在偏好异质时是近似，§5 按作者类型分开估计"。
""")

# =====================================================================================================================
md(r"""
## 13. EC 审稿人可能的追问与回答

| 追问 | 建议的回答（和证据所在） |
|---|---|
| 抽样修正依赖 IIA，偏好有异质性时还对吗？ | 在 logit 下精确；在混合 logit 下是近似（Guevara & Ben-Akiva 2013）。我们按作者类型分开估计（§9），各类型内部的份额都显示流行主导。三种抽样设计中 PPS 与分层结果一致，说明结论不由某种特定的候选集构成驱动。 |
| 开发者不可能考虑 34 万个模型，考虑集怎么办？ | 条件 logit 在全市场上的设定等价于"考虑集外的模型效用极低"。PPS 设计让每次选择都包含最可能被考虑的热门模型（约 27% 的被选父模型以 $\pi=1$ 入选）。考虑集本身受流行驱动，这正是我们测量的一部分：流行既影响"看到"也影响"选择"，本文不分开两者，在 Discussion 中说明。 |
| degree 与不可观测的质量相关，$\theta_{\log d}$ 是跟风吗？ | 我们不做因果解释（§1）。用枢纽 FE 给质量一个上界（§7）：即使把 FE 全部算作质量，流行仍占约一半；外部质量只能解释 FE 的约 7%。同权重副本的比较（附录）进一步把质量固定住。 |
| "似然增益的份额"是什么意思？ | 它衡量"知道这组信号后，预测真实父模型的能力提高多少"，单位是对数似然，可以直观地翻译为"真实父模型的概率提高多少倍"。它不是"多少比例的开发者是跟风者"，后者需要潜类别模型（附录，结论方向一致）。 |
| Shapley 分解会偏向方差大的特征吗？ | 恢复检验（§8）：选择只由质量和匹配生成时，分解给出 94% 的适合份额，并没有制造流行份额。 |
| 为什么只用首次采纳？少数作者上传了大部分模型。 | 首次采纳对应"作者如何挑选"；重复选择混入了状态依赖，以及作者自身对流行度的污染。三级样本、作者等权、去掉头部作者的结果都在 Section 5，所有偏离都朝"流行更主导"的方向（§9）。 |
| 为什么不用 BLP 一类的需求模型？ | 没有价格，也不是总量市场份额数据。我们观察到的是个体选择和完整的候选特征，个体层面的条件 logit 是更自然的设定。Overgoor et al. (2019) 的网络增长框架也是这种形式。 |
| 标准误为什么不随样本量按 $\sqrt{n}$ 缩小？ | 按作者聚类，有效样本量是作者数（附录 C 的设计效应）。 |
""")

# =====================================================================================================================
# PART II (2026-11-30): methods added for the kernel narrative (paper Sections 4.5-4.6 and 5-8, Appendix G)
# =====================================================================================================================
md(r"""
# 第二部分：新叙事使用的方法（论文 4.5–4.6 节与第 5–8 章）

论文改为以"流行回报曲线的形状决定市场结构"为主线后，原第 5 章（Shapley 分解的结果）移入附录 F，正文新增了连接核、闭环生长、相图和方向命题等方法。第二部分逐一给出它们的**定义、推导、实现和检验**，结构与第一部分相同：先推导，再给出数字，最后是写作要点。

| 节 | 方法 | 论文位置 | 代码 |
|---|---|---|---|
| 14 | 连接核、局部回报弹性、尺度与形状、四个函数族 | 4.5 | `v2_mech.py --part shape / kernel_full / bc_kernel` |
| 15 | 有界吸引力与稀释 | 4.5 | — |
| 16 | 回放、闭环与一步拟合的局限 | 4.6 | `v2_grow.py`、`v2_mech.py --part support` |
| 17 | 漂移恒等式、流量函数与方向命题；流量弹性的估计 | 4.6、7.2 | `v2_mech.py --part phase / bcgrow` |
| 18 | 合格解释的三条标准与机制审计；集中度量 | 4.6、5.2 | `v2_mech.py --part p2 / succ_full`、`v2_networks.metrics` |
| 19 | 相图：尺度实验 | 7.2 | `v2_grow.py --ph-task`、`--part phase` |
| 20 | 网络层面 Shapley | 附录 G.1 | `--part h5_fits / h5` |
| 21 | 平台干预与留存换算；构成回归；赢家的可预测性 | 7.3–7.4、8.1 | `--part platform_closed / novice / xi`、`p0` |
| 22 | 新方法的式子清单与审稿人追问 | — | — |
""")

md(r"""
## 14. 连接核与函数族

### 14.1 从效用到连接核
把主规格的效用拆成流行响应和其他部分：
$$V_{kl}=\underbrace{\beta\,\mathbb 1[d_{kl}>0]+\varphi(\log d_{kl})+\psi(\log(1+r_{kl}))}_{\text{流行响应 } h=(\beta,\varphi,\psi)}+\theta_o^\top x^o_{kl},$$
其中 $d$ 是累积采纳数，$r$ 是近 30 天的采纳数，$\varphi(0)=\psi(0)=0$。由条件 logit，
$$P(j\mid\mathcal M_k)\propto A(d_{kj},r_{kj})\,e^{\theta_o^\top x^o_{kj}},\qquad A(d,r)=\exp\big(\beta\mathbb 1[d>0]+\varphi(\log d)+\psi(\log(1+r))\big).$$
$A$ 就是网络增长文献中的**连接核**（Krapivsky, Redner & Leyvraz 2000）：新采纳以多大的相对权重连到一个已有 $d$ 次、近期 $r$ 次采纳的模型。主规格 $\varphi(u)=\alpha u$、$\psi(u)=\gamma u$ 给出 $A\propto d^\alpha(1+r)^\gamma$，即幂律核（优先连接）。

### 14.2 吸引力、核弹性与份额弹性

> **2026-11-30 修订：** 原文把 $e=e_d+e_r$ 解读为"$d$ 和 $r$ 同时增加 1% 时吸引力增加 $e$%"。这只在 $r$ 较大时成立。现在把两个量分开：**核弹性** $e$ 描述核在对数坐标下的斜率（引理 1 的缩放、相图都用它）；**份额弹性** $e^s$ 用于经济解释，也用于形状指数 $\rho$ 和 S 形的定义（§14.3）。论文草稿中相应的改动用蓝字和 `\revnote` 标出。

**吸引力指什么：** 本文的"吸引力"就是连接核 $A(d,r)$。由上式，其他特征 $x^o$ 相同的两个候选，被选中的几率之比等于它们的 $A$ 之比：
$$\frac{P(j\mid\mathcal M_k)}{P(l\mid\mathcal M_k)}=\frac{A(d_j,r_j)}{A(d_l,r_l)}\qquad(x^o_j=x^o_l).$$
- 所以"吸引力增加 $x$%"指：其他特征不变时，这个模型相对于**任何一个**竞争者被选中的几率提高 $x$%。
- 对它自己被选中的概率：$\partial\log P_j/\partial\log A_j=1-P_j$。一个模型在单次选择中的概率 $P_j$ 不大时，它被选中的概率也提高约 $x$%。
- 对数尺度上，$\log A$ 就是效用中由流行带来的部分，单位是 log odds。§3.3 中枢纽 FE 的"不变吸引力" $\phi_h$ 也在对数尺度上，只是不随 $d$、$r$ 变化。

**定义（核弹性与份额弹性）：**
$$e_d(d)=\varphi'(\log d),\qquad e_r(r)=\psi'(\log(1+r)),\qquad e(d,r)=e_d(d)+e_r(r)\quad\text{（核弹性）};$$
$$e^s(d,r)=e_d(d)+\frac{r}{1+r}\,e_r(r)=\frac{\partial\log A}{\partial\log d}+\frac{\partial\log A}{\partial\log r},\qquad d,r\ge1\quad\text{（份额弹性）}.$$
$e_d$ 是吸引力对 $d$ 的弹性；$e_r$ 是吸引力对 $1+r$ 的弹性（不是对 $r$），因为核里用的是 $\log(1+r)$。$e^s$ 才是吸引力对 $d$ 和 $r$ 的弹性之和，推导如下。

**推导：$d$ 和 $r$ 同时增加 1% 时，吸引力增加多少。** 对 $d>0$，$\log A=\beta+\varphi(\log d)+\psi(\log(1+r))$。全微分，并用 $d\log(1+r)=\frac{r}{1+r}\,d\log r$：
$$d\log A=e_d\,d\log d+e_r\,\frac{r}{1+r}\,d\log r.$$
令 $d\log d=d\log r=1\%$，并用 $\%\Delta A\approx d\log A$（一阶近似，$1.01^{e}-1\approx e\%$），得
$$\%\Delta A\approx\Big(e_d+e_r\,\frac{r}{1+r}\Big)\times1\%.$$
- **$r$ 较大时**，$r/(1+r)\approx1$，所以吸引力增加约 $e$%。头部（$r\ge30$）的因子 $\ge0.97$，这个近似很好。
- **$r$ 很小时（起飞区 $r<3$），$e$ 高估了这个弹性。** $r$ 是整数，因子在 $r=1$、$r=2$ 时为 $1/2$、$2/3$。全量核的精确值（`v2m_kernel_full`）：

  | 核 | 表中的 $e$（$=e_d+e_r$） | $r=1$ | $r=2$ |
  |---|---|---|---|
  | 线性 | 0.95 | 0.65 | 0.75 |
  | 分段 | 2.02 | 1.44 | 1.63 |
  | 分段 + 枢纽 FE | 1.52 | 1.07 | 1.22 |

  按份额口径，线性核不是常弹性：它的份额弹性 $\alpha+\gamma\,r/(1+r)$ 随 $r$ 上升，从起飞区的约 0.65–0.75 升到头部的约 0.95，形状与 S 形相反。
- **$r=0$ 时，"$r$ 增加 1%"没有意义。** 两个离散跳跃不在弹性里，单独称为**门槛**：从 $d=0$ 到 $d=1$ 由 $\beta$（`has_deg`）刻画，主规格中 $\beta=4.64$，几率约乘以 100 倍；从 $r=0$ 到 $r=1$ 的效用增量是 $\psi(\log2)$。所以起飞区取 $1\le r<3$（§14.3）。

**为什么考虑"$d$ 和 $r$ 同时增加 1%"：份额的含义。** 设模型 $l$ 从进入时刻 $t_0$ 起，一直得到采纳流中的固定份额 $s$。记 $N(t)$ 为截至 $t$ 的全市场累计采纳数，则
$$d_l(t)\approx s\,[N(t)-N(t_0)],\qquad r_l(t)\approx s\,[N(t)-N(t-30\text{ 天})].$$
- 比较同时进入、份额分别为 $s$ 和 $1.01s$ 的两个模型：它们的 $d$ 和 $r$ 都相差 1%，所以 $d\log A=e^s\,d\log s$，$A\propto s^{e^s}$ 局部成立：$e^s$ 是**吸引力对份额的弹性**。$r$ 较大时 $e^s\approx e$。
- 这是**同一时刻、不同份额**之间的比较，不是同一个模型随时间的变化：同一个模型的 $d$ 是累积量，$r$ 只计近 30 天，两者随时间增长的速度一般不同。
- **为什么关心这个数：** 下一次采纳落到模型 $l$ 的概率 $\propto A_l\propto s^{e^s}$。$e^s>1$ 时，份额高 1% 的模型吸引力高出不止 1%，份额差距会扩大（份额上的报酬递增）；$e^s<1$ 时，差距缩小。
- **这是平均场推理：** 它忽略了其他特征与份额的相关、动量随模型老化而衰减、重复选择等。§17 的流量弹性 $\eta$ 是在闭环中直接测得的对应量。两者不相等：线性核头部的弹性为 0.95，闭环实测 $\eta=1.08$。

**几何：** $A\propto s^{e^s}$ 局部成立；$e^s>1$ 处 $A$ 关于 $s$ 是凸的，$e^s<1$ 处是凹的。

**两个量的分工：**

| 用途 | 用哪个 | 原因 |
|---|---|---|
| 经济解释（份额上的报酬递增或递减）、形状指数 $\rho$、S 形的判定 | 份额弹性 $e^s$ | 论文的主张是关于份额的 |
| 引理 1 的缩放、相图中的 $c$ | 两者都可以 | 两者都与 $c$ 成正比，$\rho$ 不随缩放改变 |
| 头部的数值（如线性核 0.95、相图中 $0.949c$） | 两者相同 | 头部 $r\ge30$，因子 $\ge0.97$ |
| 稳健性：把动量改为 $\mathbb 1[r>0]+\log r$（§14.5） | 两者相等 | 新参数化下 $\psi'$ 就是对 $r$ 的弹性 |

### 14.3 尺度与形状（本文的定义）
- **缩放：** $c\,h=(c\beta,c\varphi,c\psi)$。$h'=c\,h$ 时称两者**同形状**，$c$ 为相对尺度；形状类 $[h]=\{c\,h:c>0\}$。
- **形状指数（2026-11-30 改为份额口径）：** 取起飞区 $R_0=\{1\le d<10,\ 1\le r<3\}$ 和头部 $R_1=\{d\ge1000,r\ge30\}$，
$$\rho(h)=\frac{\sup_{R_1}e^s}{\inf_{R_0}e^s}.$$
  起飞区排除 $r=0$：那里"增加 1%"没有定义，$r$ 从 0 到 1 的跳跃算作门槛（§14.2）。如果不排除，分段核在 $r=0$ 处的 $e^s=e_d=0.85<1$，"起飞区大于 1"就不成立；这个选择要在正文中说明。
- **S 形回报：** $R_0$ 上 $e^s>1$、$R_1$ 上 $e^s<1$。原来的"常弹性"定义删去，引理第 3 条直接对幂律表述。

**引理 1（尺度与形状分离）及推导：**
1. $(c\varphi)'=c\varphi'$，所以 $e_{ch}=c\,e_h$，$e^s_{ch}=c\,e^s_h$；$c$ 在 $\rho$ 的分子分母中约去，故 $\rho(ch)=\rho(h)$。
2. Box-Cox：$\varphi(u)=\alpha(e^{\lambda u}-1)/\lambda$，$\varphi'(u)=\alpha e^{\lambda u}=\alpha d^{\lambda}$，故 $\log e_d=\log\alpha+\lambda\log d$，$\partial\log e_d/\partial\log d=\lambda$。缩放只改变 $\alpha$，不改变 $\lambda$：$\alpha$ 是尺度，$\lambda$ 是形状。
3. $e_d$ 为常数当且仅当 $\varphi$ 线性，即幂律（核弹性为常数）。幂律的份额弹性 $e^s=\alpha+\gamma\,r/(1+r)$ 与 $d$ 无关，$\gamma\ge0$ 时随 $r$ 不减。$R_1$ 中每一点的 $r\ge30$，大于 $R_0$ 中任一点的 $r$，所以 $\sup_{R_1}e^s\ge\inf_{R_0}e^s$，$\rho\ge1$；由第 1 条，整个形状类都如此。若 $R_0$ 上 $e^s>1$，则 $R_1$ 上也 $>1$，所以幂律不可能是 S 形。（原表述"常弹性、$\rho=1$"只对核弹性成立；结论"缩放的幂律不可能是 S 形"不变。）

**这个引理在论文中的用途：** 相图（§19）把幂律核整体缩放，由第 3 条，缩放覆盖了幂律的整个形状类。因此"任何缩放的幂律都复现不了真实轨迹"等价于"幂律这个形状被拒绝"。

### 14.4 四个函数族与估计
| 函数族 | $\varphi$（$\psi$ 同理） | 弹性 | 参数 | 用途 |
|---|---|---|---|---|
| 幂律 | $\alpha\log d$ | 核弹性为常数 $\alpha$；份额弹性中动量部分为 $\gamma\,r/(1+r)$ | 1 | 主规格、基准 |
| Box-Cox | $\alpha(d^\lambda-1)/\lambda$ | $\alpha d^\lambda$ | 2 | 用一个参数刻画形状；$\lambda<0$ 有上界 |
| 分段线性 | $\log d$ 在 $d=10,100,1000$ 设节点，$\log(1+r)$ 在 $r=3,10,30,100$ 设节点 | 每段一个常数 | 4+5 | 主灵活设定 |
| 阶梯 | 11 个 degree 箱、9 个近期箱，每箱一个参数 | — | 20 | sieve：不设形式 |

**实现：**
- 分段项是 $\max(0,\log d-\log k)$ 形式的铰链函数，加在原来的 `log_deg`、`lrec30` 之后。斜率 $=$ 原系数 $+$ 之前所有铰链系数之和（`v2_mech.slopes`）。
- 所有设定都用同一个抽样修正后的条件 logit（式 corrected），其他特征保持主规格。
- **估计顺序（按小规模递增规则）：** 先在 10%、25%、50% 的作者子样本上比较（各 2 个种子），结论稳定后再在全样本上估计（`kernel_full`、`bc_full`）。

**sieve 收敛判据：** 阶梯族在观测支撑上可以逼近任意 $(\varphi,\psi)$（Chen 2007）。如果继续加细不再改变拟合和估计的形状，就说明形状已经找对；这就是"函数形式不同于遗漏变量"的可检验之处。判据只在**观测支撑上**成立，支撑之外（例如高于任何模型实际达到过的 degree）选择数据不提供信息，这一点在 §16 中变得关键。

**Box-Cox 的两种估计：**
- **一维剖面：** 一次只换一个变量的变换，另一个保持对数，网格 $\lambda\in\{-0.6,\dots,0.4\}$（`--part shape --test bc`，全样本时 `--fracs 1.0`，输出 `v2m_shape_bc_full`）。
- **联合网格：** $3\times3$ 网格 $\lambda_d\in\{-0.6,-0.4,-0.2\}$、$\lambda_r\in\{-0.4,-0.2,0\}$（`--part bc_kernel`），最优的一对用于闭环（§16 的 `K_BC`）。两种结果不同是正常的：联合估计时动量和累积采纳分担了曲率。
""")

code(r"""
KF = tab("v2m_kernel_full").set_index("model")
el = lambda r, i, j: r[f"log_deg_slope_{i}"] + r[f"lrec30_slope_{j}"]
rows = []
for m in ["K_LIN", "K_HINGE", "K_HINGE_FE"]:
    r = KF.loc[m]
    head = r.log_deg_slope_3 + max(r.lrec30_slope_3, r.lrec30_slope_4)
    # share elasticity e^s = e_d + e_r r/(1+r): take-off inf at r = 1, head sup over r >= 30 (v2_mech.elasticities)
    s0 = r.log_deg_slope_0 + min(0.5 * r.lrec30_slope_0, 2 / 3 * r.lrec30_slope_0)
    s1 = r.log_deg_slope_3 + max(30 / 31 * r.lrec30_slope_3, 0.99 * r.lrec30_slope_3, 100 / 101 * r.lrec30_slope_4, r.lrec30_slope_4)
    rows.append(dict(model=m, ll=r.ll, hold_gain=r.hold_gain, e_kernel_takeoff=el(r, 0, 0), e_kernel_head=head,
                     rho_kernel=head / el(r, 0, 0), e_share_takeoff_r1=s0,
                     e_share_takeoff_r2=r.log_deg_slope_0 + 2 / 3 * r.lrec30_slope_0, e_share_head=s1, rho=s1 / s0))
show(pd.DataFrame(rows).round(3))
BF = tab("v2m_shape_bc_full"); BF["var"] = BF.model.str.split().str[0]; BF["lam"] = BF.model.str.split("=").str[1].astype(float)
show(BF.pivot_table(index="lam", columns="var", values=["ll", "hold_gain"]).round(3))
show(tab("v2m_bc_kernel")[["lam_d", "lam_r", "ll", "hold_gain", "alpha", "gamma", "has_deg", "sup_pop_utility", "LR_vs_best"]].round(3))
""")

md(r"""
**怎么读：**
- **份额弹性（主口径）：** 分段核从起飞区的 1.44（$r=1$；$r=2$ 时 1.63）降到头部的 0.80，$\rho=0.56$，是 S 形；加枢纽 FE 后起飞区 1.07–1.22、头部 0.52，$\rho=0.49$，S 形仍在，但起飞区只是略大于 1。线性核从起飞区的 0.65–0.75 升到头部的 0.95，$\rho=1.47$，与 S 形相反。
- **核弹性（旧口径，供对照）：** 分段核起飞区 2.02、$\rho=0.40$；线性核处处 0.95、$\rho=1$。起飞区的差别全部来自因子 $r/(1+r)$。
- 一维剖面的最优是 $\lambda_d=-0.4$、$\lambda_r=-0.2$；联合网格的最优是 $(-0.2,-0.2)$。两者都为负。
- 联合网格中，凡是两个曲率都为负的组合，流行效用都有上界（`sup_pop_utility`）。

**写作要点：** 定义 4.11–4.12、引理 4.13 进正文；推导一行即可，放附录。
""")

md(r"""
### 14.5 稳健性：动量改为 $\mathbb 1[r>0]+\log r$（2026-11-30，小规模递增）

**动机：** 在 $\log(1+r)$ 下，核弹性和份额弹性在起飞区不同（§14.2）。换成与 degree 相同的惯例：
$$\psi(\cdot)=\beta_r\,\mathbb 1[r>0]+\tilde\psi(\log r),\qquad \texttt{has\_rec}=\mathbb 1[r>0],\quad \texttt{lrec}=\log\max(r,1).$$
- $\tilde\psi'(\log r)$ 就是吸引力对 $r$ 的弹性，所以 $r\ge1$ 时核弹性**等于**份额弹性，不需要因子 $r/(1+r)$。
- 从 $r=0$ 到 $r=1$ 的跳跃由 $\beta_r$ 单独刻画，与 `has_deg` 对称，也就是 §14.2 说的"门槛"。
- 分段版本的节点放在同样的计数上（$r=3,10,30,100$），只是改在 $\log r$ 上；degree 部分不变。

**设计（按小规模递增规则）：**
- **估计**（`v2_mech.py --part rpar`，`--fe` 为加枢纽 FE 的版本）：10%、25%、50% 作者子样本，各 2 个种子。每个子样本上估计 4 个设定：线性和分段，各用两种动量参数化，其他特征与五组主规格相同。报告拟合、各段斜率、两个门槛系数，以及两种口径的弹性与 $\rho$（`v2m_rpar`、`v2m_rpar_fe`）。
- **闭环**（`v2_grow.py`，网络 `R_LIN`、`R_HINGE`）：用 50% 子样本、种子 0 的系数，生长到 2024-03、2024-09 和全期，各 2 个种子；对照为同一子样本上的 `NP_LIN`、`NP_HINGE`（$\log(1+r)$）。汇总表为 `v2m_rpar_nets`（`--part rpar_nets`），全期另算流量弹性 $\eta$。
- **判断标准（事先确定）：** 如果新参数化下 (1) 分段核在各档子样本上都满足 S 形（起飞区 $e^s>1$、头部 $<1$），(2) 似然不比 $\log(1+r)$ 差，(3) 闭环中的水平、方向与 `NP_HINGE` 一致，就说明主结论不依赖动量的参数化，再申请在全样本上估计、5 个种子生长到全期。
- **结果：** 见笔记 5 §2.6。

## 15. 有界吸引力与稀释

**引理 2（有界性）：** $\lambda<0$ 时，令 $\mu=-\lambda>0$，$(d^\lambda-1)/\lambda=(1-d^{-\mu})/\mu<1/\mu$，所以 $\varphi(\log d)<\alpha/|\lambda_d|$；$\psi$ 同理。两者都为负时，
$$\bar A=\sup A\le\exp(\beta+\alpha/|\lambda_d|+\gamma/|\lambda_r|)<\infty.$$
幂律 $\alpha\log d\to\infty$，没有上界。

**命题 1（稀释）：** 设 $A\le\bar A$，用过的模型 $A\ge a>0$，其他效用 $|\theta_o^\top x^o|\le B$，$N_k$ 为用过的模型数。令 $w_m=A_m e^{\theta_o^\top x^o_m}$，则
$$P(l\mid\mathcal M_k)=\frac{w_l}{w_l+\sum_{m\ne l}w_m}\le\frac{\bar Ae^{B}}{\bar Ae^{B}+(N_k-1)ae^{-B}}=\frac{\bar Ae^{2B}}{\bar Ae^{2B}+(N_k-1)a}\xrightarrow{N_k\to\infty}0,$$
因为 $z/(z+y)$ 关于 $z$ 递增、关于 $y$ 递减。

**定位（论文的 Remark 4.15）：**
- 这是弹性降到 0 的**极限情形**，是分散的**充分条件**，不是必要条件。
- 分段核头部斜率仍为正（约 0.19），严格说没有上界，命题不覆盖它，但它在闭环中同样分散。
- 它也不说某一时点的方向，方向由 §17 的命题 3 处理。
- **数据闭环：** 联合 Box-Cox 核（有界，命题 1 精确适用）在闭环中复现了真实网络（§16 的表）。有界和无界两个弹性递减的函数族生成同样的市场，所以起作用的是"弹性递减"，而不是严格有界。

**写作要点：** 引理与命题进正文，证明进附录；数值上界很宽松，正文只用它的定性含义。
""")

md(r"""
## 16. 回放、闭环与一步拟合的局限

### 16.1 两种模拟的定义
- **状态与外生序列：** $s_k$ 是第 $k$ 次选择前 Hub 的全部状态；$e_k$ 是模型不选择的一切：下一次选择的作者、时间、模态，新进入的模型，不模拟的边。状态转移 $s_{k+1}=\Phi(s_k,j_k,e_k)$。
- **回放（开环）：** $\tilde j_k\sim P_\theta(\cdot\mid s^*_k)$，各次独立，状态取自真实历史。律 $R_\theta=\bigotimes_kP_\theta(\cdot\mid s^*_k)$。
- **闭环：** 保留真实的 $(e_k)$，从 $S_1=s^*_1$ 出发，每次抽中的父模型写回状态：$J_k\sim P_\theta(\cdot\mid S_k)$，$S_{k+1}=\Phi(S_k,J_k,e_k)$。律 $Q_\theta$。

### 16.2 闭环模拟器的实现（`scripts/v2_grow.py`）
1. 保留真实的事件序列（每条边的时间、子模型、作者、模态），只重新抽取主选择的父模型：
   - 首次采纳（估计样本）的父模型由模型抽取；
   - 同一（作者，真实父模型）对的重复选择跟随该对首次选择的模拟父模型，所以模拟的 degree 包含全部约 42 万次主选择，而不只是首次采纳；
   - 其他一切（非选择的边、量化子模型、节点属性、模型卡、基准）保持真实。
   - 随模拟状态变化的量：degree、近 30 天采纳、PPS 的 degree 直方图、作者用过的父模型和家族、作者的选择历史（规模、任务、语言）、（数据集，父模型）共用索引、两跳共用者索引（每月初按模拟的边重建）。
   - 时间按"子模型出生时间相同的组"推进：一组选择看到组前的状态，组结束后用组内的全部边更新状态。
2. 每次选择时，用**模拟的** degree 直方图解 $c_k$，按 $(d+1)$ PPS 抽候选集，所有特征（degree、近期采纳、习惯、共用等）按模拟状态重算，再按修正后的 logit 抽取。
3. **正确性检查（`--check`）：** 把模拟器放在真实路径上运行，重算出的特征必须与估计时的特征逐行一致。
4. 每个设定 3–5 个种子，种子之间随机数流不同；同一种子下各子集模型共用随机数流（用于网络层面 Shapley 的差分）。
5. 新增的网络名：`K_LIN / K_HINGE / K_HINGE_FE / K_BC`（全样本核），`PH_<LIN|HINGE>_<c>`（相图），`H5_<bits>`（网络 Shapley），`PF_*`（平台干预）。`--until YYYY-MM` 截断生长，用于小规模递增测试。

### 16.3 命题 2（一步拟合控制回放，不控制闭环）的推导
(i) 回放是独立抽取的乘积测度，KL 对乘积可加：
$$\mathrm{KL}(R_\theta\Vert R_{\theta'})=\sum_k\mathrm{KL}\big(P_\theta(\cdot\mid s^*_k)\Vert P_{\theta'}(\cdot\mid s^*_k)\big).$$
(ii) 闭环中 $S_k$ 是 $(J_1,\dots,J_{k-1})$ 和固定 $(e_k)$ 的确定函数，$Q_\theta(j_{1:K})=\prod_kP_\theta(j_k\mid S_k(j_{<k}))$。由链式法则，
$$\mathrm{KL}(Q_\theta\Vert Q_{\theta'})=\sum_k\mathbb E_{Q_\theta}\Big[\mathrm{KL}\big(P_\theta(\cdot\mid S_k)\Vert P_{\theta'}(\cdot\mid S_k)\big)\Big].$$
对数似然在真实状态上比较模型，对应的是 (i)；(ii) 中的状态由模型自己生成，似然从不检验它们。这与模仿学习中的 exposure bias（Ross 等 2011）、面板计量中真实与虚假的状态依赖（Heckman 1981）是同一个问题，论文只引用，不展开。

**推论 1：**
- 两个核在真实状态上一致时，回放同分布；只要闭环以正概率到达二者不同的状态，闭环就不同。
- 回放的期望采纳数 $=\sum_kP_\theta(l\mid s^*_k)$：任何重视 degree 与动量的模型都继承真实状态中已有的集中。所以回放只是一步校准检验。

### 16.4 支撑范围检查（推论 1 的数据证据）
比较闭环中被选父模型的 degree 与真实数据中任何候选曾达到的最大 degree（`--part support`）：线性闭环在全期有约 10% 的被选父模型超出真实最大值。那里的核是外推，选择数据无法约束。
""")

code(r"""
G = tab("v2_grow").set_index("network")
show(G.loc[["K_LIN", "K_HINGE", "K_BC", "K_HINGE_FE", "REAL"], ["top10_mean", "top10_std", "eff_parents_mean", "gini_mean",
                                                                "tail_alpha_mean", "turnover_mean", "n_parents_mean"]].round(3))
S = tab("v2m_support"); show(S[(S.horizon == "full") & (S["var"] == "log_deg")].round(4))
""")

md(r"""
## 17. 漂移恒等式、流量函数与方向命题

### 17.1 引理 3（漂移恒等式）
记 $D_k$ 为第 $k$ 次之前的首次采纳数，$n_H(k)$ 为其中落入固定集合 $H$ 的数目，存量份额 $s_H=n_H/D_k$，流量份额 $p_H(k)=P(J_k\in H\mid\mathcal F_k)$。第 $k$ 次增加一条边，以概率 $p_H$ 落入 $H$：
$$\mathbb E[s_H(k+1)\mid\mathcal F_k]=\frac{D_ks_H(k)+p_H(k)}{D_k+1}\ \Rightarrow\ \mathbb E[\Delta s_H\mid\mathcal F_k]=\frac{p_H(k)-s_H(k)}{D_k+1}.$$
头部份额下降，当且仅当流量份额低于存量份额。**测量：** 每个季度取季度初存量前 10 名，计算它们在当季首次采纳中的份额减去存量份额（`v2m_phase_traj` 的 `flow_share_stock_top10 - stock_top10_start`，论文图 8）。

### 17.2 流量函数与流量弹性（本文的定义）
若 $P(J_k=l\mid\mathcal F_k)=y_k(n_l(k))/\sum_my_k(n_m(k))$，称 $y_k$ 为**流量函数**，$\eta_k(n)=\partial\log y_k/\partial\log n$ 为**流量弹性**。它把连接核、动量、老化和其他依赖状态的特征都折算到"采纳数相同的模型平均得到多少流量"上，是一个平均场对象。

### 17.3 命题 3（方向）的推导
设 $U$ 为用过的模型，$Z$ 为未用过的模型，$g(n)=y(n)/n$，$H$ 为采纳最多的 $m$ 个模型。
$$p_H=\frac{\sum_Hy(n_l)}{\sum_Uy(n_l)+\sum_Zy(0)}\le\frac{\sum_Hn_lg(n_l)}{\sum_Un_lg(n_l)},\qquad s_H=\frac{\sum_Hn_l}{\sum_Un_l}.$$
右式 $\le s_H$ 等价于 $\bar g_H\le\bar g_U$，其中 $\bar g_A$ 是 $A$ 上以 $n$ 为权的 $g$ 的均值。
- (i) $g$ 非增（$\eta\le1$）：$H$ 中每个计数都不小于 $U\setminus H$ 中的计数，所以 $\max_Hg\le\min_{U\setminus H}g$，从而 $\bar g_H\le\bar g_{U\setminus H}$；$\bar g_U$ 是二者的加权平均，故 $\bar g_H\le\bar g_U$，即 $p_H\le s_H$。再由引理 3，头部份额在期望上不上升。$Z$ 有流量，或 $g$ 严格递减且计数不全相等时，严格下降。
- (ii) $g$ 非减（$\eta\ge1$）且 $y(0)=0$：第一个不等式取等号，同理得 $p_H\ge s_H$。

**含义：** 方向由一个数决定：流量对存量的弹性，以 1 为界。命题不给出连接核到 $\eta$ 的映射，因为流量叠加了所有依赖状态的力量；线性核本身在头部的弹性是 0.95，而在闭环中实测的流量弹性是 1.08。它告诉我们应当测什么。

### 17.4 流量弹性的估计（`flow_elasticity`，`--part bcgrow`）
对每个网络（真实网络、18 个相图闭环、Box-Cox 闭环），从 2024Q1 起，对存量至少 5 的模型做 Poisson 回归：
$$\mathbb E[\text{flow}_{lq}]=\exp(a_q+\eta\log\text{stock}_{lq}),$$
$\text{flow}_{lq}$ 是模型 $l$ 在季度 $q$ 的首次采纳数，$\text{stock}_{lq}$ 是季度前的首次采纳数，$a_q$ 是季度固定效应，HC1 标准误。季度固定效应吸收了每季度的总量（即分母 $\sum_my$）。
- **为什么用 Poisson：** 流量有大量 0，取对数不可行；Poisson 伪极大似然对计数一致，且系数直接是弹性。
- **检验：** $1-\hat\eta$ 的符号是否预测同期 top-10 份额的变化方向。
""")

code(r"""
E = tab("v2m_eta")
show(E.groupby(["kernel", "c"], dropna=False).agg(eta=("eta", "mean"), sd=("eta", "std"), se=("se", "mean"), n=("n", "mean")).round(3))
X = tab("v2m_eta_trend")
print("sign agreement:", int(((X.eta < 1) == (X.trend < 0)).sum()), "/", len(X), "  corr:", round(np.corrcoef(X.eta, X.trend)[0, 1], 3))
show(X[(X.eta < 1) != (X.trend < 0)].round(3))
# toy check of Proposition 3: random counts, y = n^eta
rng = np.random.default_rng(0)
n = np.sort(rng.pareto(1.2, 5000) * 10 + 1)[::-1].round()
for eta in (0.8, 1.0, 1.2):
    y = n ** eta
    print(f"eta = {eta}: flow share of top 10 = {y[:10].sum() / y.sum():.3f}, stock share = {n[:10].sum() / n.sum():.3f}")
""")

md(r"""
**怎么读：**
- 真实网络 $\hat\eta=0.82$，分段核和 Box-Cox 闭环约 0.89，线性闭环约 1.08。
- 20 个网络中有 17 个方向与 $1-\hat\eta$ 的符号一致，相关系数 0.93。例外都是 $c\le0.85$ 的近乎均匀的市场，top-10 的变化不超过 0.025。
- 玩具例子验证了命题 3：$\eta<1$ 时头部流量份额低于存量份额，$\eta=1$ 时相等，$\eta>1$ 时更高。

**写作要点：** 定义 4.22 和命题 4.23 进正文，证明进附录；$\hat\eta$ 的估计式在 7.2 节写成一句话，附录可以给回归细节。
""")

md(r"""
## 18. 合格解释的三条标准、机制审计与集中度量

### 18.1 三条标准（定义 4.24）
设 $\theta_0$ 是基准模型（线性核），$\mathcal M'$ 是修改后的设定（加一个特征，或换一个函数族）。$\mathcal M'$ 是闭环差距的**合格解释**，当且仅当：
- **C1：** 由式 (loglik) 从选择估计，且在作者子样本之间稳定；
- **C2：** 不降低留出集增益 $\Delta_h$；
- **C3：** 闭环在集中的水平和时间路径上都比 $\theta_0$ 更接近真实。

C1、C2 排除了对着网络校准、或用更差的选择拟合换取网络拟合的解释。由推论 1，这种交换之所以可能，正是因为闭环在选择数据从未检验过的状态上评价模型。

### 18.2 机制审计的做法（论文表 3）
每个候选机制按同一流程：构造一个特征 → 加进主模型重估（先 10/25/50% 子样本，再全样本）→ 记录系数、LR、留出集 → 写进模拟器的状态更新 → 闭环生长。

| 机制 | 特征 | 代码 |
|---|---|---|
| 被同类新版本取代 | `superseded`、`log_newer`（同一上传者、同模态、同根状态、同规模档、更晚发布的模型数） | `--part p2 / succ_full`，`SUCC_*` |
| 机构生态继承 | `org_eco` = log(1 + 同一根机构其他模型的已有采纳) | `--part p2` |
| 去掉动量 | 重新估计不含 `lrec30` 的流行组 | `v2_explore` refit，`SF_NOMOM` |
| 持久的枢纽溢价 | 500 个事前枢纽的 FE | `EST_FE`、`K_HINGE_FE` |
| 需求匹配、自供给 | 网络层面 Shapley（§20） | `H5_*` |
| 回报曲线的形状 | 分段核、Box-Cox 核 | `K_HINGE`、`K_BC` |

### 18.3 集中度量（`v2_networks.metrics`）
对截至某一日期的首次采纳，$\pi_l$ 为父模型 $l$ 的份额：
- **top-10 份额** $=$ 最大的 10 个 $\pi_l$ 之和；
- **有效父模型数** $=\exp(-\sum_l\pi_l\log\pi_l)$；
- **Gini**：在至少有一次采纳的父模型上计算；
- **尾指数**：采纳数 $\ge10$ 的部分的 Hill 估计；
- **季度更替率** $=$ 相邻季度 $1-|\mathcal T_q\cap\mathcal T_{q+1}|/10$ 的均值，$\mathcal T_q$ 是季度内采纳最多的 10 个父模型。
""")

md(r"""
## 19. 相图：尺度实验

**设计：**
- 对线性核与分段核，把流行响应的全部系数（`has_deg`、`log_deg`、`lrec30` 和分段项）乘以 $c$，其他系数不变：`PH_<LIN|HINGE>_<c>`。
- $c\in\{0.70,0.85,0.95,1.00,1.05,1.10,1.20,1.35,1.50\}$；线性核在头部的弹性约为 $0.949c$（核弹性与份额弹性在头部相同），在 $c\approx1.05$ 时等于 1。
- **小规模递增：** 先截止到 2024-03 和 2024-09、每档 2 个种子；规律稳定后，全期 3 个种子（54 次生长）。
- **记录：** 终点的集中度量；季度累积 top-10 轨迹；不同种子间的不可预测性 $U$ 与 top-10 重合度；头部流量与存量（§17）。

**为什么这是对"形状"的检验：** 由引理 1，缩放保持形状指数不变，所以对幂律缩放覆盖了它的整个形状类。如果某个 $c$ 能复现真实轨迹，差距就只是"大小"问题；没有任何 $c$ 能复现，就说明是形状问题。

**三个结论（论文 7.2 节）：**
1. 两种核的集中水平都对尺度高度敏感（在 0.85–1.20 之间，对 $c$ 的弹性约为 4–5），线性核在弹性 $=1$ 处没有拐点；
2. 分段核在每个尺度都随时间分散，同一尺度下总比线性核分散得更快；
3. 幂律的形状类中没有成员能同时匹配真实的水平和方向。
""")

code(r"""
PH = tab("v2m_phase")
show(PH[PH.until == "full"][["kernel", "c", "top10", "top10_sd", "eff_parents", "gini", "tail_alpha", "turnover", "top10_lastq"]].round(3))
""")

md(r"""
## 20. 网络层面 Shapley（本文的新构造，附录 G.1）

**定义：** 玩家与似然博弈相同（五组）。对子集 $\mathcal S$，取其子集拟合 $\hat\theta_{\mathcal S}$（流行组含分段项），在闭环中生长网络 $\mathcal N_{\mathcal S}$；对集中度量 $m$，
$$G^{\rm net}_m(\mathcal S)=\mathbb E[m(\mathcal N_{\mathcal S})]-\mathbb E[m(\mathcal N_\emptyset)],$$
$\mathcal N_\emptyset$ 是均匀连接。对 $G^{\rm net}_m$ 计算 Shapley 值，份额 $=\phi_g/G^{\rm net}_m(\mathcal G)$。

**与似然博弈的区别：**
- 不保证单调，一个组可以使市场分散，份额可以为负；
- 期望用种子均值估计；32 个子集模型在同一种子下共用随机数流，所以**逐个种子**计算份额，再报告种子间的均值和标准差（共同随机数让差分的噪声小得多）。

**度量：** $m=-\log(\text{有效父模型数})$ 为主，top-10 份额为辅。

**结果的用途：** 回答"需求匹配是否放大集中"。分段设定下，匹配对集中的份额（有效父模型口径 2.8% ± 1.3%）低于它的选择份额 5.1%，所以不放大集中。
""")

code(r"""
show(tab("v2m_h5_shapley").query("until == 'full' and metric in ['conc', 'top10']").round(4))
""")

md(r"""
## 21. 平台干预、构成回归与赢家的可预测性

### 21.1 平台干预（论文定义 8.1）
以分段核为基准、$\delta=0.5$：
- **匹配权重 ×2：** $\theta_{\rm match}\to2\theta_{\rm match}$；
- **冷启动曝光：** $V+\delta\mathbb 1[d<10,\ \text{发布}<90\text{ 天}]$；
- **压低头部：** $V-\delta\mathbb 1[d\ge1000]$；
- **展示计数封顶：** 流行响应在 $(\min(d,100),\min(r,30))$ 处取值。

每个变体与**同种子**的基准比较（同一随机数流，路径不同），5 个种子，报告变化的均值与种子间 SD。

**留存换算：**
$$\Delta\text{留存}=\beta_{\rm ret}\cdot\Delta\bar I^{\rm m}\cdot\bar p(1-\bar p),$$
$\bar I^{\rm m}$ 是被选父模型的需求匹配指数均值；$\beta_{\rm ret}$ 是个人作者"是否再次发布"的作者 FE logit 中匹配指数的系数（0.221，SE 0.027），$\bar p=0.283$ 是平均留存率；$p(1-p)$ 把对数几率的变化换成概率的变化。这是在平均点上的一阶近似。

### 21.2 构成回归（新手比例与集中）
以"模态 × 季度"和"模态 × 月"为格子，只用首次采纳，保留选择数 $\ge30$ 的格子：
$$Y_{mq}=b\cdot\text{新手比例}_{mq}+c\log n_{mq}+\mu_m+\tau_q+\varepsilon_{mq},$$
$Y$ 为被选父模型的无偏 HHI $\sum_lc_l(c_l-1)/(n(n-1))$、最热门父模型的份额、每次选择的不同父模型数；按格子大小加权，HC1 标准误。新手 = 模型数少于 10 的个人作者。它是格子层面的相关，区分不了"同一曲线、不同需求"与"不同曲线"，个体层面的按类型曲线是主要证据。

### 21.3 赢家的可预测性
- **重演历史：** 同一事件序列、不同种子视为不同"世界"。指标：与真实 top-10 的重合比例；世界之间 top-10 的平均两两重合；不可预测性 $U=\overline{\mathrm{Var}_{\rm worlds}(\text{份额}_l)}$（Salganik 等 2006）。
- **枢纽溢价 ξ 的持久性：** 在训练期前后两半分别估计枢纽 FE，取两半中都被选 $\ge5$ 次的枢纽，计算相关系数并做噪声校正：$r_{\rm corr}=r/\sqrt{\text{rel}_1\text{rel}_2}$，$\text{rel}=1-\overline{se^2}/\mathrm{Var}(\hat\phi)$（解析标准误）。
""")

code(r"""
show(tab("v2m_platform_closed").round(4))
show(tab("v2m_novice").round(4))
show(tab("v2m_rerun").set_index("network").loc[["K_LIN", "K_HINGE", "K_HINGE_FE"], ["overlap_real_top10", "overlap_between_worlds", "unpredictability_U"]])
show(tab("v2m_xi").round(3))
""")

md(r"""
## 22. 新方法的式子清单与审稿人追问

| 编号 | 式子 | 位置 | 说明 |
|---|---|---|---|
| N1 | 效用拆成流行响应 $h$ 与其他部分；连接核 $A(d,r)$ | 正文 4.5 | 引出全文的研究对象 |
| N2 | 核弹性 $e=e_d+e_r$ 与份额弹性 $e^s=e_d+e_r\,r/(1+r)$ | 正文 4.5 | 定义（2026-11-30 拆分） |
| N3 | 尺度、形状类、形状指数 $\rho$（份额口径，$R_0$ 排除 $r=0$）、S 形 | 正文 4.5 | 定义 |
| N4 | 引理 1（尺度与形状分离） | 正文，证明附录 | 支撑相图结论 3 |
| N5 | 引理 2、命题 1（有界与稀释） | 正文，证明附录 | 极限情形 |
| N6 | 回放与闭环的定义 | 正文 4.6 | — |
| N7 | 命题 2 与推论 1（KL 分解） | 正文，证明附录 | 解释"回放看不出问题" |
| N8 | 引理 3（漂移恒等式） | 正文 | 一行推导 |
| N9 | 流量函数、命题 3（方向） | 正文，证明附录 | 方向的定理 |
| N10 | 合格解释的三条标准 | 正文 | 方法论 |
| N11 | 集中度量 | 正文段落 | — |
| N12 | $\hat\eta$ 的 Poisson 回归 | 7.2 节一句话 | 检验命题 3 |
| N13 | 网络层面博弈 $G^{\rm net}_m$ | 附录 G.1 | 新构造 |
| N14 | 干预定义、留存换算 | 正文 8.1 | — |

| 追问 | 回答 |
|---|---|
| 换函数形式是不是调参？ | 形状完全由选择估计（sieve 收敛、Box-Cox 剖面），网络只做外部验证（§14、§18）。 |
| 是不是流行系数的大小估错了？ | 相图：缩放覆盖幂律的整个形状类，没有成员能复现真实轨迹（§14.3、§19）。 |
| 分段核没有上界，命题 1 适用吗？ | 不适用，它是极限情形；有界的 Box-Cox 核与分段核生成同样的市场，方向由命题 3 与 $\hat\eta$ 检验（§15、§17）。 |
| 命题 3 的平均场假设太强？ | 它的条件是直接测出来的；20 个网络中 17 个方向与预测一致，相关 0.93（§17.4）。 |
| 闭环模拟器可信吗？ | 在真实路径上逐行复现估计特征（§16.2）；全样本核的闭环同时匹配水平、形状和时间方向。 |
| 这不就是老化？ | 控制年龄的分段形式和"被取代"后，饱和更强（论文 6.3 节）。 |
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "/home/caroyf/myproject/ACMEC/notebooks/note3_method.ipynb")
print("cells:", len(cells))
