"""Builds notebooks/note5_narrative.ipynb (unexecuted). Executed afterwards by nbconvert in a Slurm job.

2026-11-30: rewritten to follow the paper's new structure (Sections 5-8, Appendices F-G): the shape of the
popularity response sets the direction of concentration, the scale only its level. Figures are drawn by the same
functions as the paper (scripts/paper_figures_kernel.py); methods are documented in note3 Part II (sections 14-22)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================================
md(r"""
# 笔记 5：新叙事下的全部结果

这份笔记按论文现在的结构（Overleaf，第 5–8 章与附录 F、G）整理全部结果：每一节给出做法、结果表或图、怎么读，以及在论文中的位置。方法的定义与推导在笔记 3 第二部分（第 14–22 节）。

## 0.1 主张
> 开发者选择基础模型时几乎只看流行，但流行的回报是 **S 形**的：最初的少数采纳者让一个模型"起飞"，此后再多的采纳几乎不再增加吸引力。回报曲线的**形状**决定市场随时间集中还是分散，回报的**尺度**只决定集中的水平。文献默认的对数线性设定（幂律核）无论怎样缩放都复现不了真实轨迹；弹性递减的回报曲线（分段核、有界的 Box-Cox 核）不经重新校准就复现了真实的水平与方向。方向由一个可测的数决定：头部的流量弹性是否小于 1。

## 0.2 叙事的两次修订
1. **从"流行占 92%"到"回报曲线的形状"（11-26 至 11-28）：** 原叙事只是描述性分解。闭环模拟暴露出一个谜题：同一份数据估计的模型在闭环中越长越集中，真实市场却越长越分散。逐一排除之后，唯一的合格解释是函数形式。
2. **从"临界点"到"形状决定方向"（11-29）：** 相图显示线性核在弹性 $=1$ 处没有拐点，"把市场放在临界点上"的说法被放弃。
3. **补上方向的定理（11-30）：** 方向命题（流量弹性 $\le1$ 则头部份额下降），并在 20 个网络上用 $\hat\eta$ 检验；有界的 Box-Cox 核闭环让命题 1 在数据上闭合。
4. **弹性口径修正（11-30）：** 原来的"弹性" $e=e_d+e_r$ 是对 $d$ 和 $1+r$ 的弹性，"$d$ 和 $r$ 同时增加 1%"对应的是份额弹性 $e^s=e_d+e_r\,r/(1+r)$（笔记 3 §14.2）。形状指数和 S 形的判定改用 $e^s$，起飞区排除 $r=0$。分段核仍是 S 形，但数值更温和：起飞区 2.02 变为 1.44–1.63，$\rho$ 0.40 变为 0.56。线性核不再是"处处 0.95"，而是从 0.65 升到 0.95（$\rho=1.47$），形状与 S 形相反。方向结论用的是实测的 $\eta$，不受影响。另做了动量参数化 $\mathbb 1[r>0]+\log r$ 的稳健性检验（§2.6）。

## 0.3 口径
- **样本：** 首次采纳（plan A），(d+1) PPS 候选集，五组特征；训练期 117,509 次，留出最后 10%。
- **闭环：** 真实事件序列，主选择的父模型重新抽取，所有特征按模拟状态重算；全样本核各 5 个种子，相图 3 个种子。
- **代码与表：** `scripts/v2_mech.py`、`scripts/v2_grow.py`；表在 `results/tables/v2/v2m_*`；论文的数字、表、图由 `scripts/paper_tables.py`、`paper_figures.py` 生成。
- **重跑：** `sbatch slurm/nb.sbatch notebooks/note5_narrative.ipynb`。
""")

code(r"""
import os, sys, warnings
os.environ.setdefault("ACMEC_DATA_ROOT", "/net/spaces/jevans/klab/caroyf/data/ACMEC")
sys.path.insert(0, "/home/caroyf/myproject/ACMEC/src"); sys.path.insert(0, "/home/caroyf/myproject/ACMEC/scripts")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
warnings.filterwarnings("ignore")
TAB = "/net/spaces/jevans/klab/caroyf/data/ACMEC/results/tables/v2"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 8,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
show = display
tab = lambda name: pd.read_csv(f"{TAB}/{name}.csv")
import paper_figures_kernel as PFK  # the paper's own figure functions
fig = lambda f: f(lambda F, name, outs: (display(F), plt.close(F)), None)
""")

# =====================================================================================================================
md(r"""
## 0.5 新正文：三个世界（2026-12-01 导师定稿）
**叙事：** 正文只保留离散选择与随机效用的模型定义；主体是三个世界的闭环对比；用一小节说明为什么用分段函数；然后是结论。本笔记第 1–8 节的内容移入附录。

**三个世界**（分段核 K_HINGE 的全模型系数，其他组置零，即"偏好不变、只忽略其他信号"）：
- **一，只按流行**（`W_POP`）：流行组，含分段项；
- **二，全部特征**（`PF_BASE`，即已验证的分段核闭环）；
- **三，只按适合，保留门槛**（`W_FIT`）：质量 + 匹配，保留 `has_deg`、可见度项和缺失指示，去掉采纳数、动量、品牌、共用、再分发、自供给和习惯；
- **附录：三的放大版**（`W_FITX`）：质量与匹配的权重乘以 $k$，使在被用过的候选中，适合信号在候选集内的区分力与全模型总效用相当（`--part fit_scale`）。

代码：`v2_grow.py`（`W_*`）、`v2_mech.py --part worlds`；表为 `v2m_worlds`（逐种子）和 `v2m_worlds_traj`（季度轨迹）。规模：小规模递增，截止 2024-03、2024-09、全期，各 2 个种子；世界二全期为已有的 5 个种子。
""")

code(r"""
W = tab("v2m_worlds")
cols = ["top10", "eff_parents", "gini", "n_parents", "org_top10", "share_young90", "chosen_match", "d_retention_pp", "eta"]
show(W.groupby(["until", "network"])[cols].mean().round(3))
show(W[W.network != "REAL"].groupby(["until", "network"]).top10.agg(["min", "max", "size"]).round(3))
""")

md(r"""
**怎么读（小规模，三个截止点一致）：**

| 指标（全期） | 真实 | 一：只按流行 | 二：全部特征 | 三：只按适合 |
|---|---|---|---|---|
| top-10 份额（2024-03 / 2024-09 / 全期） | 0.326 / 0.284 / 0.219 | 0.351 / 0.340 / 0.260 | 0.287 / 0.249 / 0.233 | 0.004 / 0.002 / 0.001 |
| 有效父模型 | 837 | 580 | 761 | 45,241 |
| 机构层面 top-10 | 0.59 | 0.49 | 0.48 | 0.20 |
| 发布 90 天内模型的份额 | 0.27 | 0.13 | 0.15 | 0.31 |
| 被选模型的匹配指数 | — | 0.49 | **0.78** | 0.74 |
| 留存变化（相对世界二） | — | −1.30 pp | 0 | −0.20 pp |
| 流量弹性 $\eta$ | 0.82 | 0.90 | 0.89 | 0.54 |

1. **集中度：一 > 二 ≫ 三。** 只按流行时市场更集中，但仍随时间分散（$\eta<1$）。
2. **适合程度最高的是"全部特征"，不是"只按适合"。** 世界三的匹配指数（0.74）略低于世界二（0.78）；只按流行最低（0.49），换算成留存约少 1.3 个百分点。
3. **世界三接近在被用过的模型中随机选：** 匹配信号在候选之间差别很小（平均约 8 个候选并列最好），去掉流行后几万个可见模型效用相近，随机项主导。流行在真实市场中起到"从同样适合的模型中挑出一个"的协调作用。
4. **新模型的机会：** 世界三最多，世界一最少。

**附录：适合权重放大版 `W_FITX`（小规模，三个截止点一致）。** 放大倍数 $k=7.18$：在被用过的候选中，全模型总效用在候选集内的平均标准差为 2.75，质量 + 匹配指数为 0.38（`v2m_fit_scale`）。按中位数算的倍数是 18，因为许多候选集内适合信号几乎没有变化；主口径用均值。

| 指标（全期） | 二：全部特征 | 三：只按适合 | 三 x：适合 ×7.18 |
|---|---|---|---|
| top-10 份额（2024-03 / 2024-09 / 全期） | 0.287 / 0.249 / 0.233 | 0.004 / 0.002 / 0.001 | 0.010 / 0.009 / 0.007 |
| 有效父模型 | 761 | 45,241 | 41,772 |
| 被选模型的匹配指数 | 0.78 | 0.74 | **0.99** |
| 留存变化（相对世界二） | 0 | −0.20 pp | **+0.92 pp**（2024-03、2024-09 为 +1.21、+1.01） |
| 发布 90 天内模型的份额 | 0.15 | 0.31 | 0.30 |

- **即使适合信号的区分力放大到与全模型相当，市场仍然高度分散**（top-10 0.007），但选择的适合程度明显提高，换算成留存约多 0.9 个百分点。
- **由此得到三个世界的完整对照：**
  - 流行带来集中，并起到协调作用：在全模型中，流行帮助开发者在大量同样适合的候选中挑出一个；
  - 只有当开发者对适合足够敏感时，按适合选择才会提高匹配程度；而那样的市场会非常分散；
  - 真实市场（世界二）介于两者之间。
- **注意：**
  - $\eta$ 在两个适合世界里不可靠（1.30、0.54）：市场接近均匀，存量至少为 5 的模型很少；
  - 留存换算是线性近似，世界三 x 的匹配指数已超出世界二的范围，这个数字只作方向性解读；
  - $k$ 的定义（均值或中位数）会影响程度，附录要并列报告两种口径。

**写法（方案 C）：** 正文照实报告世界三（"去掉流行，市场退化为随机分散，适合也不会变好"）；附录报告放大版 `W_FITX`，回答"如果开发者对适合足够敏感"。世界一的全量（补 3 个种子）尚未批准。
""")

code(r"""
fig(PFK.fig_worlds)
fig(PFK.fig_worlds_bars)
""")

md(r"""
## 0.6 福利与流行权重（三个世界之后的衔接，2026-12-01，小规模）
**设计：** 流行权重 $c$ 只作用于社会信号，即采纳数、动量、分段项、品牌、共用和再分发。门槛与可见度项、自供给、习惯保持不变；适合（质量 + 匹配）乘以 $f\in\{0.5,1,2,4,k\}$。$c\in\{0,\dots,1.5\}$，$(c,f)=(1,1)$ 就是世界二。另有质量上界版本：在含枢纽 FE 的模型上做同样的扫描，把 FE 当作质量保持不变。截止 2024-03、2024-09 和全期，各 2 个种子（`v2m_popweight*`）。

**福利（主口径）：** 闭环所选父模型的**真实**表现。对每个父模型，计算真实数据中的两个指标，并做经验贝叶斯收缩；被选中的恰好是真实父模型时用留一法（`--part parent_outcomes`）：
- 留存：选用它的作者下一次是否仍用它；
- 子模型表现：它的子模型 180 天内被再微调的次数，取 log(1+·)。

**只在有真实记录的父模型上计算**，并同时报告覆盖率。基于指数的换算（真实数据的系数 × 模拟中的指数）放附录对照：模拟中的流行与真实质量无关，用真实数据的系数去换算，会把偶然流行也算成福利。
""")

code(r"""
fig(PFK.fig_popweight_curves)
fig(PFK.fig_popweight_frontier)
fig(PFK.fig_popweight_surface)
fig(PFK.fig_popweight_bytype)
fig(PFK.fig_child_outcome)
PWt = tab("v2m_popweight"); PWt = PWt[PWt.until == "full"]
show(PWt.groupby(["fit_scale", "c"])[["top10", "eff_parents", "share_young90", "cover_stay", "d_stay_real_pp",
                                       "d_child_real_pct", "d_retention_pp"]].mean().round(3))
show(tab("v2m_popweight_summary"))
""")

md(r"""
**怎么读（小规模，三个截止点一致）：**
1. **c 增大时，生态指标单调变化：** 有效父模型从约 4.6 万降到约 70，新模型份额从 0.31 降到 0.06，top-10 份额从 0.001 升到约 0.6。适合权重 f 只在 c 为 0.5–1 时让市场更集中（$f=k$ 时，$c=1$ 的 top-10 为 0.46）。
2. **两个开发者福利方向相反：** c 越大，被选父模型的真实留存越高（$f=1$ 时 $c=1.5$ 比世界二高 6.7 个百分点），但子模型的后续表现越差（−0.9%）。流行的模型更常被继续使用，它们的子模型却更难再被采用。
3. **没有内部最优：**
   - 只看留存，最优 c 在网格上端；只看子模型表现，最优 c 在下端；只要 $\omega>0$，社会福利的最优 c 就是 0，因为多样性的变化（对数尺度上约 4）远大于福利的变化。
   - 所以"最优流行权重"取决于选哪个结果、给多样性多大权重，数据本身给不出唯一答案。论文应报告前沿与权衡，而不是一个最优值。
4. **覆盖率的限制：** c ≤ 0.75 时，有真实记录的被选父模型不到 10%（真实网络为 90%）。那一段的福利实际上测不出来，图中的覆盖率面板要一起报告。
5. **真实网络在留存上胜过所有模拟世界**（比世界二高 8.4 个百分点），子模型表现与世界二相当（+0.19%）。原因是闭环选错了"谁"：头部的身份没有复现。
6. **质量上界（枢纽 FE）：** 覆盖率更高，留存随 c 上升得更多（$c=1.5$ 时 +10 个百分点），但子模型表现同样下降。FE 把真实的头部模型钉住了，所以选中的都是现实中被继续使用的那些。
7. **按作者类型：** 三类作者的留存都随 c 上升，新手最明显（$c=1.5$ 时约 +9 个百分点）。注意模拟中所有作者的偏好相同，类型差别只来自选择情境不同。
8. **子模型表现的回归：** 加作者 FE 后，匹配系数约为 0，流行系数约 +0.003；不加作者 FE 时匹配为正、流行为负。三档子样本一致。

**附录口径的循环性：** 基于指数的留存换算随 c 单调上升，原因正是流行指数的系数为正。这印证了它会把偶然流行算成福利。

**全量：** 尚未运行，需要批准。全期 5 个种子，覆盖 35 个网络，约 105 次补跑，每次约 7 分钟。
""")

md(r"""
## 0.7 回放版开发者福利（2026-12-01，小规模）
**为什么改用回放：** 闭环会选错"谁"：真实网络在同一把尺子下比世界二高 8.4 个百分点，比各个权重之间的差别还大；而且 c 小时，被选父模型大多没有真实记录。回放让每次选择都站在真实状态上，只改变权重，所以不会出现身份漂移。
- **开发者福利用回放计算：** 在真实候选集上，按 c、f 重新计算选择概率，用候选模型的真实表现（经验贝叶斯收缩，真实父模型用留一法）做概率加权，只在有真实记录的候选上计算；同时报告这些候选所占的概率质量。
- **生态指标仍然用闭环：** 两者合成一张前沿图。
- **代码与表：** `v2_mech.py --part replay_welfare` → `v2m_replay_welfare`、`v2m_replay_welfare_bytype`；10%、25%、50% 作者子样本，各 2 个种子。
""")

code(r"""
fig(PFK.fig_replay_curves)
fig(PFK.fig_replay_frontier)
RW = tab("v2m_replay_welfare")
for m in ["d_stay_pp", "d_child_pct", "mass_stay"]:
    print(m); show(RW.pivot_table(index="fit_scale", columns=["frac", "c"], values=m).round(2))
BT = tab("v2m_replay_welfare_bytype"); BT = BT[BT.frac == BT.frac.max()]
show(BT.pivot_table(index=["group", "fit_scale"], columns="c", values="d_stay_pp").round(2))
""")

md(r"""
**怎么读（三档子样本几乎完全一致，差别不到 0.3 个百分点）：**

| c | 0 | 0.5 | 0.75 | 1（世界二） | 1.25 | 1.5 |
|---|---|---|---|---|---|---|
| 留存（百分点，f = 1） | −8.0 | −5.0 | −2.3 | 0 | +1.6 | +2.5 |
| 子模型表现（%，f = 1） | +0.66 | +0.45 | +0.23 | 0 | −0.18 | −0.31 |
| 有真实记录的候选的概率质量 | 0.28 | 0.51 | 0.72 | 0.87 | 0.95 | 0.98 |
| 闭环的有效父模型数 | 45,806 | 24,541 | 8,128 | 839 | 141 | 68 |

1. **没有身份漂移，权衡依然成立：** 流行权重越高，选中的父模型被继续使用得越多，但子模型的下游表现越差、生态多样性越低。两个开发者福利各自都是单调的，没有内部最优。
2. **适合权重几乎不影响福利：** f 从 0.5 到 k，留存只变化 0.1–0.2 个百分点，子模型表现反而略降。这与子模型表现的回归一致：加作者 FE 后，匹配的系数约为 0。在这两个结果指标上，"更看重适合"并不带来更好的结果。
3. **真实选择的位置：** 留存比世界二高 2.0 个百分点，相当于 c 在 1.25 到 1.5 之间；子模型表现低 0.7%，比任何模拟的权重都低。真实开发者选的是"常被继续用、但子模型少被再采用"的父模型。
4. **按作者类型：** 新手对 c 最敏感（c = 0 时 −12 个百分点，c = 1.5 时 +3.5 个百分点），有经验的个人最不敏感（−3.2 到 +1.3）。
5. **质量上界（枢纽 FE）：** 形状相同，水平平移。
6. **覆盖率比闭环好得多：** c = 1 时为 0.87，c = 0 时仍有 0.28；闭环在 c = 0 时只有 0.03。

**对叙事的含义：** "最优流行权重"取决于把哪个结果当作福利，以及多样性值多少。论文可以给出这条前沿：沿着它移动，每提高 1 个百分点的留存，要付出多少子模型表现和多样性。比如从 c = 1 提高到 1.25，留存 +1.6 个百分点，子模型表现 −0.18%，有效父模型从 839 降到 141。

**两个结果指标本身的局限：**
- 留存里混有习惯，热门父模型天然更常被沿用；
- 子模型表现可能反映"挤占"：热门父模型的子模型太多，彼此竞争；
- 两者都是相关，不是因果。
""")

md(r"""
## 1. 谜题：流行主导每一次选择，市场却越长越分散（论文第 5 章）

**事实一：** 在 Shapley 分解中，流行占对数似然增益的 91.6%（95% CI 91.1–91.9），需求匹配 5.2%，通用质量几乎为零（附录 F）。

**事实二：** 真实网络的累积 top-10 份额在 2023Q2 达到 0.53 的峰值，此后一路下降：2024Q1 为 0.326，期末 2025Q3 为 0.219。

**事实三：** 同一份选择估计的主规格（幂律核），回放时复现真实水平，闭环时过度集中并在 2024 年继续上升。
""")

code(r"""
fig(PFK.fig_puzzle)
G = tab("v2_grow").set_index("network"); C = tab("v2s_conc_P5").set_index("model")
T1 = pd.DataFrame({
    "replay, popularity only": C.loc["pop", ["top10", "eff_parents", "gini"]].values,
    "replay, full linear": C.loc["full (no FE)", ["top10", "eff_parents", "gini"]].values,
    "closed loop, popularity only": G.loc["SF", ["top10_mean", "eff_parents_mean", "gini_mean"]].values,
    "closed loop, full linear": G.loc["K_LIN", ["top10_mean", "eff_parents_mean", "gini_mean"]].values,
    "real": G.loc["REAL", ["top10_mean", "eff_parents_mean", "gini_mean"]].values}, index=["top10", "eff_parents", "gini"]).T
show(T1.round(3))
""")

md(r"""
**怎么读：**
- 回放把状态取自现实，任何重视 degree 的模型都继承真实集中（top-10：0.212–0.225，真实 0.219）。由命题 2 与推论 1，回放和似然一样只在真实状态上评价模型，看不出问题。
- 闭环中模型自己生成状态：top-10 约 0.39，有效父模型 509（真实 837），尾部更薄（2.08 对 1.66）。
- 闭环把约 10% 的被选父模型推到真实数据中从未出现过的 degree 上，那里的核是外推。

### 1.1 已知机制的审计（论文 5.1 节，表 3）
""")

code(r"""
SU = tab("v2m_succ_full").set_index("model").loc["SUCC_FULL"]
RF = tab("v2x_refit").set_index("variant")
K = tab("v2m_kernel_full").set_index("model")
H5 = tab("v2m_h5_shapley"); H5 = H5[(H5.until == "full") & (H5.metric == "conc")].set_index("group")
BF = tab("v2m_brake_fit")
audit = pd.DataFrame([
    dict(mechanism="succession", C1="yes", C2="yes", C3="no", evidence=f"LR {SU.LR:,.0f}; closed-loop top-10 {G.loc['SUCC_FULL', 'top10_mean']:.3f}"),
    dict(mechanism="organizational ecosystem", C1="no", C2="-", C3="-", evidence=f"coef {BF[(BF.frac == 0.5) & (BF.model == 'org_eco')].b_org_eco.mean():.3f} alone, {BF[(BF.frac == 0.5) & (BF.model == 'both')].b_org_eco.mean():.3f} with succession"),
    dict(mechanism="drop momentum", C1="yes", C2="no", C3="yes", evidence=f"dLL {RF.loc['no momentum (refit)', 'll'] - RF.loc['SF full (refit)', 'll']:,.0f}; top-10 {G.loc['SF_NOMOM', 'top10_mean']:.3f}"),
    dict(mechanism="hub premium (FE)", C1="yes", C2="yes", C3="partly", evidence=f"top-10 {G.loc['EST_FE', 'top10_mean']:.3f}, eff {G.loc['EST_FE', 'eff_parents_mean']:,.0f}"),
    dict(mechanism="demand match / self-supply", C1="yes", C2="yes", C3="no", evidence=f"concentration shares {100 * H5.loc['demand match', 'share']:.1f}% / {100 * H5.loc['self-supply', 'share']:.1f}%"),
    dict(mechanism="shape of the response (hinge)", C1="yes", C2="yes", C3="yes", evidence=f"dLL +{K.loc['K_HINGE', 'll'] - K.loc['K_LIN', 'll']:,.0f}; top-10 {G.loc['K_HINGE', 'top10_mean']:.3f}"),
])
show(audit)
""")

md(r"""
**怎么读：**
- **被取代：** 选择中真实存在，留出集也改善，但闭环中把注意力引向同一批在位者的新版本，加剧集中。
- **机构生态：** 符号不稳定，没有通过 C1。
- **去掉动量：** 闭环接近真实，但选择拟合大幅变差，是"用更差的选择拟合换网络拟合"，被 C1、C2 排除。
- **枢纽 FE：** 改善赢家身份，不改善集中水平。
- **匹配与自供给：** 不是刹车，匹配对集中的贡献低于它的选择份额。
- **只有回报曲线的形状三条全过。**
""")

# =====================================================================================================================
md(r"""
## 2. 流行的回报曲线（论文第 6 章）

### 2.1 S 形：sieve 收敛（6.1 节）
""")

code(r"""
fig(PFK.fig_kernel)
N = tab("v2m_shape_np")
show(N.groupby(["model", "frac"])[["LR_vs_first", "hold_gain", "k"]].mean().round(3))
KT = K.loc[["K_LIN", "K_HINGE", "K_HINGE_FE"], ["k", "ll", "hold_gain"] + [f"log_deg_slope_{i}" for i in range(4)] + [f"lrec30_slope_{i}" for i in range(5)]]
KT["e_kernel_takeoff"] = KT.log_deg_slope_0 + KT.lrec30_slope_0
KT["e_kernel_head"] = KT.log_deg_slope_3 + KT[["lrec30_slope_3", "lrec30_slope_4"]].max(axis=1)
KT["rho_kernel"] = KT.e_kernel_head / KT.e_kernel_takeoff
# share elasticity e^s = e_d + e_r r/(1+r) (main measure since 2026-11-30): take-off inf at r = 1, head sup over r >= 30
KT["e_share_takeoff"] = KT.log_deg_slope_0 + np.minimum(0.5 * KT.lrec30_slope_0, 2 / 3 * KT.lrec30_slope_0)
KT["e_share_head"] = KT.log_deg_slope_3 + np.maximum.reduce([30 / 31 * KT.lrec30_slope_3, 0.99 * KT.lrec30_slope_3,
                                                             100 / 101 * KT.lrec30_slope_4, KT.lrec30_slope_4])
KT["rho"] = KT.e_share_head / KT.e_share_takeoff
show(KT.round(3).T)
""")

md(r"""
**怎么读：**
- 细分阶梯不设任何形式，分段核与它几乎重合；在子样本上，阶梯相对分段已不再改善拟合，满足 sieve 收敛判据。
- **全样本：** 分段核比幂律高 8,709 个对数似然单位（多 7 个参数），留出集增益从 6.625 提高到 6.664。
- **形状（份额弹性，主口径）：** 分段核 degree 弹性从 0.85（$d<10$）降到 0.13（100–1000）；份额弹性从起飞区的 1.44（$r=1$；$r=2$ 时 1.63）降到头部最多 0.80，$\rho=0.56$，属于 S 形回报。加枢纽 FE 后为 1.07 → 0.52，$\rho=0.49$。线性核的份额弹性从 0.65 升到 0.95，$\rho=1.47$，形状与 S 形相反。
- **旧口径（核弹性，对照）：** 分段核 2.02 → 0.81、$\rho=0.40$；线性核处处 0.95、$\rho=1$。两种口径只在起飞区不同，差别来自因子 $r/(1+r)$。
- **枢纽 FE 下：** degree 在 10 以上的斜率约为 0，同一枢纽内部更多的采纳不再增加吸引力。

### 2.2 曲率拒绝优先连接：Box-Cox（6.2 节，附录 G）
""")

code(r"""
fig(PFK.fig_boxcox)
BCF = tab("v2m_shape_bc_full"); BCF["var"] = BCF.model.str.split().str[0]; BCF["lam"] = BCF.model.str.split("=").str[1].astype(float)
for v, g in BCF.groupby("var"):
    g = g.set_index("lam")
    print(f"{v}: argmax ll {g.ll.idxmax()}, argmax holdout {g.hold_gain.idxmax()}, ll(best) - ll(lambda=0) = {g.ll.max() - g.ll.loc[0.0]:,.0f}")
show(tab("v2m_bc_kernel")[["lam_d", "lam_r", "ll", "hold_gain", "alpha", "gamma", "has_deg", "sup_pop_utility", "LR_vs_best"]].round(3))
""")

md(r"""
**怎么读：**
- **一维剖面（全样本）：** $\lambda_d=-0.4$、$\lambda_r=-0.2$，与 10%、25%、50% 子样本的最优相同。$\lambda=0$（幂律）比最优差 7,650（degree）和 6,319（动量）个对数似然单位。
- **联合网格：** 最优为 $(-0.2,-0.2)$，流行效用的上界为 13.9。拟合介于两者之间：比幂律高 7,934，比分段核低 775，留出集 6.648。
- 两个曲率都为负：在 Box-Cox 族内吸引力有上界，是命题 1 精确适用的极限情形。

**扩展网格（2026-12-01，小规模；新叙事中放附录）：** 原联合网格的 $\lambda_d$ 最优 $-0.2$ 落在网格边界上。扩展为 $\lambda_d\in\{-0.6,\dots,0.1\}$、$\lambda_r\in\{-0.4,-0.2,-0.1,0\}$，在 10%、25%、50% 子样本上各 2 个种子重估（`v2_mech.py --part bc_ext` → `v2m_bc_ext`）：
- **样本内：** 联合最优为 $(-0.4,-0.1)$（25%、50% 的四个子样本一致；10% 的一个种子为 $(-0.2,-0.1)$），不在边界上；$\lambda_d=0$ 比最优差 1,900–8,400。degree 的曲率为负，得到确认。原来 $-0.2$ 卡在边界上，是因为 $\lambda_r$ 网格缺少 $-0.1$。
- **留出集：** 最优为 $(-0.2, 0)$，动量曲率落在网格上界 0，样本外更接近对数形式（无上界）；但各组合的留出集差异不超过约 0.1 nats。
- **结论：** "degree 回报递减"在样本内外都成立；"吸引力有上界"只在样本内成立。附录只写"degree 曲率为负"，不再把"有界"当作结论。不再做全样本扩展网格（2026-12-01 决定）。

### 2.3 不是排名，不是老化或被取代（6.3 节）
""")

code(r"""
R = tab("v2m_shape_rank"); CF = tab("v2m_shape_conf")
show(R[R.frac == 0.5].groupby("model")[["LR_vs_first", "hold_gain", "log_deg_slope_2", "log_deg_slope_3", "b_log_rank"]].mean().round(3))
show(CF[CF.frac == 0.5].groupby("model")[["LR_vs_first", "hold_gain", "log_deg_slope_1", "log_deg_slope_2", "log_deg_slope_3"]].mean().round(3))
""")

md(r"""
**怎么读：**
- 加入模态内排名和前 10、前 100 的指示变量后，似然只小幅改善，留出集不变；头部斜率约 0.30，仍只有起飞值的三分之一。
- 加入年龄的分段形式和被取代特征后，100–1000 的斜率从 0.12 降到约 0，饱和更强。

### 2.4 谁在饱和：按作者类型（6.4 节）
""")

code(r"""
fig(PFK.fig_typekernel)
TY = tab("v2m_shape_type")
show(TY[TY.frac == 0.5].groupby("model")[[f"log_deg_slope_{i}" for i in range(4)] + ["lrec30_slope_0", "lrec30_slope_4"]].mean().round(2))
""")

md(r"""
**怎么读：**
- 有经验的个人和机构在 10–100 个采纳者之后几乎不再响应累积采纳（100–1000 段斜率为 −0.15 和 −0.08）；新手个人在头部仍有正斜率（0.44 和 0.26）。
- 这与信息瀑布的预测相反，符合私人信息精度不同的社会学习。由此得到构成预测（第 3.4 节）。

### 2.5 头部：枢纽自身的溢价（6.5 节）
d≥3000 的区间只有 17 个不同的父模型（占选择的 11.7%），横截面无法识别头部形状。加入 500 个枢纽 FE 后，同一枢纽内部 degree 在 10 以上的斜率约为 0（10–100 段 0.01，100–1000 段 −0.16，1000–3000 段 0.02），近期动量在头部约 0.30。
""")

code(r"""
show(tab("v2m_top_desc"))
TP = tab("v2m_top"); show(TP[TP.frac == 0.5].groupby("model")[[c for c in TP.columns if "slope" in c]].mean().round(3))
""")

md(r"""
### 2.6 稳健性：动量改为 $\mathbb 1[r>0]+\log r$（2026-11-30，小规模递增）
**为什么做：** 在 $\log(1+r)$ 下，核弹性只在头部等于份额弹性，在起飞区高估了它（笔记 3 §14.2）。改用与 degree 相同的惯例：`has_rec` $=\mathbb 1[r>0]$，`lrec` $=\log\max(r,1)$，分段节点仍放在 $r=3,10,30,100$。这样 $r\ge1$ 时核弹性**等于**份额弹性，$r$ 从 0 到 1 的跳跃由 `has_rec` 单独刻画（门槛）。方法与判断标准见笔记 3 §14.5。

**规模：** 估计用 10%、25%、50% 作者子样本，各 2 个种子；闭环用 50% 子样本、种子 0 的系数，生长到 2024-03、2024-09 和全期，各 2 个种子。对照组 `NP_*` 是同一子样本上的 $\log(1+r)$ 拟合。代码：`v2_mech.py --part rpar [--fe]`、`--part rpar_nets`，`v2_grow.py` 中的网络 `R_LIN`、`R_HINGE`。
""")

code(r"""
cols = ["ll", "hold_gain", "dll_vs_log1p", "deg_slope_0", "deg_slope_3", "rec_slope_0", "rec_slope_3", "b_has_rec",
        "jump_r0_r1", "e_kernel_takeoff", "e_share_takeoff", "e_share_head", "rho_share"]
for name in ["v2m_rpar", "v2m_rpar_fe"]:
    D = tab(name)
    print(name, "(mean over 2 seeds)")
    show(D.groupby(["model", "frac"])[cols].mean().round(3))
RN = tab("v2m_rpar_nets")
show(RN.groupby(["until", "network"])[["top10", "eff_parents", "gini", "tail_alpha", "turnover", "eta"]].mean().round(3))
show(RN[RN.network != "REAL"].groupby(["until", "network"]).top10.agg(["min", "max"]).round(3))
""")

md(r"""
**怎么读（估计，各档稳定）：**

| 设定 | 对数似然（相对 $\log(1+r)$，50%） | 起飞区 $e^s$ | 头部 $e^s$ | $\rho$ |
|---|---|---|---|---|
| 线性，$\log(1+r)$ | — | 0.64–0.65 | 0.93–0.95 | 1.44–1.48 |
| 线性，$\mathbb 1[r>0]+\log r$ | +2,403 | 0.83（处处） | 0.83 | 1 |
| 分段，$\log(1+r)$ | — | 1.43–1.48 | 0.75–0.80 | 0.51–0.56 |
| 分段，$\mathbb 1[r>0]+\log r$ | +54（多 1 个参数） | **1.30–1.32** | 0.75–0.80 | **0.57–0.62** |
| 分段 + 枢纽 FE，$\log(1+r)$ | — | 1.07–1.13 | 0.46–0.51 | 0.41–0.48 |
| 分段 + 枢纽 FE，$\mathbb 1[r>0]+\log r$ | +45 | **0.92–0.95** | 0.47–0.51 | 0.49–0.56 |

（表中区间是 10%、25%、50% 三档子样本上的两种子均值。）

- **主结论不依赖参数化：** 分段核在新参数化下仍是 S 形，各档都满足起飞区 $e^s>1$、头部 $<1$，似然略好。数值比份额口径下的 $\log(1+r)$ 更温和，起飞区约 1.3、$\rho\approx0.6$。新参数化下 $r=1$ 到 3 的斜率只有约 0.42，原来 $\log(1+r)$ 第一段的大斜率（约 1.15）大部分其实是 $r=0\to1$ 的门槛（`has_rec` 约 1.1，几率约乘以 3）。
- **线性核：** 新参数化下拟合好得多（+2,403），因为门槛被单独估计了。份额弹性变成处处 0.83：幂律在 $r$ 上真正是常弹性，$\rho=1$，仍然不是 S 形。
- **需要注意：加入枢纽 FE 后，新参数化下起飞区弹性低于 1**（0.92–0.95，三档一致）。递减仍然成立（$\rho\approx0.5$），但"起飞阶段报酬递增"在 FE 下不成立：在同一枢纽内部，起飞期的回报约等于比例回报，自我强化主要来自两个门槛（`has_deg`、`has_rec`）。对论文的影响是：方向结论依赖的是"弹性递减"（$\rho<1$）和实测的 $\eta$，不受影响；"起飞区 $e^s>1$"只在不含 FE 的分段核上稳健，正文应写成"起飞区的高回报主要来自首次被采纳和首次进入近期热度这两个门槛"，而不是"弹性大于 1"。

**怎么读（闭环，50% 子样本系数，两种子均值）：**

| 截止 | 真实 | 分段 $\log(1+r)$ | 分段 $\mathbb 1[r>0]+\log r$ | 线性 $\log(1+r)$ | 线性 $\mathbb 1[r>0]+\log r$ |
|---|---|---|---|---|---|
| 2024-03 top-10 | 0.326 | 0.317 | 0.311 | 0.272 | 0.300 |
| 2024-09 top-10 | 0.284 | 0.291 | 0.313 | 0.320 | 0.374 |
| 全期 top-10 | 0.219 | 0.225 | 0.246（种子 0.29、0.20） | 0.315 | 0.332 |
| 全期有效父模型 | 837 | 738 | 703 | 730 | 583 |
| 全期流量弹性 $\eta$ | 0.82 | 0.91 | 0.91 | 1.08 | 1.04 |

- **分段核：** 两种参数化的终点水平、Gini（0.86）、尾指数（1.76）和 $\eta$（0.91，小于 1）都相同，都在 2024-09 之后分散。新参数化开始分散得稍晚：2024-09 时为 0.313，真实为 0.284。
- **线性核：** 新参数化下仍随时间集中（0.30 → 0.37 → 0.33，$\eta>1$）。"幂律复现不了真实轨迹"对参数化稳健。
- **按事先确定的三条标准：** 分段核的 S 形各档成立、似然不变差、闭环与 `NP_HINGE` 一致，三条都满足。例外是 FE 版本起飞区 $<1$，这条不属于事先标准，但会改变正文的一句话（见上）。

""")

md(r"""
### 2.7 全量（2026-11-30 批准后运行）
全部 117,509 次训练首次采纳上的估计（`v2m_rpar_full`、`v2m_rpar_fe_full`）；闭环 `K_RLIN`、`K_RHINGE` 用全样本系数，各 5 个种子，生长到全期，与 `K_LIN`、`K_HINGE` 对照（`v2m_rpar_full_nets`；季度轨迹在 `v2m_rpar_full_traj`）。
""")

code(r"""
cols = ["ll", "hold_gain", "dll_vs_log1p", "deg_slope_0", "deg_slope_3", "rec_slope_0", "rec_slope_3", "b_has_deg",
        "b_has_rec", "jump_r0_r1", "e_kernel_takeoff", "e_share_takeoff", "e_share_head", "rho_share"]
for name in ["v2m_rpar_full", "v2m_rpar_fe_full"]:
    print(name); show(tab(name).set_index("model")[cols].round(3).T)
FN = tab("v2m_rpar_full_nets")
show(FN.groupby("network")[["top10", "eff_parents", "gini", "tail_alpha", "turnover", "eta"]].agg(["mean", "std"]).round(3))
TJ = tab("v2m_rpar_full_traj").groupby(["quarter", "net"]).top10.mean().unstack()
show(TJ.loc[[q for q in TJ.index if q >= "2023Q4"]].round(3))
""")

md(r"""
**怎么读（估计）：**

| 设定（全样本） | 对数似然（相对 $\log(1+r)$） | 留出集增益 | 起飞区 $e^s$ | 头部 $e^s$ | $\rho$ | 门槛 `has_rec` |
|---|---|---|---|---|---|---|
| 线性，$\log(1+r)$ | — | 6.625 | 0.65 | 0.95 | 1.47 | — |
| 线性，$\mathbb 1[r>0]+\log r$ | +4,890 | 6.650 | 0.84 | 0.84 | 1.00 | 1.55 |
| 分段，$\log(1+r)$ | — | 6.664 | 1.44 | 0.80 | 0.56 | — |
| 分段，$\mathbb 1[r>0]+\log r$ | +123 | 6.666 | **1.29** | 0.80 | **0.62** | 1.10 |
| 分段 + FE，$\log(1+r)$ | — | 6.685 | 1.07 | 0.52 | 0.49 | — |
| 分段 + FE，$\mathbb 1[r>0]+\log r$ | +101 | 6.687 | **0.91** | 0.52 | 0.57 | 0.88 |

- 与小规模各档一致。分段核在新参数化下仍是 S 形，似然和留出集都略好。
- **FE 下起飞区弹性低于 1 在全量中得到确认**（0.91）。同一枢纽内部，起飞期的回报接近比例回报，自我强化来自 `has_deg`（3.0，几率约乘以 20）和 `has_rec`（0.88，几率约乘以 2.4）这两个门槛。

**怎么读（闭环，5 个种子）：**

| 指标 | 真实 | 线性 $\log(1+r)$ | 线性 $\mathbb 1[r>0]+\log r$ | 分段 $\log(1+r)$ | 分段 $\mathbb 1[r>0]+\log r$ |
|---|---|---|---|---|---|
| 全期 top-10（SD） | 0.219 | 0.395（0.049） | 0.276（0.020） | 0.233（0.055） | **0.215**（0.034） |
| 有效父模型 | 837 | 509 | 756 | 761 | **773** |
| Gini | 0.854 | 0.833 | 0.840 | 0.860 | 0.860 |
| 尾指数 | 1.66 | 2.08 | 1.91 | 1.75 | 1.76 |
| 流量弹性 $\eta$ | 0.82 | 1.07 | 1.06 | 0.89 | 0.89 |
| top-10 变化，2024Q1 → 期末 | −0.107 | +0.060 | +0.031 | −0.094 | **−0.098** |

- **分段核：** 新参数化下闭环复现真实网络，水平（0.215 对 0.219）和方向（−0.098 对 −0.107）都比原参数化更接近，$\eta$ 不变。
- **线性核：新发现。** 改参数化后，线性核的过度集中大幅减小：top-10 从 0.395 降到 0.276，有效父模型从 509 增加到 756。也就是说，原来谜题中线性核的过度集中有一部分来自动量的函数形式：$\log(1+r)$ 把 $r=0\to1$ 的门槛和后面的斜率捆在一起。但线性核仍然复现不了真实网络：2024 年间集中仍在上升（0.245 → 0.301，2025Q1 大量新模型进入后才回落），$\eta=1.06>1$，尾部偏薄（1.91 对 1.66）。
- **对叙事的含义：**
  1. "幂律复现不了真实轨迹"对动量参数化稳健，依据是方向和 $\eta$，而不只是水平。
  2. 谜题中"线性核 0.395 对真实 0.219"这个差距的大小，部分取决于动量的参数化。正文引用这个数字时应注明参数化，并在附录报告 0.276。
  3. 起飞期的自我强化主要来自门槛，而不是大于 1 的弹性：FE 下起飞区弹性为 0.91，不含 FE 的新参数化下为 1.29。正文中"take-off is strongly self-reinforcing"应改写为"门槛加递减"，ρ<1 和 $\eta<1$ 是方向结论的依据。

**建议的写法：**
- 主规格保持 $\log(1+r)$，以免全文的数字都要重估；
- 附录新增一张表（参数化 × 线性/分段/FE），并在第 6.1 节加一段；
- 第 5 章谜题中引用线性核 0.395 时加脚注，说明换成 $\mathbb 1[r>0]+\log r$ 后为 0.276，但方向不变。
""")

# =====================================================================================================================
md(r"""
## 3. 从回报曲线到市场结构（论文第 7 章）

### 3.1 闭环验证（7.1 节）
""")

code(r"""
show(G.loc[["K_LIN", "K_HINGE", "K_BC", "K_HINGE_FE", "REAL"], ["top10_mean", "top10_std", "eff_parents_mean", "gini_mean", "tail_alpha_mean", "turnover_mean", "n_parents_mean", "n_seeds"]].round(3))
""")

md(r"""
**怎么读：**
- 分段核在不参照任何网络结果的情况下复现了真实网络：top-10 0.233，有效父模型 761，Gini 0.860，尾指数 1.75，更替率 0.49。满足 C1–C3。
- **有界的 Box-Cox 核同样复现：** top-10 0.203、有效父模型 761、Gini 0.860、尾指数 1.72，从 2024Q1 到期末下降 0.087（真实下降 0.107）。一个有界、一个无界的弹性递减函数族生成同样的市场；常弹性的幂律则不行。
- 枢纽 FE 把真实的超级枢纽钉在头部（top-10 0.30），改善的是赢家身份与尾部，不是集中水平。

### 3.2 相图：形状决定方向，尺度决定水平（7.2 节）
""")

code(r"""
fig(PFK.fig_phase)
fig(PFK.fig_phase_sum)
PH = tab("v2m_phase")
P = PH[PH.kernel != "REAL"].pivot_table(index=["kernel", "c"], columns="until", values="top10")
P["change 2024-09 -> end"] = P["full"] - P["2024-09"]
show(P.round(3))
show(PH[PH.kernel == "REAL"][["until", "top10", "eff_parents", "gini", "tail_alpha"]].round(3))
""")

md(r"""
**怎么读：**
- **结论 1：** 两种核的终点水平都随 $c$ 平滑而陡峭地上升（在 0.85–1.20 之间，对 $c$ 的弹性约为 4–5）；线性核在弹性 $=1$（$c\approx1.05$）处没有拐点。单一时点的集中水平不能用来检验模型。
- **结论 2：** 分段核在每个尺度、每个时间窗口都分散或持平；线性核在 $c=0.85$–1.05 随时间集中，只有 $c\ge1.10$、头部已接近饱和（水平为真实的 2.3 倍以上）时才在后期下降。同一尺度下，分段核总是分散得更快。
- **结论 3：** 幂律的形状类中没有成员同时匹配水平和方向。要匹配有效父模型数需要 $c\approx0.98$，此时 top-10 约 0.34、尾指数约 2.1、份额仍在上升。
- **局限：** 所有设定都低估 2023 年的集中（真实 0.35–0.53，模型约 0.14–0.28）。

### 3.3 理论与数据：漂移与流量弹性（7.2 节）
""")

code(r"""
fig(PFK.fig_flowstock)
fig(PFK.fig_eta)
E = tab("v2m_eta")
show(E.groupby(["kernel", "c"], dropna=False).agg(eta=("eta", "mean"), sd=("eta", "std"), se=("se", "mean")).round(3))
X = tab("v2m_eta_trend")
print("sign of 1 - eta predicts the direction in", int(((X.eta < 1) == (X.trend < 0)).sum()), "of", len(X), "networks; corr =", round(np.corrcoef(X.eta, X.trend)[0, 1], 3))
""")

md(r"""
**怎么读：**
- **漂移（引理 3）：** 从 2024Q1 起共 7 个季度，季度初前 10 名的流量份额减存量份额，在真实网络和分段核闭环中 7/7 为负，线性核闭环中只有 1/7 为负（2025Q1 大量新模型进入那一季）。
- **方向命题（命题 3）：** 真实网络 $\hat\eta=0.82$（SE 0.04），分段核与 Box-Cox 闭环约 0.89，线性闭环约 1.08。20 个网络中 17 个的方向与 $1-\hat\eta$ 的符号一致，相关系数 0.93；例外是 $c\le0.85$ 的近乎均匀市场，变化不超过 0.025。
- **未解决的部分：** 连接核到 $\eta$ 的映射没有解析式。线性核本身在头部的弹性 0.95 与闭环中的流量弹性 1.08 不同：流量还叠加了动量、重复选择、老化和其他依赖状态的特征。论文把这一点写进了局限。

### 3.4 构成：新手越多，集中越高（7.3 节）
""")

code(r"""
show(tab("v2m_novice").round(4))
""")

md(r"""
**怎么读：** 新手比例提高 1 个标准差（约 0.17–0.18），HHI 增加约 0.10，超过其均值 0.076；最热门父模型的份额也上升；每次选择的不同父模型数略增，新手同时追逐头部又分散在长尾。这是格子层面的相关，按类型的个体曲线（2.4 节）是主要证据。

### 3.5 赢家：结构可预测，身份只有部分可预测（7.4 节）
""")

code(r"""
show(tab("v2m_rerun").set_index("network").loc[["K_LIN", "K_HINGE", "K_HINGE_FE", "SF", "EST_FE"], ["overlap_real_top10", "overlap_between_worlds", "unpredictability_U", "U_top100"]])
show(tab("v2m_xi").round(3))
""")

md(r"""
**怎么读：**
- 线性核从不把真实的 top-10 放进自己的 top-10（0%），各种子之间的 top-10 重合 9%。
- 分段核降低了不可预测性 $U$，但只恢复 14% 的真实赢家。
- 加入枢纽 FE 后恢复 70%，种子间重合 75%。这部分有循环性，因为枢纽按真实 degree 选出。
- 枢纽溢价中等程度持久：前后两半分别估计的 FE，噪声校正后的相关约 0.62。
- **分工：** 回报曲线决定市场结构，少数模型的持久溢价决定谁在头部。
""")

# =====================================================================================================================
md(r"""
## 4. 平台干预（论文第 8 章）
""")

code(r"""
show(tab("v2m_platform_closed").round(4))
""")

md(r"""
**怎么读：**
- **匹配权重 ×2：** 留存提高 0.55 个百分点（SD 0.10），集中的变化在种子噪声之内。按需求推荐能留住开发者而不加剧集中，并且这是闭环中的长期结论。
- **冷启动曝光、压低头部：** 有效父模型分别增加约 55% 和 42%，留存不变。前者作用在弹性最高的起飞区，效果更大也更不稳定；后者小而稳定。5 个种子区分不开两者的杠杆。
- **展示计数封顶：** top-10 降到 0.07，远低于真实。这是远离数据范围的外推，只作讨论。
- **结论：** 分散市场与留住开发者是两个独立的杠杆。
""")

# =====================================================================================================================
md(r"""
## 5. 附录结果

### 5.1 网络层面 Shapley（附录 G.1）
""")

code(r"""
show(tab("v2m_h5_shapley").query("until == 'full' and metric in ['conc', 'top10']").round(4))
import itertools, math
d = tab("v2m_h5_nets"); d["bits"] = d.bits.astype(str).str.zfill(5); d = d[(d.until == "full") & (d.net != "REAL")].copy(); d["conc"] = -np.log(d.eff)
G5 = ["pop", "qual", "match", "self", "habit"]
def shap(v):
    out = {}
    for i, g in enumerate(G5):
        s = 0.0
        for k in range(5):
            for S in itertools.combinations([j for j in range(5) if j != i], k):
                b = ["0"] * 5
                for j in S: b[j] = "1"
                b0 = "".join(b); b[i] = "1"
                s += math.factorial(k) * math.factorial(4 - k) / math.factorial(5) * (v["".join(b)] - v[b0])
        out[g] = s
    return out
for m in ("conc", "top10"):
    rows = []
    for _, x in d.groupby("seed"):
        v = x.set_index("bits")[m]; sh = shap(v); tot = v["11111"] - v["00000"]
        rows.append({g: sh[g] / tot for g in G5})
    print(m); show(pd.DataFrame(rows).agg(["mean", "std"]).round(3))
""")

md(r"""
**怎么读：** 匹配对集中的份额，按有效父模型口径为 2.8% ± 1.3%，低于它的选择份额 5.1%；按 top-10 口径为 8.8% ± 5.8%，与选择份额区分不开。"匹配放大集中"不成立。线性设定下 top-10 口径约为选择份额的 2 倍，这一结果经不起换成灵活的核。

### 5.2 被取代与机构生态、支撑范围、相图小规模阶段（附录 G.2–G.5）
""")

code(r"""
show(tab("v2m_succ_full").round(4))
S = tab("v2m_support"); show(S[(S["var"] == "log_deg")][["horizon", "network", "chosen_p99", "chosen_max", "chosen_above_real_max", "chosen_above_real_p99"]].round(4))
""")

md(r"""
- **被取代：** `log_newer` 系数 −0.19，LR 5,699；在闭环中 top-10 升到 0.43。
- **支撑范围：** 全期线性闭环中 9.8% 的被选父模型超出真实最大 degree，12.5% 超出真实 99 分位；动量保持在真实范围内。
- **相图小规模阶段：** 截止 2024-03 与 2024-09、2 个种子，结论 1–3 在两个截止点都成立（见 3.2 节的表）。

### 5.3 选择的构成（附录 F，原第 5 章）
结论全部保留，作为谜题的事实一：
- 流行 91.6%，需求匹配 5.2%，自供给约 2.9%，习惯约 0.3%，通用质量约 0.006%；
- 流行不是隐藏的质量：FE 上界、外部质量、同权重副本；
- 累积优势只占约四分之一；
- 匹配份额小不是假象（一个问题加三个质疑）；
- 按作者类型，以及各种样本下的稳健性。
""")

# =====================================================================================================================
md(r"""
## 6. 理论与数据的闭环

| 理论结果（论文第 4 章） | 数据证据 | 状态 |
|---|---|---|
| 引理 1：尺度与形状分离，幂律缩放后仍是幂律 | 相图结论 3：任何缩放的幂律都复现不了真实轨迹 | 闭环 |
| 引理 2、命题 1：有界吸引力导致稀释（极限情形） | 全样本 Box-Cox $\lambda<0$；有界的 Box-Cox 核闭环复现真实网络 | 闭环 |
| 命题 2、推论 1：一步拟合控制回放，不控制闭环 | 回放复现真实、闭环过度集中；约 10% 的被选父模型超出数据支撑 | 闭环 |
| 引理 3：漂移恒等式 | 头部流量减存量：真实与分段核 7/7 为负，线性核 1/7 | 闭环 |
| 命题 3：流量弹性 $\le1$ 则头部份额下降 | 20 个网络中 17 个方向与 $1-\hat\eta$ 一致，相关 0.93；真实 $\hat\eta=0.82$ | 闭环 |
| 定义：合格解释的三条标准 | 机制审计：只有形状三条全过 | 闭环（方法） |
| 连接核 → 流量弹性的映射 | 线性核头部 0.95 对闭环实测 1.08 | **未解析**，写入局限 |

## 7. 局限与待做
1. **早期市场：** 所有设定都低估 2023 年的集中，归于枢纽溢价 ξ。
2. **赢家身份有循环性：** 枢纽 FE 按真实 degree 选出。
3. **平台干预：** 封顶是外推；冷启动与压低头部的杠杆差异未被区分开。
4. **种子数：** 闭环为 3–5 个种子。
5. **从核到 $\eta$ 的映射没有解析式：** 命题 3 的条件是测出来的，不是推导出来的。
6. **写作：** 标题、摘要、引言、第 2–3 章仍需与新叙事对齐；留存模型需在附录中补一段说明；新增的参考文献需要逐条核对。
7. **动量参数化（§2.6–2.7）：** 小规模与全量都已完成。待做：草稿中加附录表、第 6.1 节一段、第 5 章脚注，并改写"起飞期自我强化"一句；FE 版本的闭环（需先改代码保存 FE 系数，并先做小规模测试）。

## 8. 论文结构（当前 Overleaf）
1. 引言（待写）；2. 相关文献（待改）；3. 数据；
4. 模型与估计：4.1–4.4 选择模型、抽样、估计、Shapley 定义；4.5 连接核与函数族；4.6 一步拟合与闭环（引理 3、命题 3）；
5. 谜题与机制审计；6. 回报曲线；7. 市场结构（闭环验证、相图、漂移与 $\hat\eta$、构成、赢家）；8. 平台含义与讨论；9. 结论；
- 附录 A–E（原有）、F（选择的构成，原第 5 章）、G（机制与闭环细节）、证明。

## 9. 审稿人可能的追问
| 追问 | 回答 |
|---|---|
| 换函数形式是不是调参？ | 形状完全由选择估计（sieve 收敛、Box-Cox 剖面），网络只做外部验证。 |
| 是不是只是系数大小估错了？ | 相图：缩放覆盖幂律的整个形状类，没有成员能复现真实轨迹。 |
| 市场增长、新模型进入，分散本来就是机械的？ | 闭环固定了真实的进入序列：同样的进入下，线性核变集中，弹性递减的核变分散。 |
| 分段核没有上界，命题 1 不适用？ | 它是极限情形；有界的 Box-Cox 核与分段核生成同样的市场；方向由命题 3 与 $\hat\eta$ 检验。 |
| 平均场假设太强？ | 命题 3 的条件是直接测出来的，20 个网络中 17 个一致。 |
| 这不就是老化？ | 控制年龄的分段形式和被取代后，饱和更强。 |
| 与优先连接文献的关系？ | 核的非参数估计不新（PAFit 等）；新的是在选择模型内估计、用闭环轨迹检验，以及"形状决定方向"和方向命题。 |
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "/home/caroyf/myproject/ACMEC/notebooks/note5_narrative.ipynb")
print("cells:", len(cells))
