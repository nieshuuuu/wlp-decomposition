# 差分估计器的数学 — `pcat/pcat_profile_diff.jl`

差分估计器 = 参考减影（reference subtraction）+ 脂肪内解混 + 单点校准转移。
Single source of truth for the algorithm; the script is the implementation
（branch `feat/penalty-l2-gaussian-profile`，label-29 扩展在 commit `debf543`）。

---

## 记号表（先读这个——正文的每个符号都在这里定义）

**索引与几何**

| 符号 | 是什么 | 单位 / 取值 | 代码对应 |
|---|---|---|---|
| `v` | recon voxel | 512×512×40 网格，0.352×0.352×1.0 mm | `CartesianIndices(lab)` |
| `g` | 血管组 | `healthy` / `diseased` | `VGROUP` |
| `E` | VMI 能量指标（上标 `(E)`） | {70, 150} keV | `hu_lo`/`hu_hi` |
| `d` | 到血管外壁的距离（3-D Euclidean EDT） | mm；shell `k` 覆盖 `(k−1, k]` | `pcat_edt3sq` |
| `k` | 距离壳序号（离血管外壁的 1 mm 壳） | 1…20 | shell label − 87 / − 107 |
| `r` | 脂肪 cell 编号 = 未知量的分区单元 | 1…41：40 个 `(g,k)` + label 29（>20 mm 心包脂肪） | `cellidx`、`cell_of` |
| `e` | erosion 深度 | {0, 2, 4} recon px（1 px = 0.352 mm） | `ERODES` |
| `ROI_i` | 第 `i` 个探针区域：cell `(g,k)` 与 erode `e` 或 `e+2` mask 的交集，≥30 voxel 才保留 | voxel 集合；每 cell 最多出 2 行方程 | `cell_voxels` |
| `⟨·⟩_ROI` | 对 ROI 内 voxel 取算术平均 | — | `mean(...)` |

**图像与测量（全部 HU）**

| 符号 | 是什么 | 单位 / 取值 | 代码对应 |
|---|---|---|---|
| `H_70, H_150` | actual 采集的两个 VMI 体积 | HU | `D.hu_lo/hu_hi` |
| `R_70, R_150` | reference 采集的两个 VMI（同 phantom/链/种子，脂肪全设成 `u`） | HU | `DR.hu_lo/hu_hi` |
| `m_i`, `m_i^ref` | `H`（`R`）在 `ROI_i` 的均值，每能量一个 | HU | — |
| `Δm_i^E` | `m_i − m_i^ref`，差分数据 = 方程右端 | HU | `md70`, `md150` |

**未知量与成分**

| 符号 | 是什么 | 单位 / 取值 | 代码对应 |
|---|---|---|---|
| `t_r^(E)` | **未知量**：整块 cell-`r` 材料经这条链会读出的 VMI 电平（链单位，非 NIST 理论值） | HU，每能量一个 | `solve_fat` 的解 + `t_u` |
| `u` | reference 的均匀脂肪成分 `(f_w, f_l, f_p)_u`——已知**设计输入**，不是被测量 | 体积分数 | `uniform_fat_composition.csv`、`DR.gt` |
| `t_u^(E)` | `u` 的链 HU（`t_r` 同款定义，取 `r` 处成分 = `u`） | HU | — |
| `T_u^(E)` | `t_u` 的**实测值**：reference 自己深部脂肪内部的均值；与理论 NIST 电平差 ≈ −4.4 HU（= 链偏置） | HU | `pcat_diff_anchor` → `ANCH.TU70/TU150` |
| `Δt_k^(E)` | 解出的 `t_k − t_u` | 链 HU | `s70.t`, `s150.t` |
| `t(d)` | 未知量的连续视角：材料 HU 作为距离 `d` 的光滑函数；`t_r` 只是它在 shell 网格上的求积值（hat 基就是在拟合 `t(d)`） | HU | `Bg · a` 的插值 |
| `f_k` | cell `k` 的体积分数 `(f_w, f_l, f_p)`，最终交付量 | 无量纲；报告用 pp（百分点） | `decode_cal` |

**算子与矩阵**

| 符号 | 是什么 | 单位 / 取值 | 代码对应 |
|---|---|---|---|
| `C_i` | `ROI_i` 均值里所有**非脂肪**来源之和：解剖 + 其 spill + 链的确定性结构。从不显式计算——被减掉 | HU | （不存在于代码，这正是方法的点） |
| `n_r(v)` | cell `r` 在 voxel `v` 的 3× 超采样占位计数；`n_r/27` = 体积占比 | {0, …, 27} | `pcat_frac_counts`（`ss=3`）→ `FRAC` |
| `G_σ` | 3D Gaussian blur 核，σ = `(σ_xy, σ_z)`，**单位 mm**（`pcat_blur3` 内部除以 `PX_MM`/`DZ_MM` 换成 voxel）。nuisance——sweep {(0.5,0.4), (0.7,0.4), (0.9,0.5)} mm | mm | `pcat_blur3`、`SIGMAS` |
| `W[i,r]` | cell `r` 溢入 `ROI_i` 的信号份额。无量纲，`Σ_r W[i,r] ≤ 1`（=1 当且仅当 ROI 的 blur 足迹全落在脂肪里） | [0, 1] | `build_Wfat` |
| `δW` | kernel 假设不准导致的 `W` 误差 | 无量纲 | （σ sweep 探测它） |
| `B_g[k,j]` | hat 基矩阵：行 `k` = shell，列 `j` = 基函数；knots {1,2,3,4,6,8,10,13,16,20} mm | 20×10，元素 ∈ [0,1] | `Bg`, `hatval`, `KNOTS` |
| `a` | 基系数，每组每能量一套（10 个/组；label 29 时 +1 自由列） | 链 HU | `solve_fat` 的 `a` |
| `X_s` | 设计矩阵 = `W` 按基折叠：`X_s[i,(g,j)] = Σ_k W[i, r_{g,k}] · B_g[k,j]` | (#ROI) × (2×10+1) | `solve_fat` 的 `Xs` |
| `poly2(h_70, h_150)` | PDF §5.1 的二次校准面：HU 对 → `(f_w, f_l, f_p)`。**输入约定 = 链 HU** | — | `pcat_decoder(MODEL)`、`wlp_model_70_150.toml` |
| `F_OFF` | poly2 在参考点的解码偏移：`poly2(T_u^70, T_u^150) − u` | pp；实测 (+1.16, +0.05, −1.21) | `ANCH.off` |

---

## 核心恒等式（整个方法就是这一行）

链在重建域是线性的，所以任何 ROI 均值都可以写成

$$m_i \;=\; \underbrace{\sum_{r\in\mathrm{fat}} t_r\, W[i,r]}_{\text{脂肪 cell 的贡献}} \;+\; \underbrace{C_i}_{\text{非脂肪解剖 + 链的确定性结构 + spill}}$$

`C_i` 就是三代正向 PVC（GTM v1–v3、Fourier-feature deconv）都建不准的那一项——壁 +130 HU、
肺 −650 HU 的对比度下，几个百分点建模不准的 shift-variant 响应就是几十 HU，全卡在
4.8–11 HU rms。

**做法：不建模 `C_i`，把它减掉。** 再跑一次完全相同的采集——同 phantom、同链、同噪声种子——
唯一区别是把每个脂肪 cell 都设成同一个已知成分 `u`（`uniform_fat_composition.csv` →
`pcat_acq_uniform.jls`）。参考采集满足同一个方程，`C_i` 逐项相同，相减：

$$m_i - m_i^{\mathrm{ref}} \;=\; \sum_{r\in\mathrm{fat}} \big(t_r - t_u\big)\, W[i,r]$$

非脂肪解剖及其 spill **精确抵消**（实测抵消残底：离脂肪 ≥6 mm 处 0.017 HU rms / 2M voxel）。
剩下的未知只有脂肪↔脂肪之间的混叠，而脂肪内部对比度只有 ±15 HU——所以 kernel 建模误差从
「×650 HU」降为「×15 HU」，**变成二阶小量**：

$$\delta(\Delta m_i) \;=\; \sum_r (t_r - t_u)\,\delta W[i,r] \;\lesssim\; 15\ \mathrm{HU} \times \lVert\delta W\rVert \quad\text{（正向 PVC 里同一个 }\delta W\text{ 乘的是 650 HU）}$$

这就是为什么 σ 从 (0.5, 0.4) 换到 (0.9, 0.5) 结果几乎不动（脚本每次运行都打印这个 sweep）：
kernel 从"必须建准的物理"降级成了 nuisance。

---

## 四个步骤（每步都 load-bearing）

**① 差分数据**：对每个 (group, shell) cell 在 erode 0/2/4 的 mask 上取

$$\Delta m_i^{70} = \big\langle H_{70} - R_{70}\big\rangle_{\mathrm{ROI}_i}, \qquad \Delta m_i^{150} = \big\langle H_{150} - R_{150}\big\rangle_{\mathrm{ROI}_i}$$

（每个 cell 取两个 erode 深度当两条方程，增加对 `W` 的约束。）

**② 几何算 `W`（fat 列 only）**：ROI 指示函数做 3D Gaussian blur，对每个脂肪 cell 的
3× 超采样分数占比（fractional occupancy，`n_r(v) ∈ {0,…,27}` 计数）求内积：

$$W[i,r] \;=\; \frac{1}{27\,\lvert\mathrm{ROI}_i\rvert} \sum_{v} \big(G_\sigma * \mathbf{1}_{\mathrm{ROI}_i}\big)(v)\; n_r(v)$$

`W[i,r]` = cell `r` 溢入 ROI `i` 的份额。真值从不进入 `W`：它只是几何 + 一个答案不敏感的
nuisance kernel。

**③ 光滑基上解混**：直接按 40 个 shell 解会撞上 1 mm-shell 共线性（Rousset 1998 警告的
病态：相邻 shell 的 `W` 列几乎平行）。phantom 的剖面本来就是光滑的，所以每组用 10-knot
hat 基展开，QR 最小二乘，**无 λ**：

$$\Delta m = X_s\, a, \qquad t_k - t_u = \sum_j B_g[k,j]\, a_j$$

两个能量各解一次，得到每个 shell 的 `Δt`（单位：链 HU）。commit `debf543` 把 >20 mm 的
心包脂肪（label 29）也加进 reference 并作为一个自由列——否则它的 spill 会污染外层 shell
的抵消。

**④ 锚定 + 解码（两个都不能省）**：

$$\widehat{\mathrm{HU}}_k^{(E)} = T_u^{(E)} + \widehat{\Delta t}_k^{(E)}, \qquad \hat f_k = \mathrm{poly2}\big(\widehat{\mathrm{HU}}_k^{70},\, \widehat{\mathrm{HU}}_k^{150}\big) - F_{\mathrm{OFF}}$$

- **电平锚**到参考采集**自己链测量**的均匀脂肪电平 `T_u`。不能锚理论值——poly2 的输入约定是
  链 HU，链的脂肪电平偏置约 −4.4 HU，锚理论值会被解码沿陡方向放大成 **+11 pp water**。
- **单点校准转移**：参考成分是一个已知的设计输入（等价于一个 calibration insert），所以
  poly2 在该工作点的解码偏移可以直接测出来（`F_OFF` = +1.16/+0.05/−1.21 pp W/L/P），从每个
  cell 扣掉。没有这一步，−1.2 pp 的 protein 偏移骑在所有 shell 上，protein CCC 只有 0.29
  （纯偏移、零散点）；扣掉后 0.99。

---

## 结果与边界

CCC W/L/P **0.992–0.999**（erode 0/2/4 全部），RMSE ≤ 0.35 pp，剖面形状误差 0.2–0.5 HU rms。
**erode 几乎不再重要**——因为边界 spill 是被抵消掉的，不是被躲开的（对比标准读出必须
erode 2.81 mm 才能把 ±11.6 pp 压到 ±0.9 pp）。

**诚实边界**（脚本 header 里写明的）：共享噪声种子让光子噪声也抵消了——这部分是
simulator-only；但主导 v1–v3 失败的是**链的确定性结构**，这一项物理校准 phantom 同样能抵消
（就是标准的 reference-phantom 实践），真实重复扫描付 `√2·sem` 的噪声代价。恢复出的剖面在
链单位里，与理论 NIST HU 之间差一个 4.4 HU 的全局脂肪电平偏置——那是链的偏置，被 poly2 的
约定吸收，不算估计器误差（图里 bold dash vs faint dash 的间隔就是它）。

**一句话**：差分估计器 = 把"建模部分容积效应"改成"用一次均匀脂肪参考采集把所有大对比度
连同链结构一起减掉"，剩下的小对比度脂肪内混叠在光滑径向基上一步最小二乘解出，最后用参考点
当校准插件做单点转移。2020–2026 的 PCAT/FAI 文献没有人做这个反演（都是经验重标定或只记录
ESF——Etter 2022、Lisi 2025），这是真实的 gap。

---

## 恒等式的适用边界——什么能改，什么不能

恒等式**既没假设 composition 也没假设对称性**，这些假设全藏在"解方程"（步骤③）和"校准转移"
（步骤④）两层。成立条件只有两个：

1. 两次采集除脂肪成分外**逐 voxel 相同**（几何、链、种子）——脚本第 33 行
   `D.slab == DR.slab` assert 的就是这个；
2. 链对 ± 扰动线性（现在扰动 ±15 HU，远在线性范围内）。

真值 `t_r` 从不进入 `W`——它就是被解的未知量。对称性从头到尾没被用过。

### 情形一：改每个 subring 的 composition —— 直接成立

这本来就是估计器的设计目标（现在的 20 shell 就带梯度，healthy/diseased 两组各不相同）。
换任意一套 composition CSV：只需重仿真 actual 采集（同 seed），**reference 一个字都不用
动**——`u` 是设计选择，与被测对象无关。三个量化边界，都可测：

1. **线性范围**：残余误差 ~ `δW × |t_r − t_u|`。±15 HU 时是二阶小量；成分跨度拉满
   （`f_l` 0.6→0.95 ≈ ±35 HU @70 keV）也就 2–3 倍，把 `u` 选在成分云的中心即可。
   诊断就是脚本自带的 σ sweep——CCC 开始随 σ 动，说明对比度大到 kernel 不再是 nuisance 了。
2. **单点校准转移是 `u` 点的常数修正**。poly2 的解码偏移随成分变化，cell 离 `u` 越远残差
   越大。成分云变宽 → 多点 reference（等价于多 insert 的校准 phantom）。现在不需要。
3. **hat 基假设径向光滑**。相邻 shell 任意跳变（比如交替高低）10-knot 基表示不了——但这是
   解法层不是恒等式层：`solve_fat` 本来就留了 `basis=false` 的逐 cell 分支，代价是撞回
   1 mm-shell 共线性。

### 情形二：破坏 ring symmetry —— 恒等式成立，解法层换两个零件

`W` 是从实际 label grid 的 fractional occupancy 算的——cell 划分可以是任意形状（sector、
blob、非轴对称的斑块），代码里要换的只有 `cell_of`/`FRAC` 的分区定义和基底（径向 hat →
sector×radial 张量基，或 per-cell）。

真正的约束是**条件数几何**：cell 尺度 vs spill 尺度。PSF FWHM ~1 mm、边界伪影区 2–3 mm——
cell 比这小，`W` 的列就共线，要么合并 cell 要么靠光滑基借力。所以方位角分辨率有下限：
sector 至少要几倍 PSF 宽。另外 cell 变小 → voxel 变少，真实场景下 ROI 均值的 standard
error of the mean 按 `1/√n` 涨（仿真里被共享种子掩盖）。

值得单独说：**这恰好是做 per-sector 声明的正确工具**。RCA1 分析测出方位角 FAI 差异 95% 是
脂肪垫厚度伪影（薄脂肪 → 更多 wall partial volume，sector bias 对 ROI 深度 r = −0.972）——
而 wall 是非脂肪，在差分里**精确抵消**。原来淹死方位角信号的那个伪影，正是这个方法减掉的
东西。

### 唯一致命的破坏

**两次采集之间**的几何不同——那时解剖抵消整体失效，只剩链的确定性结构可抵消。这不是假设
情形，就是真实 CT 的现状：病人没有自己的 uniform-fat 参考，物理校准 phantom 只能替你抵消
scanner 侧的链偏置，解剖 spill 还得靠 erosion/GTM 自己扛。所以：composition 随便改，对称性
随便破，**只要两边一起改**；两边一旦不同，方法降级为链校准。

---

## 没有 label 行不行

label 在估计器里**只扮演几何，从不扮演成分真值**（header 里那句 "the fat ground truth never
enters" 是准确的）。把 label 的三个角色拆开，只有一个真正绕不开——而那个是"孪生采集"问题，
不是 label 问题：

| label 的角色 | 没有 label 时的替代 | 代价 |
|---|---|---|
| ① 定义未知量的分区（`cell_of`/`FRAC`） | 分割脂肪 + EDT 距离坐标，自己划 cell | 几乎没有——分区本来就是离散化选择 |
| ② `W` 的 sub-voxel occupancy（3× 超采样） | 图像分割的 voxel 级 mask | contour 误差进入 `W`，但被差分结构压成二阶 |
| ③ 构造 uniform-fat reference 本身 | **无替代**——需要知道"哪里是脂肪"才能设成 `u` | 孪生采集的固有要求，与分析侧无关 |

**① 分区：cell 只是求积网格。** 未知量其实不是"40 个 cell 的值"，是光滑函数 `t(d)`——
hat 基已经把它当函数处理了，shell 划分只是 `t(d)` 的求积网格。真实图像上有同样的原料：
脂肪 mask（阈值/active contour，或 workstation 里描好的 ring）+ 到外壁的 EDT → 距离坐标 →
任意划 cell。ROI 也一样是任意探针——现在用 label-cell × 两个 erode 深度只是凑方程数，换成
描出来的 ring 照样是合法的 `W` 行。

**② `W` 的精度：差分恰好让 contour 误差变便宜。** 临床 FAI 里 contour placement 是主导误差
（0.2 mm × 壁边 5–10 HU/mm 梯度 = 1–2 HU，约 3× 误差棒）——因为原始图像在壁边的梯度是
+130 HU 对比度撑起来的。但在差分场里，壁是非脂肪，**贡献 ≈ 0**（抵消残底 0.017 HU rms）：

- mask 多圈进一个壁 voxel → 它的差分值 ≈ 0，只稀释信号（把该 cell 往 `t_u` 方向拉一点），
  不注入壁 HU；
- 脂肪内部把 voxel 分错相邻 cell → 相当于沿剖面做了一点平滑，和 shell 共线性同类，光滑基
  本来就吸收这个。

统一的账还是那一笔：`W` 的误差 × 脂肪内 ±15 HU 对比度，而不是 × 650 HU。σ 被 nuisance 化的
同一个机制，把 occupancy 精度也 nuisance 化了。更强的性质：**解需要的是自洽，不是真值**——
mask 画错了，但 ROI 均值和 `W` 用的是**同一个** mask，模型内部保持一致，误差只通过"假设几何
vs 实际物理"的失配进入，而那一项又被 ±15 HU 压着。

**③ 绕不开的那个。** 构造 reference 时必须知道哪些 voxel 是脂肪、把它们设成 `u`——这不是
分析侧的 label 依赖，是"造孪生"的固有要求。仿真里有 material map，物理校准 phantom 是制造
出来的（自带图纸 = 自带 label），病人没有——折回上面的结论：真实病人上方法降级为链校准。
