# DCQ-SA 方法与实现

下文以 Llama 的解码流程为例。文档中的公式独立编号。Qwen3.5-4B 的实现差异见第 12 节。

## 1. 问题定义、优化目标与符号

### 1.1 场景与目标

长上下文推理同时占用模型权重和历史 KV 状态的存储空间。DCQ-SA 为单个权重和每组尺度分别建立码本。解码时，路由器通过低比特键代理选页，只读取当前查询所选页面的 KV 状态。未选中的页面保留在缓存中，供后续查询访问。

设输入为 $x_{1:L}$，实际输出为 $y_{1:T}$。prefill 对整个输入执行一次因果前向，其末位置 logits 产生 $y_1$；第 $t$ 次增量前向输入 $y_t$，产生 $y_{t+1}$。完整模型推理时间为式（1）：

$$
\tau_{\mathrm{total}}=\tau_{\mathrm{prefill}}+\sum_{t=1}^{T-1}\tau_{\mathrm{decode},t}.
$$

每个增量步骤都包含所有 Transformer 层、权重变换与查表、KV 更新、路由、注意力、输出投影、MLP，以及生成循环的必要开销。单层注意力或单个矩阵乘法的加速不能代替式（1）。

研究目标是降低 $\tau_{\mathrm{total}}$ 和峰值 GPU 显存 $M_{\mathrm{peak}}$，同时测量任务质量 $Q$ 的变化。可将目标表述为式（2）的约束问题：

$$
\min_{\theta_q,\pi}\bigl(\tau_{\mathrm{total}},M_{\mathrm{peak}}\bigr),
\qquad Q(\theta_q,\pi)\geq \rho Q(\theta_{16},\pi_{\mathrm{full}}).
$$

其中 $\theta_q$ 为量化权重，$\pi$ 为 KV 路由与注意力策略，$\theta_{16}$ 和 $\pi_{\mathrm{full}}$ 为 FP16 完整注意力参照，$\rho$ 为研究所期望的质量保持水平。式（2）是评价目标，当前运行时没有在线计算 $Q$，也没有证明每一步都满足指定的 $\rho$。困惑度等越低越好的指标需要另外定义保持率。

### 1.2 符号表

|符号|含义与维度|
|---|---|
|$L,T$|输入 token 数与实际生成 token 数|
|$N_\ell$|Transformer 层数|
|$d_m,d_f$|隐藏维度与 MLP 中间维度|
|$H_q,H_{kv},d$|查询 head 数、KV head 数与每个 head 的维度，$d=d_m/H_q$|
|$G=H_q/H_{kv}$|每个 KV head 对应的查询 head 数|
|$W\in\mathbb R^{d_o\times d_i}$|一个线性层的输出维度 × 输入维度权重|
|$X\in\mathbb R^{m\times d_i}$|该线性层的输入；单序列 prefill 通常 $m=L$，decode 为 $m=1$|
|$g=128$|权重分组大小，沿每行的输入通道划分|
|$\mathcal C,\mathcal S,\mathcal T$|NF4 码本、scale 码本与联合查找表|
|$q_{ij},r_{iu}$|第 $(i,j)$ 个权重的 NF4 索引及第 $(i,u)$ 组的 scale 索引|
|$H_X$|校准输入的 Gram 矩阵；与 Hadamard 矩阵 $H_L,H_R$ 区分|
|$n_t=L+t$|第 $t$ 次 decode 追加当前 token 后的 KV 长度；$n_0=L$|
|$b=16,P_t,S_t$|KV 页大小、当前页数与选择页数|
|$C_h=64,s_h=4,r_h=60$|FP16 保护环总容量、sink 数与 recent 容量|
|$\mathcal I_{h,t}$|KV head $h$ 在第 $t$ 次 decode 实际参与注意力的 token 集合|

本文中“热区”需要区分两个对象。**FP16 保护环**决定一部分 token 的 K/V 以何种精度读取；**动态选中页**决定哪些 token 参与本次注意力。保护环中的 token 并不天然等同于全部被选中的 token，选中集合也不只包含保护环。

## 2. 双码本线性层的数学构造

### 2.1 原始线性计算

原始层的计算为式（3）：

$$
Y=XW^\top+a,
$$

其中 $a$ 是可选偏置。以下先忽略偏置；存在偏置时，在恢复原输出坐标后加回。当前 Llama 投影层通常没有偏置。

### 2.2 随机符号与分块 Hadamard 变换

令 $D_L,D_R$ 为对角元素取 $-1$ 或 $+1$ 的符号矩阵。令 $H_L,H_R$ 为归一化的分块 Hadamard 矩阵，满足式（4）：

$$
D_L^2=I,\quad D_R^2=I,\qquad H_L^\top=H_L,\quad H_R^\top=H_R,
\qquad H_L^2=I,\quad H_R^2=I.
$$

对应维度的最大二次幂因子决定变换块宽。例如维度 5120 可分成宽度 1024 的块。符号向量由固定种子生成；离线量化与在线推理使用同一组符号。

快速 Hadamard 不显式存储稠密矩阵。对宽度 $B_H=2^k$ 的向量，执行 $k$ 级蝶形加减，每级把对应子向量 $u,v$ 更新为式（4a）：

$$
(u,v)\longmapsto(u+v,u-v),\qquad
H_{B_H}x=\operatorname{FWHT}(x)/\sqrt{B_H}.
$$

每一级按相应跨度配对，最终归一化。它将直接稠密乘法的运算量降为 $O(B_H\log B_H)$；分块变换分别作用于各块，不跨块混合。

将权重和输入变换为式（5）：

$$
W'=H_LD_LWD_RH_R,\qquad X'=XD_RH_R.
$$

展开转置，并利用式（4），得到式（6）：

$$
\begin{aligned}
X'W'^\top H_LD_L
&=XD_RH_R(H_RD_RW^\top D_LH_L)H_LD_L\\
&=XD_R(H_RH_R)D_RW^\top D_L(H_LH_L)D_L\\
&=XW^\top.
\end{aligned}
$$

因此变换本身在精确算术下保持线性层等价。它将权重分布重新混合，使量化不直接承受原坐标下高度集中的数值；这是一种量化前处理，其实际收益仍需校准和任务评估验证。FP16 运算还会引入有限精度舍入。

量化发生在 $W'$ 上，输出按式（7）恢复：

$$
\widehat Y=(X'\widehat W'^\top)H_LD_L+a.
$$

这里输出侧 $H_LD_L$ 不能省略。Hadamard 会混合多个输出坐标，而 group scale 是局部标量乘子；一般的局部 scale 变换不能代替这个坐标混合。内核融合减少中间读写，不改变式（7）的数学操作。

### 2.3 两种四比特索引

固定 NF4 码本包含 16 个非均匀值，近似写为：

```text
[-1, -0.696193, -0.525073, -0.394917,
 -0.284441, -0.184773, -0.091050, 0,
  0.079580, 0.160930, 0.246112, 0.337915,
  0.440710, 0.562617, 0.722957, 1]
```

每个权重矩阵另外学习 16 个正 scale 中心 $\mathcal S=\{s_0,\ldots,s_{15}\}$。对第 $i$ 行、第 $u$ 个连续权重组，保存一个 scale 索引 $r_{iu}$；组内每个权重保存 NF4 索引 $q_{ij}$。两种索引的范围均为 $\{0,\ldots,15\}$，各占 4 bit。这里的两个码本不是两个独立的权重矩阵，也不是把每个权重改成 8 bit：scale 索引由 128 个权重共享。

离线计算实际部署表，见式（8）：

$$
\mathcal T_{ab}=\operatorname{FP16}(s_a c_b),\qquad
\widehat W'_{ij}=\mathcal T_{r_{i,\lfloor j/g\rfloor},q_{ij}}.
$$

将表按行展开后，地址为式（9）：

$$
u_{ij}=16r_{i,\lfloor j/g\rfloor}+q_{ij},\qquad
\widehat W'_{ij}=\mathcal T_{\mathrm{flat}}[u_{ij}].
$$

例如 $r=3,q=10$ 时，读取编号 $16\times3+10=58$ 的表项。表中已保存 scale 与 NF4 值相乘并舍入到 FP16 的结果，因此逐权重重构不必再次进行该乘法；与输入激活相乘的矩阵乘加仍然需要执行。

### 2.4 在线查表的完整顺序

对任意输入 $X$，权重路径依次执行：

1. 沿输入通道乘随机符号 $D_R$，执行分块快速 Hadamard，得到 $X'$。
2. 读取当前权重 tile 的压缩 NF4 索引与 scale 索引。
3. 将联合表或其等价的配对表装入线程块 shared memory，完成必要同步。
4. 解包索引，按式（9）取 FP16 重构值，并放入当前乘法使用的寄存器或共享存储片段。
5. 累积 $X'\widehat W'^\top$ 的分块矩阵乘法。
6. 执行输出 Hadamard 与符号恢复，得到式（7）；若有偏置，再加偏置。

该过程只临时重构当前计算片段，不在 GPU 上常驻完整的 FP16 反量化权重。prefill 的矩阵尺寸较大，采用分块 Tensor Core 路径；decode 的 $m=1$ 路径使用当前形状支持的压缩投影内核。

配对查表将两个相邻 NF4 索引组成 $v=q_0+16q_1$，保存式（10）的等价数据：

$$
\mathcal T^{(2)}_{a,v}=\operatorname{pack}_{32}
\bigl(\mathcal T_{a,q_0},\mathcal T_{a,q_1}\bigr).
$$

每次读取 32 bit 得到两个 FP16 数。这里 $\operatorname{pack}_{32}$ 表示位打包，不是数值相加。普通联合表为 512 bytes；配对表为 $16\times256\times4=16384$ bytes。配对表只改变访问组织，不改变权重量化数值。

## 3. 离线构建：从校准数据到 C/D/E 候选

### 3.1 采集激活与推导输出误差目标

对一个待量化线性层，采集校准输入并执行与推理一致的输入变换，得到 $X_c'\in\mathbb R^{N\times d_i}$。令 $E=\widehat W'-W'$。输出误差首先为 $X_c'E^\top$；输出侧正交变换不改变精确算术下的 Frobenius 范数。因此式（11）为：

$$
\begin{aligned}
\mathcal L_W
&=\frac1N\|X_c'E^\top\|_F^2\\
&=\frac1N\operatorname{tr}(E X_c'^\top X_c'E^\top)\\
&=\frac12\operatorname{tr}(E H_X E^\top),
\qquad H_X=\frac2N X_c'^\top X_c'.
\end{aligned}
$$

$H_X$ 描述输入通道的能量及相关性：相同权重误差如果发生在经常被激活的方向，会产生更大的输出误差。直接最小化权重的均方误差忽略了这一差别。

为稳定求逆，使用式（12）的阻尼矩阵：

$$
\widetilde H_X=H_X+\lambda\overline h I,
\qquad \overline h=\frac{\operatorname{tr}(H_X)}{d_i}.
$$

实现另外处理零激活列，并对极小量设置数值下限。阻尼用于求解；实际重构损失由未阻尼的校准或局部验证 Gram 矩阵计算。

### 3.2 逐列误差反馈的依据

先考虑一个输出行的残余误差向量 $e$，假设二次矩阵正定（实践中使用阻尼版本），二次目标为 $\tfrac12 e^\top H_Xe$。量化某坐标后，其误差已被固定，其他尚未处理坐标仍可调整。对一个坐标约束 $e_j=\delta$，拉格朗日条件给出式（13）：

$$
H_Xe+\mu e_j^{\mathrm{basis}}=0,
\qquad
e^*=\frac{\delta}{(H_X^{-1})_{jj}}H_X^{-1}e_j^{\mathrm{basis}}.
$$

$e_j^{\mathrm{basis}}$ 是第 $j$ 个标准基向量。式（13）说明，最优补偿通常分布在相关通道上，而不是只保留当前列的独立舍入误差。该推导解释二阶误差反馈的来源；顺序处理时要在剩余变量上使用相应更新，不能将所有列都独立套用同一个单坐标解。

实现通过逆阻尼矩阵的上三角 Cholesky 因子 $U$ 执行顺序更新，满足 $U^\top U=\widetilde H_X^{-1}$。对当前经过补偿的列 $w_{:j}$，选定量化值 $\widehat w_{:j}$ 后，按式（14）执行：

$$
\eta_{:j}=\frac{w_{:j}-\widehat w_{:j}}{U_{jj}},\qquad
w_{:,j+1:}\leftarrow w_{:,j+1:}-\eta_{:j}U_{j,j+1:}.
$$

组内逐列反馈；对后续组，累计本组的 $\eta$，通过矩阵乘法传播误差。当前实现不进行 act-order 重排，保留输入通道的原分组顺序。

### 3.3 候选 C：连续组 scale 后再压缩 scale

**步骤 C1：搜索连续 scale。** 对进入当前组时的权重向量 $w$，令 $a_{\max}=\max_j|w_j|$，在 $[0.4,1]$ 的离散网格中搜索收缩比例 $\gamma$。式（15）描述该组 scale 的初始化：

$$
s^{\mathrm{cont}}=
\underset{s=\gamma a_{\max}}{\operatorname{argmin}}
\sum_j\left[w_j-s\,c_{\operatorname{NN}_{\mathcal C}(w_j/s)}\right]^2.
$$

$\operatorname{NN}_{\mathcal C}$ 返回最近 NF4 码字的索引。该 scale 在组内逐列量化前选定；此前组的误差反馈可能已改变当前组权重。不能将其误解为对最初原始权重执行一次完全独立的标量量化。

**步骤 C2：得到 NF4 索引。** 固定连续 scale，逐列选择最近 NF4 重构值，并按式（14）反馈误差，得到每组的连续 scale 与全部 NF4 索引。

**步骤 C3：将大量连续 scale 压缩为 16 个中心。** 若暂时固定 NF4 索引，第 $(i,u)$ 组因 scale 替换产生的权重误差为式（16）：

$$
\sum_{j\in u}(s_{iu}^{\mathrm{cont}}-s_{r_{iu}})^2c_{q_{ij}}^2
=\omega_{iu}(s_{iu}^{\mathrm{cont}}-s_{r_{iu}})^2,
\qquad \omega_{iu}=\sum_{j\in u}c_{q_{ij}}^2.
$$

因此采用加权一维聚类。初始中心来自 scale 分位数；随后交替分配最近中心并按式（17）更新：

$$
r_{iu}\leftarrow\underset{a}{\operatorname{argmin}}\,
|s_{iu}^{\mathrm{cont}}-s_a|,
\qquad
s_a\leftarrow
\frac{\sum_{i,u:r_{iu}=a}\omega_{iu}s_{iu}^{\mathrm{cont}}}
{\sum_{i,u:r_{iu}=a}\omega_{iu}}.
$$

空簇保留原中心，并设置正数下限。该聚类阶段使用 NF4 系数能量权重，不是直接求解完整 $H_X$ 目标。将更新结果转换为实际 FP16 联合表，即得到 C。

### 3.4 候选 D：在真实联合网格上重新量化

C 的 NF4 索引是在连续 scale 下产生的；压缩 scale 后，原索引未必适合新的网格。D 固定 C 的 scale 中心，重新求离散索引。

对当前组的每个候选中心 $a$，先给每个权重找最近表项，见式（18）：

$$
b_j(a)=\underset{b\in\{0,\ldots,15\}}{\operatorname{argmin}}
|w_j-\mathcal T_{a,b}|,
\qquad
r=\underset{a}{\operatorname{argmin}}
\sum_{j\in u}(H_X)_{jj}(w_j-\mathcal T_{a,b_j(a)})^2.
$$

这一步枚举 16 个 scale，使用 Gram 对角线对组内误差加权，不是枚举整组 $16^{128}$ 种权重索引组合。选定 $r$ 后，逐列选择 $q_j$ 并按式（14）反馈误差。由于反馈会改变后续列，最终索引不必等于 scale 搜索时的临时 $b_j(a)$。

所有最近邻与最终重构都使用式（8）的实际 FP16 表，而不是未舍入的理想乘积。D 与 C 的部署格式相同，区别在离线索引选择。

### 3.5 候选 E：联合优化中心与索引

E 从 D 开始，交替执行“固定索引优化中心”和“固定中心重新离散量化”。固定 $q,r$ 后，定义式（19）：

$$
(A_a)_{ij}=c_{q_{ij}}\mathbf1[r_{i,\lfloor j/g\rfloor}=a],
\qquad \widehat W'(s)=\sum_{a=0}^{15}s_aA_a.
$$

暂时忽略 FP16 舍入，将式（19）代入式（11），对 $s_a$ 求导得到式（20）：

$$
\frac{\partial\mathcal L_W}{\partial s_a}
=\left\langle\left(\sum_b s_bA_b-W'\right)H_X,A_a\right\rangle_F=0.
$$

于是得到 16 维线性系统，式（21）：

$$
Ms=v,\qquad
M_{ab}=\langle A_bH_X,A_a\rangle_F,
\qquad v_a=\langle W'H_X,A_a\rangle_F.
$$

$\langle A,B\rangle_F=\sum_{ij}A_{ij}B_{ij}$ 为 Frobenius 内积。系统只有 16 个未知数，但显式保存每个 $A_a$ 的完整权重大小副本会增加构建开销。因此实现提供矩阵—向量算子，见式（22）：

$$
\mathcal A(z)=\sum_a z_aA_a,
\qquad
(Mz)_a=\langle\mathcal A(z)H_X,A_a\rangle_F.
$$

利用索引展开和按中心归约即可计算该算子。预条件对角项采用式（23）的近似：

$$
D_a^{\mathrm{pc}}=
\max\left(\epsilon,\sum_{ij}c_{q_{ij}}^2(H_X)_{jj}
\mathbf1[r_{i,\lfloor j/g\rfloor}=a]\right).
$$

预条件共轭梯度从原中心 $s^{(0)}$ 开始。令残差 $r^{(0)}=v-Ms^{(0)}$，$z^{(0)}=r^{(0)}/D^{\mathrm{pc}}$，$p^{(0)}=z^{(0)}$。第 $k$ 次迭代依次执行式（24）：

$$
\begin{aligned}
a_k&=\frac{(r^{(k)})^\top z^{(k)}}{(p^{(k)})^\top Mp^{(k)}},\\
s^{(k+1)}&=s^{(k)}+a_kp^{(k)},\\
r^{(k+1)}&=r^{(k)}-a_kMp^{(k)},\qquad
z^{(k+1)}=r^{(k+1)}/D^{\mathrm{pc}},\\
\beta_k&=\frac{(r^{(k+1)})^\top z^{(k+1)}}{(r^{(k)})^\top z^{(k)}},\\
p^{(k+1)}&=z^{(k+1)}+\beta_kp^{(k)}.
\end{aligned}
$$

式中除法按标量或逐元素含义执行。分母无效或过小时终止。对于迭代得到的中心方向 $\Delta=s^{(k)}-s^{(0)}$，按式（25）构造保持正性的候选：

$$
\gamma=\min\left(1,\min_{a:\Delta_a<0}\frac{-0.99s_a^{(0)}}{\Delta_a}\right),
\qquad s^{\mathrm{cand}}=\max(\epsilon,s^{(0)}+\gamma\Delta).
$$

若无负方向分量，取 $\gamma=1$。该正性限制施加于用于评估的候选，不应将实现描述成每一步都严格求解一个投影约束二次规划。

连续系统只是求解辅助：每个候选必须重新生成 FP16 表，再计算实际重构损失。中心更新内部按校准误差选候选；随后用 D 的离散步骤更新 $q,r$。外层各轮以及初始 D 再由独立局部验证激活比较，保留其中最优者作为 E。因而 E 可以退回 D，不能预先宣称每个矩阵都严格优于 D。

## 4. 模型级组合搜索与导出

矩阵级较小误差不必转化为整模型较好的生成概率。对 $N_\ell$ 个 Transformer block，令 $z_\ell\in\{C,D,E\}$ 表示该 block 内七个投影矩阵共同使用的候选族。当前搜索以 block 为选择单元，不是每个矩阵独立做全模型搜索。

给定独立模型选择窗口集合 $\mathcal V$，使用 token 平均负对数似然，见式（26）：

$$
\mathcal J(z)=
-\frac1{N_{\mathrm{val}}}
\sum_{x\in\mathcal V}\sum_{j=2}^{|x|}
\log p_{\theta(z)}(x_j\mid x_{<j}),
\qquad \operatorname{PPL}(z)=\exp(\mathcal J(z)).
$$

具体顺序为：

1. 在训练校准输入上为全部目标矩阵生成 C、D、E；用局部验证输入保留 E 的外层候选。
2. 令所有 block 初始选择 C，计算 $\mathcal J(z)$。
3. 按预定顺序逐块试换 E；每次都计算完整模型的验证 NLL。
4. 只有 NLL 下降超过设定数值容差才接受，否则恢复原选择。
5. 在当前已接受组合上再逐块试换 D；若配置规定多轮，则重复相应顺序。
6. 重新核验最终 NLL，导出各 block 实际选中的候选。

当前 13B 搜索采用一轮 E、D 顺序，对 40 个 block 共安排 80 次替换试验。它是预算明确的贪心搜索，不是 $3^{40}$ 个组合的穷举，也不保证全局最优。8B 使用已有冻结导出包；13B 独立构建和搜索，未复制 8B 组合。

离线产物包括压缩 $q,r$、联合表、符号向量、Hadamard 块宽和未量化参数。搜索时可使用重构权重计算验证 NLL，但正式推理使用压缩查表内核；两阶段不能混淆。搜索、候选构建、编译和加载均不计入在线推理耗时。

## 5. Transformer 层中的在线计算位置

进入第一层前，对 token 查 FP16 embedding 表；prefill 并行查全部输入 token，decode 只查当前新输入 token。式（27a）为：

$$
h_j^{(0)}=E_{\mathrm{tok}}[x_j,:].
$$

对某层输入隐藏状态 $h$，RMSNorm、注意力与 MLP 的顺序可写成式（27）：

$$
\begin{aligned}
a&=\operatorname{RMSNorm}(h),\\
Q&=\mathcal L_q(a),\quad K=\mathcal L_k(a),\quad V=\mathcal L_v(a),\\
Q^R,K^R&=\operatorname{RoPE}(Q,K;\text{position}),\\
u&=\operatorname{Attention}(Q^R,K^R,V),\\
h'&=h+\mathcal L_o(u),\\
z&=\operatorname{RMSNorm}(h'),\\
h^{\mathrm{out}}&=h'+\mathcal L_{\mathrm{down}}
\left(\operatorname{SiLU}(\mathcal L_{\mathrm{gate}}(z))
\odot\mathcal L_{\mathrm{up}}(z)\right).
\end{aligned}
$$

每个 $\mathcal L$ 都执行式（7）对应的双码本线性层。RMSNorm 定义为 $\operatorname{RMSNorm}(h)=w_{\mathrm{norm}}\odot h/\sqrt{\operatorname{mean}(h^2)+\epsilon}$。SiLU 逐元素执行 $\operatorname{SiLU}(x)=x/(1+e^{-x})$。投影输出分别重排为 $Q\in\mathbb R^{m\times H_q\times d}$ 和 $K,V\in\mathbb R^{m\times H_{kv}\times d}$。

RoPE 为查询和键施加相同位置约定下的二维旋转。按照当前 Llama 的半向量配对布局，对位置 $p$、$r=0,\ldots,d/2-1$，式（27b）为：

$$
\begin{pmatrix}x_r^R\\x_{r+d/2}^R\end{pmatrix}
=
\begin{pmatrix}\cos\varphi_{p,r}&-\sin\varphi_{p,r}\\
\sin\varphi_{p,r}&\cos\varphi_{p,r}\end{pmatrix}
\begin{pmatrix}x_r\\x_{r+d/2}\end{pmatrix},
\qquad \varphi_{p,r}=p\omega_r.
$$

基础 RoPE 的 $\omega_r=\theta^{-2r/d}$；配置含缩放时采用模型实际配置计算的频率，不擅自改成其他长度扩展方案。Q、K 使用相同位置坐标，V 不施加 RoPE。

**缓存与代理使用施加 RoPE 后的 K。** 查询路由也使用相应的 RoPE 后 Q；如果将旋转前 K 的代理与旋转后 Q 混用，代理分数将不再近似实际 QK 分数。

embedding、最终 RMSNorm、lm_head 保持高精度。对最后一层的末位置隐藏状态，执行式（27c）：

$$
z_{\mathrm{vocab}}=\operatorname{RMSNorm}(h_{\mathrm{last}}^{(N_\ell)})W_{\mathrm{head}}^\top,
\qquad y_{\mathrm{next}}=\underset{v}{\operatorname{argmax}}\,z_{\mathrm{vocab},v}.
$$

贪心选择直接对 logits 求最大值，不需要为选 token 额外计算全词表 softmax。随后使用统一停止规则。权重量化改变七个投影矩阵的执行方式，稀疏模块替换式（27）中的 attention；残差和 MLP 非线性的数学定义不变。

## 6. Prefill：完整注意力与缓存初始化

### 6.1 完整因果注意力

输入 $L$ 个 token 时，各层首先通过双码本投影得到 Q、K、V，并执行 RoPE。对查询位置 $i$、查询 head $u$，对应 KV head 为 $h(u)=\lfloor u/G\rfloor$。prefill 输出按式（28）计算：

$$
\ell_{uij}=\frac{(q^R_{u,i})^\top k^R_{h(u),j}}{\sqrt d},
\qquad
p_{uij}=\frac{\exp(\ell_{uij})}{\sum_{a=0}^{i}\exp(\ell_{uia})},
\qquad
o_{u,i}=\sum_{j=0}^{i}p_{uij}v_{h(u),j}.
$$

当前 prefill 使用完整 FlashAttention 实现式（28），未通过路由删去输入 token。因此本方法没有把稀疏 decode 的复杂度收益直接套用到 prefill。prefill 的潜在收益来自 W4 投影及本方法相关融合，其代价还包括缓存初始化。

### 6.2 逐 token、逐 KV head 的 INT8 编码

对一个 K 或 V 向量 $x\in\mathbb R^d$，按式（29）量化：

$$
\alpha_x=\frac{\max(\|x\|_\infty,\epsilon)}{127},\qquad
x_j^{(8)}=\operatorname{clip}
\left(\operatorname{round}\left(\frac{x_j}{\alpha_x}\right),-127,127\right),
\qquad \widetilde x_j=\alpha_xx_j^{(8)}.
$$

scale 以 FP16 保存，整数编码以 INT8 保存。公式描述理想算术，部署包含 scale 存储与重构的舍入。K 与 V 各自使用自己的 scale，不共享同一个 scale。完整 FP16 Q/K/V 用于本层 prefill attention；压缩缓存用于后续 decode。

### 6.3 INT4 路由代理

由 INT8 K 编码进一步构造式（30）的代理：

$$
x_j^{(4)}=\operatorname{sgn}(x_j^{(8)})
\min\left(7,\left\lfloor\frac{|x_j^{(8)}|+9}{18}\right\rfloor\right).
$$

其取值范围为 $[-7,7]$，近似 $x^{(8)}/18$。两维打包到一个 byte，逻辑存储为每维 4 bit。**每个 token、每个 KV head 都保存一个 K 代理；当前实现不是整页只有一个均值代理，也不是三值或 3σ 二值指纹。** 连续 token 页是选择和访存的单位，不意味着这些 token 的 K 必然相似。

### 6.4 FP16 保护环与初始状态

FP16 环保存最前 $s_h=4$ 个 sink token 和最近 $r_h=60$ 个 token。token 位置从 0 开始，对已进入保护环的 token $j$，槽位映射为式（31）：

$$
\operatorname{slot}(j)=
\begin{cases}
j,&j<s_h,\\
s_h+((j-s_h)\bmod r_h),&j\geq s_h.
\end{cases}
$$

只有当前 sink/recent 集合中的 token 才能按该槽位读取；更老 token 的槽位已可能被覆盖。短输入不能读取尚未写入的槽位。

prefill 完成后，每层已有全历史 K8、V8、scale、K4 代理和 FP16 环；层长度为 $L$。当前 8B 优化路径融合部分缓存初始化写入；13B 兼容路径采用相应的通用初始化，不假定拥有全部 8B 融合。页表在第一次 decode 根据当前查询初始化。prefill 末位置的 logits 产生第一个输出 token $y_1$。

## 7. Decode：一次增量前向的逐步执行

### 7.1 追加当前 token

第 $t\geq1$ 次 decode 输入上一步生成的 $y_t$，其位置为 $L+t-1$。对每层依次完成式（27）中的归一化、Q/K/V 投影和 RoPE，并令当前缓存长度从 $n_{t-1}$ 变成 $n_t=L+t$。

将新 K/V 写入其 INT8 编码与 scale 数组；生成新 K4 代理；按式（31）更新 FP16 recent 槽位。当前 Q 同样量化为 Q8，并由式（30）生成 Q4，但 Q 不作为历史 KV 长期保存。融合内核负责新 token 的数据依赖，不能让注意力读取未完成写入的当前 K/V。

### 7.2 连续页划分与自动数量规则

对当前有效位置集合 $\{0,\ldots,n_t-1\}$，第 $p$ 页为式（32）：

$$
\mathcal B_p=\{pb,\ldots,\min((p+1)b,n_t)-1\},
\qquad P_t=\left\lceil\frac{n_t}{b}\right\rceil.
$$

当前实现固定 $b=16$，选择页数由式（33）确定：

$$
S_t=\min\left(P_t,\max\left(1,\left\lceil P_t^{2/3}\right\rceil\right)\right).
$$

例如忽略边界变化时，$n=4096$ 对应 $P=256,S=41$，页容量比例约 16.0%；$n=8192$ 对应 $P=512,S=64$，比例为 12.5%。这些是页预算的算术示例，不是准确率或加速结果。末页可能不满，日志中的 $\min(1,S_tb/n_t)$ 是页容量比例，不一定等于精确有效 token 比例。

该规则去除了逐请求手工设置“保留 25%”的操作，但 $b=16$、指数 $2/3$ 和保护环容量仍是设计常数。当前没有实现根据硬件在线搜索 8/16/32 页大小，也没有用质量估计器不断取页直至达到 99% 覆盖。

### 7.3 低比特页评分的来源

对查询 head $u$ 与 KV head $h$ 的 token $j$，由 $q\approx18\alpha_q q^{(4)}$、$k\approx18\alpha_k k^{(4)}$ 得到式（34）的近似：

$$
q_u^\top k_{h,j}
\approx18^2\alpha_{q_u}\alpha_{k_{h,j}}
\left\langle q_u^{(4)},k_{h,j}^{(4)}\right\rangle.
$$

$18^2/\sqrt d$ 在同次排序中是公共正因子，可以省略。查询与各 token 的 scale 则一般不同，不能一概省略。令 $\mathcal G_h$ 为共享 KV head $h$ 的查询 head 集合，页分数采用式（35）：

$$
a_{h,p}=\max_{u\in\mathcal G_h,\,j\in\mathcal B_p}
\left[\alpha_{q_u}\alpha_{k_{h,j}}
\left\langle q_u^{(4)},k_{h,j}^{(4)}\right\rangle\right].
$$

取最大值使某个 head 强相关的 token 能提高整页优先级，避免简单均值把局部高响应抵消。但最大值不是该页 softmax 概率之和，不能据此宣称保留了相同比例的注意力质量。

路由仍需扫描有效历史 K 的压缩代理，并执行低比特点积。其便宜之处在于更少的代理字节、整数计算和复用，不在于完全没有 QK 相关运算。它不读取全部 V，也不计算完整 FP16 softmax。

### 7.4 保护页优先与离散选择

在 Llama 的常规代理选页路径中，首页及覆盖最近 60 个 token 的页获得优先级 4096。其余页按式（35）打分，将浮点分数转换为保序整数，取高 12 位作为 0 到 4095 的桶键。同一桶中页号较小的页优先。普通键最大值与最小值之差小于 128 时使用计数选择，其他情况使用基数排序。每个 KV 头最多选取 $S_t$ 页。

可将操作记为式（36）：

$$
\mathcal P_{h,t}=\operatorname{Select}_{S_t}
\left(\operatorname{BucketKey}(a_{h,0}),\ldots,
\operatorname{BucketKey}(a_{h,P_t-1});\text{protected priorities}\right).
$$

边界同桶页由实现的确定规则处理，不将其描述成原始实数分数的严格排序。当极短序列的保护页数量超过预算时，优先级本身不能保证所有保护页都进入集合。因此，“保护环保存 FP16”与“本步一定计算该 token”必须分别判断。

### 7.5 页表双缓冲与一查询滞后

每层保存读页表与写页表。第一页 decode 或 $P_t,S_t$ 发生变化时，先用当前 Q8 与 K8 的已有初始化评分路径生成读页表，再计算 attention。此时的初始化代理是 INT8 路径，不应写成所有步骤都只做 INT4 路由。

正常稳定步骤中：

1. 使用上一查询生成的页表作为当前读页表。
2. 当前 Q 与全部 K4 代理生成新的页分数，写入另一页表。
3. 当前 attention 仅访问读页表指定的页；路由和注意力使用不同工作单元执行。
4. 完成本次调用的数据依赖与归约后交换两张页表，下一步使用新表。

因此通常有式（37）：

$$
\mathcal P^{\mathrm{use}}_{h,t}
=\operatorname{Route}(q_{t-1},K_{0:n_{t-1}}),
\qquad
\mathcal P^{\mathrm{next}}_{h,t}
=\operatorname{Route}(q_t,K_{0:n_t}),
$$

这里 $K_{0:n}$ 表示从位置 0 到 $n-1$ 的键。初始化及页数/预算变化时以当前查询重新生成支持集。页内使用当前有效长度，注意力读取的是当前缓存中的有效 K/V，并非上一时刻的 K/V 副本。一查询滞后减少串行依赖，但可能错过当前查询新出现的关注区域；质量评估必须包含该影响。

## 8. 选中页上的混合精度注意力

### 8.1 从页表得到实际 token 支持集

当前支持集由式（38）定义：

$$
\mathcal I_{h,t}=\bigcup_{p\in\mathcal P^{\mathrm{use}}_{h,t}}\mathcal B_p.
$$

页尾超过 $n_t-1$ 的位置按无效处理，不读取为有效 token。未进入 $\mathcal I_{h,t}$ 的历史 token 不参与本次 attention 的分子、分母和 V 加权和；它们的压缩数据仍保留在缓存中，后续步骤可以再次选中。

### 8.2 被选 token 的两条 QK 路径

定义当前 FP16 环对应的位置集合 $\mathcal H_t$。对被选中的 token $j$，logit 按式（39）计算：

$$
z_{u,j}=
\begin{cases}
(q^R_u)^\top k^R_{h,j}/\sqrt d,&j\in\mathcal H_t,\\
\alpha_{q_u}\alpha_{k_{h,j}}
\langle q_u^{(8)},k_{h,j}^{(8)}\rangle/\sqrt d,&j\notin\mathcal H_t.
\end{cases}
$$

保护环路径读取保留的 FP16 K 与当前 FP16 Q；其余选中 token 使用 Q8/K8 点积和 scale 恢复。INT4 代理只决定路由，不直接替代式（39）的正式 attention 分数。

同样，参与加权和的 V 为式（40）：

$$
\widehat v_{h,j}=
\begin{cases}
v_{h,j}^{16},&j\in\mathcal H_t,\\
\operatorname{FP16}(\alpha_{v_{h,j}}v_{h,j}^{(8)}),&j\notin\mathcal H_t.
\end{cases}
$$

实际 fused 路径可把 V scale 折入相应乘法权重，减少重复计算；其数学目标仍为式（40），具体舍入受执行顺序影响。因此保护环数据虽保留 FP16，也不能把整个稀疏 attention 称为与完整 FP16 逐位一致。

### 8.3 稀疏 softmax 与稳定归一化

只在 $\mathcal I_{h,t}$ 内计算 softmax。式（41）为：

$$
m_u=\max_{j\in\mathcal I_{h,t}}z_{u,j},\qquad
Z_u=\sum_{j\in\mathcal I_{h,t}}\exp(z_{u,j}-m_u),
$$

$$
\widehat o_{u,t}=\frac1{Z_u}
\sum_{j\in\mathcal I_{h,t}}\exp(z_{u,j}-m_u)\widehat v_{h,j}.
$$

减去 $m_u$ 避免直接对很大的 logit 求指数。未选中 token 等价于被 mask，不是参与完整 softmax 后再把其 V 权重设为零。

### 8.4 分块并行归约的推导

将选中 token 划分为若干计算 tile，令第 $a$ 个 tile 的局部结果为式（42）：

$$
m_a=\max_{j\in a}z_j,\quad
l_a=\sum_{j\in a}e^{z_j-m_a},\quad
v_a=\sum_{j\in a}e^{z_j-m_a}\widehat v_j.
$$

取全局最大值 $m=\max_a m_a$。因为 $e^{z_j-m}=e^{z_j-m_a}e^{m_a-m}$，可按式（43）合并：

$$
l=\sum_a e^{m_a-m}l_a,\qquad
v=\sum_a e^{m_a-m}v_a,\qquad o=v/l.
$$

这说明不同 tile 可以独立计算局部统计量，再合并为选中集合上的同一数学 softmax；无需显式保存完整序列长度的 attention 矩阵。GPU 实现仍存在舍入误差，且这里的“同一数学 softmax”仅指相同选中集合，不代表与全量 token attention 等价。

### 8.5 完成该层与整个生成步骤

将所有查询 head 的输出拼接，执行双码本 $o$ 投影、残差、RMSNorm、gate/up/down 三个双码本投影及 SiLU 门控，完成式（27）。依次执行所有层，再经最终归一化和 FP16 lm_head 产生 logits，选出 $y_{t+1}$。遇到 EOS、任务停止串或输出上限时结束，否则进入下一次 decode。

## 9. 可复现的算法顺序

### 算法一：离线构建

```text
输入：FP16 模型；训练校准数据；局部验证窗口；模型选择窗口
对每个 Transformer block：
    采集原模型激活，构造各线性层的变换与 Gram 矩阵
    对七个投影矩阵分别构建 C
    固定 C 的 scale 码本，重新量化得到 D
    从 D 开始交替更新中心和索引，用局部验证选择 E
初始化 block 组合为全 C
按预定 E、D 顺序逐块试换，用完整模型验证 NLL 接受或回退
复核最终 NLL，导出所选 q/r、表、符号和高精度参数
输出：模型专属压缩权重包；搜索日志；配置与来源校验信息
```

### 算法二：完整在线生成

```text
输入：压缩权重包；输入 token；输出上限
加载压缩权重，构建运行时小查表和预分配 KV/路由工作区
清空逻辑缓存状态
对输入执行 prefill：
    每层：归一化 → 双码本 Q/K/V → RoPE
          → 完整因果 FlashAttention
          → 双码本 O、残差与双码本 MLP
          同时建立 K8/V8、scale、K4 代理和 FP16 保护环
由末位置 logits 产生第一个输出 token
若未触发停止条件，对每个后续生成步骤：
    每层：计算当前 Q/K/V 与 RoPE，追加当前 KV 并更新代理/保护环
          根据当前长度求 P、S
          若形状变化：当前查询初始化读页表
          使用读页表计算选中 token 的混合精度 attention
          当前查询同时生成下一张页表；完成后交换页表
          执行 O 投影、残差和 MLP
    计算最终 logits、选 token、判断停止条件
输出：生成文本，以及完整生成过程的时间和显存记录
```

上述算法描述数学依赖与逻辑顺序，不表示每一行都启动单独 CUDA kernel。实际融合将若干步骤合并，但必须保持对应的数据依赖。

## 10. 误差来源及“接近全量”的含义

### 10.1 仅考虑支持截断时的误差推导

以下推导用于解释误差，**不是已部署的在线停止判据**。假设先固定同一个查询、同一组精确 logits 与 V，只比较全量 softmax 和选中支持集。令全量概率为 $p_j$，选中概率质量为 $\mu=\sum_{j\in\mathcal I}p_j$。当 $0<\mu<1$ 时，式（44）成立；$\mu=1$ 时仅支持截断造成的误差为零：

$$
p_j^{\mathcal I}=p_j/\mu\quad(j\in\mathcal I),\qquad
 o=\mu o_{\mathcal I}+(1-\mu)o_{\mathcal I^c}.
$$

因此有式（45）：

$$
\|o-o_{\mathcal I}\|
=(1-\mu)\|o_{\mathcal I^c}-o_{\mathcal I}\|
\leq 2(1-\mu)V_{\max},
\qquad V_{\max}=\max_j\|v_j\|.
$$

若真的知道 $\mu\geq0.99$，则可得到该范数下 $0.02V_{\max}$ 的绝对误差界。但它不是 1% 的相对输出误差，也不是 99% 的任务准确率。当前代理页分数与固定幂次预算没有给出 $\mu$ 的可验证下界，故不能将式（45）写成实现已经具备的保证。

### 10.2 实际框架还包含其他误差

实际误差还来自权重量化、Q/K/V 量化、INT4 代理排序、排序键粗化、页粒度扩张和一查询滞后。权重量化还会改变查询本身，因此不能直接把单层截断界当成整模型误差界。离线验证选择组合，在线任务评估测量最终影响；两者均不能用单个算子的数值重构误差代替。

## 11. 存储与计算复杂度

### 11.1 权重存储

对 $d_o\times d_i$ 的矩阵，仅两个索引数组和基础联合表占式（46）的存储：

$$
M_W=\frac{d_od_i}{2}+\frac{d_od_i}{2g}+512\quad\text{bytes}.
$$

索引部分每权重为 $4+4/128=4.03125$ bit，矩阵级理想比值约 $16/4.03125=3.97$。若部署配对表、符号、工作区及额外元数据，还需计入对应物理分配。embedding/lm_head 等未量化部分意味着整体显存不会自动下降到 FP16 的四分之一。

### 11.2 KV 存储

完整 FP16 K/V 的逻辑存储为式（47）：

$$
M_{KV}^{16}(n)=4N_\ell H_{kv}nd\quad\text{bytes}.
$$

本方法每 token/head 的 K8/V8 为 $2d$ bytes，两份 FP16 scale 为 4 bytes，K4 代理为 $d/2$ bytes。加上保护环和双页表，主要逻辑存储约为式（48）：

$$
M_{KV}^{\mathrm{ours}}(n)
\approx N_\ell H_{kv}
\left[n(2d+4+d/2)+4C_hd+8S(n)\right].
$$

$8S$ 对应两份 INT32 页索引。该式没有包含全部 query 缓冲、页分数、归约工作区、对齐和静态容量。对 $d=128$，历史 token 主体为 324 bytes/head，而 FP16 K/V 为 512 bytes/head；即使仅约 12.5% token 参与注意力，也不能据此宣称 KV 存储只剩 12.5%。物理分配使用容量上限而非当前 $n$ 时，差别更加明显。

当前实验路径的历史压缩 KV 常驻 GPU，未把未选中页传回 CPU。CPU 冷区分页属于另一运行模式，不能在本轮算法与速度结论中混写。

### 11.3 Decode 计算量与加速条件

完整注意力的 QK 和 PV 主项均随 $n$ 增长，可记为 $O(H_qnd)$。本方法仍需对所有 K4 代理进行路由，其逻辑计算量也是线性的；仅正式 attention 缩减到约 $S(n)b$ 个 token。因此式（49）更准确地描述开销：

$$
\tau_{\mathrm{sparse}}
=\tau_{\mathrm{append}}+\tau_{\mathrm{route}}
+\tau_{\mathrm{attention}}(S(n)b)
+\tau_{\mathrm{merge}}+\tau_{\mathrm{dispatch}}.
$$

低比特路由与 attention 可以部分重叠，实际耗时不一定等于各独立微基准耗时相加。只有减少的 KV 读取与正式 attention 成本超过新增路由及管理开销时，才有净收益。$S/P$ 的倒数不是可直接宣称的实际加速比。

若原始模型某一部分占总时间比例 $f$，仅该部分加速 $s$ 倍，则理想总体加速上限满足式（50）：

$$
S_{\mathrm{total}}\leq\frac1{(1-f)+f/s}.
$$

本方法同时改变权重与 attention 路径，完整收益仍以式（1）的实测为准，不能由某个 kernel 的 3× 或 4× 推算得到。
## 12. 模型和实现范围

Llama-3-8B Instruct 和 Llama-2-13B base 的评测上下文上限分别为 8,192 和 4,096 个 token。8B 的长轨迹实验使用 dynamic RoPE。首次解码或页表形状发生变化时，Llama 使用当前查询和 INT8 键的分数初始化读表。后续代理路由在写表中为下一步选页。Llama 的单请求解码提供按模型优化的内核和兼容内核，均使用相同的权重表示。

Qwen3.5-4B 的文本解码器有 24 层 Gated DeltaNet 和 8 层全局注意力。双码本 W4 用于两类层的线性投影。只有全局注意力层使用 INT8 KV 存储和 INT4 代理路由。Qwen 对页分数直接进行稳定降序排序。DeltaNet 的循环状态保留原精度。

[评测说明](reproduction.zh-CN.md)列出公开入口、任务口径和计时边界。[论文表格](../results/README.md)中分别列出任务质量、分阶段延迟和端到端性能。

## 附录：步骤与代码对应

|文中步骤|当前实现入口|
|---|---|
|校准激活、C/D/E 构建|[prepare.py](../dcqsa/quantization/prepare.py)|
|联合表、scale 选择、误差反馈、中心求解|[quant_core.py](../dcqsa/quantization/backend/quant_core.py)|
|连续 scale NF4 与二阶反馈|[obs_utils.py](../dcqsa/quantization/backend/obs_utils.py)|
|模型级试换与导出|[search_g.py](../dcqsa/quantization/search_g.py)|
|权重推理加载|[runtime.py](../dcqsa/runtime.py)|
|压缩线性层的通用路径|[kernel_model.py](../dcqsa/weights/kernel_model.py)|
|逐样例完整生成、计时与统计|[run.py](../dcqsa/evaluation/run.py)|
|13B 查询适配|[llama.py](../dcqsa/attention/llama.py)|
|页表交换与原生稀疏调用|[ReviewCache](../dcqsa/attention/cache.py)|
|路由及稀疏 CUDA 计算|[fused.cu](../dcqsa/attention/csrc/fused.cu)|

代码中的融合和特定形状优化可能合并上述数学步骤；文中描述的依赖关系和实际表示不随融合而改变。
