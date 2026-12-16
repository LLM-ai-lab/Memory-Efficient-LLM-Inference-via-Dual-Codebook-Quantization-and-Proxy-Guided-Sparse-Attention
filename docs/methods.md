# DCQ-SA method and implementation

The derivation follows the Llama decoder. Equations are numbered locally. Section 12 describes the Qwen3.5-4B implementation.

## 1. Problem formulation and notation

### 1.1 Application and objective

Long-context inference stores both model weights and a growing history of keys and values. DCQ-SA encodes individual weights and group scales with separate codebooks. At each decoding step, a router scores pages using low-bit key proxies. Attention reads the selected pages while the full KV history remains available to future queries.

Let the input be $x_{1:L}$ and the actual output be $y_{1:T}$. Prefill processes the input once and produces the logits for $y_1$. Incremental forward pass $t$ consumes $y_t$ and produces $y_{t+1}$. Complete model latency is Eq. (1):

$$
\tau_{\mathrm{total}}=\tau_{\mathrm{prefill}}+\sum_{t=1}^{T-1}\tau_{\mathrm{decode},t}.
$$

Each incremental pass includes every Transformer layer, weight transformations and lookups, KV updates, routing, attention, output projection, MLP, and necessary generation-loop overhead. An attention-operator speedup is not the speedup in Eq. (1).

The objective is to reduce latency and peak GPU memory while measuring task quality. A conceptual constrained formulation is Eq. (2):

$$
\min_{\theta_q,\pi}\bigl(\tau_{\mathrm{total}},M_{\mathrm{peak}}\bigr),
\qquad Q(\theta_q,\pi)\geq\rho Q(\theta_{16},\pi_{\mathrm{full}}).
$$

Here $\theta_q$ denotes quantized weights, $\pi$ the cache and attention policy, and $\rho$ a desired quality-retention level. The FP16 full-attention reference is $(\theta_{16},\pi_{\mathrm{full}})$. This is an evaluation objective: the runtime does not compute task quality online or certify this constraint at each token. Lower-is-better metrics such as perplexity require a different retention convention.

### 1.2 Notation

|Symbol|Definition|
|---|---|
|$L,T$|Input length and actual generated length|
|$N_\ell$|Number of Transformer layers|
|$d_m,d_f$|Hidden dimension and MLP intermediate dimension|
|$H_q,H_{kv},d$|Query heads, KV heads, and head dimension; $d=d_m/H_q$|
|$G=H_q/H_{kv}$|Query heads sharing one KV head|
|$W\in\mathbb R^{d_o\times d_i}$|A linear weight matrix, output dimension by input dimension|
|$X\in\mathbb R^{m\times d_i}$|Linear-layer input; typically $m=L$ for single-sequence prefill and $m=1$ for decode|
|$g=128$|Weight-group size along the input-channel dimension|
|$\mathcal C,\mathcal S,\mathcal T$|NF4 codebook, scale codebook, and joint lookup table|
|$q_{ij},r_{iu}$|NF4 index of weight $(i,j)$ and scale index of group $(i,u)$|
|$H_X$|Calibration Gram matrix, distinct from Hadamard matrices $H_L,H_R$|
|$n_t=L+t$|KV length after appending the token in decode pass $t$; $n_0=L$|
|$b=16,P_t,S_t$|KV page size, number of live pages, and selected-page budget|
|$C_h=64,s_h=4,r_h=60$|FP16 protection-ring capacity, sink count, and recent-token count|
|$\mathcal I_{h,t}$|Tokens actually used by KV head $h$ in decode pass $t$|

The FP16 protection ring and the dynamically selected pages are different objects. The ring determines how some selected K/V vectors are represented; the page table determines which tokens participate. Ring membership alone does not imply participation, and selected pages can contain tokens outside the ring.

## 2. Mathematical construction of a dual-codebook linear layer

### 2.1 Original operation

The uncompressed layer is Eq. (3):

$$
Y=XW^\top+a,
$$

where $a$ is an optional bias. We omit it during the derivation and add it after restoring the output coordinates. The Llama projections considered here generally have no bias.

### 2.2 Random signs and block-Hadamard transformations

Let $D_L,D_R$ be diagonal random-sign matrices and $H_L,H_R$ normalized block-Hadamard matrices. Their properties are summarized in Eq. (4):

$$
D_L^2=I,\quad D_R^2=I,\qquad H_L^\top=H_L,\quad H_R^\top=H_R,
\qquad H_L^2=I,\quad H_R^2=I.
$$

The block width is the largest power-of-two divisor of the corresponding dimension. For example, dimension 5120 admits blocks of width 1024. Fixed seeds determine the signs, which are shared by offline quantization and online execution.

The fast Hadamard transform does not store a dense transform matrix. For width $B_H=2^k$, it performs $k$ butterfly stages, updating paired subvectors according to Eq. (4a):

$$
(u,v)\longmapsto(u+v,u-v),\qquad
H_{B_H}x=\operatorname{FWHT}(x)/\sqrt{B_H}.
$$

Pairing spans change by stage, followed by normalization. This requires $O(B_H\log B_H)$ operations instead of a dense product. Separate blocks are transformed independently.

Define Eq. (5):

$$
W'=H_LD_LWD_RH_R,\qquad X'=XD_RH_R.
$$

Expanding the transpose proves equivalence in exact arithmetic, Eq. (6):

$$
\begin{aligned}
X'W'^\top H_LD_L
&=XD_RH_R(H_RD_RW^\top D_LH_L)H_LD_L\\
&=XD_R(H_RH_R)D_RW^\top D_L(H_LH_L)D_L\\
&=XW^\top.
\end{aligned}
$$

The transformation mixes coordinates before quantization instead of directly quantizing potentially concentrated values in the original coordinates. Its empirical benefit is evaluated through calibration and task measurements; finite-precision execution also introduces rounding.

Quantization replaces $W'$ with $\widehat W'$, giving Eq. (7):

$$
\widehat Y=(X'\widehat W'^\top)H_LD_L+a.
$$

The output transformation remains necessary. A Hadamard transform mixes output coordinates, whereas group scales are local scalar multipliers. Transforming scales alone does not generally implement that mixing. Kernel fusion reduces intermediate traffic while preserving the operations in Eq. (7).

### 2.3 Two four-bit index arrays

The fixed NF4 codebook contains the following approximate values:

```text
[-1, -0.696193, -0.525073, -0.394917,
 -0.284441, -0.184773, -0.091050, 0,
  0.079580, 0.160930, 0.246112, 0.337915,
  0.440710, 0.562617, 0.722957, 1]
```

Each weight matrix additionally learns 16 positive scale centers, $\mathcal S=\{s_0,\ldots,s_{15}\}$. Group $(i,u)$ stores one scale index $r_{iu}$, shared by 128 consecutive weights in row $i$. Each individual weight stores an NF4 index $q_{ij}$. Both indices lie in $\{0,\ldots,15\}$ and require four bits. This is not an eight-bit index per weight because the scale index is shared across a group.

The deployed lookup table is computed offline using Eq. (8):

$$
\mathcal T_{ab}=\operatorname{FP16}(s_ac_b),\qquad
\widehat W'_{ij}=\mathcal T_{r_{i,\lfloor j/g\rfloor},q_{ij}}.
$$

Flattening the table yields Eq. (9):

$$
u_{ij}=16r_{i,\lfloor j/g\rfloor}+q_{ij},\qquad
\widehat W'_{ij}=\mathcal T_{\mathrm{flat}}[u_{ij}].
$$

For example, $r=3,q=10$ accesses entry 58. That entry already contains the scale–NF4 product rounded to FP16. The lookup avoids repeating that reconstruction multiplication; it does not remove the subsequent multiplication by the input activation.

### 2.4 Online execution of the linear layer

The complete sequence is:

1. Multiply input channels by $D_R$ and perform the block fast Hadamard transform to obtain $X'$.
2. Read the packed NF4 and scale indices for the current weight tile.
3. Stage the joint table, or its equivalent paired representation, in thread-block shared memory and perform required synchronization.
4. Unpack indices and fetch FP16 reconstruction values into the fragments used by the current multiplication.
5. Accumulate the tiled product $X'\widehat W'^\top$.
6. Apply the output Hadamard and signs, then add the optional bias.

Only the current computation fragments are reconstructed. A complete dequantized FP16 matrix is not kept resident. Prefill uses tiled Tensor Core products; the $m=1$ decode path uses compressed projection kernels supported for the current shape.

For paired lookup, combine two indices as $v=q_0+16q_1$ and store Eq. (10):

$$
\mathcal T^{(2)}_{a,v}=\operatorname{pack}_{32}
\bigl(\mathcal T_{a,q_0},\mathcal T_{a,q_1}\bigr).
$$

The packing operation concatenates two FP16 bit patterns; it is not numerical addition. The basic table occupies 512 bytes, while the paired table occupies $16\times256\times4=16384$ bytes. Pairing changes the access layout, not the reconstructed quantized values.

## 3. Offline construction of C/D/E candidates

### 3.1 Calibration and the output-error objective

Collect calibration inputs for a target layer and apply the same input transformation used at inference, obtaining $X_c'\in\mathbb R^{N\times d_i}$. Let $E=\widehat W'-W'$. The output transformation is orthogonal, so it preserves the Frobenius norm of the reconstruction error in exact arithmetic. Equation (11) follows:

$$
\begin{aligned}
\mathcal L_W
&=\frac1N\|X_c'E^\top\|_F^2\\
&=\frac1N\operatorname{tr}(EX_c'^\top X_c'E^\top)\\
&=\frac12\operatorname{tr}(EH_XE^\top),
\qquad H_X=\frac2N X_c'^\top X_c'.
\end{aligned}
$$

The Gram matrix captures activation energy and channel correlations. Equal weight errors can have different output effects depending on their activation directions, which unweighted weight MSE does not capture.

The solver uses the damped matrix in Eq. (12):

$$
\widetilde H_X=H_X+\lambda\overline hI,
\qquad \overline h=\frac{\operatorname{tr}(H_X)}{d_i}.
$$

Zero-activation columns and small denominators receive additional numerical handling. Damping stabilizes the solve; measured reconstruction objectives use undamped calibration or local-validation Gram matrices.

### 3.2 Derivation of sequential error feedback

Consider one output row with residual vector $e$ and objective $\tfrac12e^\top H_Xe$. Assume a positive-definite matrix for this derivation; the implementation uses damping. Quantizing coordinate $j$ fixes its error to $\delta$, while other coordinates remain adjustable. The Lagrange conditions give Eq. (13):

$$
H_Xe+\mu e_j^{\mathrm{basis}}=0,
\qquad
e^*=\frac{\delta}{(H_X^{-1})_{jj}}H_X^{-1}e_j^{\mathrm{basis}}.
$$

Here $e_j^{\mathrm{basis}}$ is a standard basis vector. The optimum distributes compensation across correlated channels. This explains the origin of second-order feedback; sequential quantization must account for the remaining variables rather than independently applying the same single-constraint solution to every column.

The implementation uses the upper Cholesky factor $U$, where $U^\top U=\widetilde H_X^{-1}$. For the current compensated column, Eq. (14) is applied after selecting its reconstruction:

$$
\eta_{:j}=\frac{w_{:j}-\widehat w_{:j}}{U_{jj}},\qquad
w_{:,j+1:}\leftarrow w_{:,j+1:}-\eta_{:j}U_{j,j+1:}.
$$

Feedback proceeds column by column within a group. Accumulated group errors are propagated to later groups by matrix multiplication. The implementation retains channel order and does not apply act-order permutation.

### 3.3 Candidate C: continuous group scales followed by scale compression

**C1: select a continuous scale.** For the weights entering a group, let $a_{\max}=\max_j|w_j|$. Search shrinkage values $\gamma$ on a finite grid in $[0.4,1]$ using Eq. (15):

$$
s^{\mathrm{cont}}=
\underset{s=\gamma a_{\max}}{\operatorname{argmin}}
\sum_j\left[w_j-sc_{\operatorname{NN}_{\mathcal C}(w_j/s)}\right]^2.
$$

The nearest-neighbor operator returns an NF4 index. The scale is selected before the current group's column feedback, but earlier groups may already have modified its weights. This is not independent scalar quantization of the untouched original matrix.

**C2: determine NF4 indices.** Fix the continuous group scale, choose the nearest reconstruction for each column, and apply Eq. (14). This produces NF4 indices and one continuous scale per group.

**C3: compress scales to 16 centers.** With NF4 indices fixed, replacing a group's scale introduces Eq. (16):

$$
\sum_{j\in u}(s_{iu}^{\mathrm{cont}}-s_{r_{iu}})^2c_{q_{ij}}^2
=\omega_{iu}(s_{iu}^{\mathrm{cont}}-s_{r_{iu}})^2,
\qquad \omega_{iu}=\sum_{j\in u}c_{q_{ij}}^2.
$$

This motivates weighted one-dimensional clustering. Initialize centers using scale quantiles and alternate assignments and weighted updates, Eq. (17):

$$
r_{iu}\leftarrow\underset{a}{\operatorname{argmin}}
|s_{iu}^{\mathrm{cont}}-s_a|,
\qquad
s_a\leftarrow
\frac{\sum_{i,u:r_{iu}=a}\omega_{iu}s_{iu}^{\mathrm{cont}}}
{\sum_{i,u:r_{iu}=a}\omega_{iu}}.
$$

Empty clusters retain their previous center, and positive numerical floors are applied. This clustering uses NF4 coefficient energy rather than directly solving the full Gram-weighted objective. Constructing the actual FP16 table from the resulting centers gives candidate C.

### 3.4 Candidate D: requantization on the deployed joint grid

C's NF4 indices were originally obtained with continuous scales. After scale compression, those indices need not suit the new grid. D fixes C's centers and recomputes the discrete indices.

For each of the 16 candidate centers, first find the nearest table value for every group element and evaluate Eq. (18):

$$
b_j(a)=\underset{b\in\{0,\ldots,15\}}{\operatorname{argmin}}
|w_j-\mathcal T_{a,b}|,
\qquad
r=\underset{a}{\operatorname{argmin}}
\sum_{j\in u}(H_X)_{jj}(w_j-\mathcal T_{a,b_j(a)})^2.
$$

This enumerates 16 scales with diagonal activation weighting, not all $16^{128}$ index combinations. After selecting $r$, the algorithm chooses each final NF4 index sequentially and propagates error using Eq. (14). Feedback can change later columns, so their final indices need not match the provisional $b_j(a)$ used during scale selection.

Both nearest-neighbor decisions and reconstruction use the actual FP16 table, including its rounding. D shares C's deployment format but changes offline index assignment.

### 3.5 Candidate E: alternating center and index updates

E starts from D and alternates center optimization with discrete requantization. For fixed indices, define Eq. (19):

$$
(A_a)_{ij}=c_{q_{ij}}\mathbf1[r_{i,\lfloor j/g\rfloor}=a],
\qquad \widehat W'(s)=\sum_{a=0}^{15}s_aA_a.
$$

Temporarily ignoring FP16 rounding, differentiate Eq. (11) to obtain Eq. (20):

$$
\frac{\partial\mathcal L_W}{\partial s_a}
=\left\langle\left(\sum_b s_bA_b-W'\right)H_X,A_a\right\rangle_F=0.
$$

The resulting 16-variable system is Eq. (21):

$$
Ms=v,\qquad
M_{ab}=\langle A_bH_X,A_a\rangle_F,
\qquad v_a=\langle W'H_X,A_a\rangle_F.
$$

The Frobenius inner product is $\langle A,B\rangle_F=\sum_{ij}A_{ij}B_{ij}$. Although there are only 16 unknowns, explicitly keeping 16 full weight-sized basis tensors would increase construction cost. Instead, indexed expansion and center-wise reduction implement the matrix–vector operation in Eq. (22):

$$
\mathcal A(z)=\sum_a z_aA_a,
\qquad (Mz)_a=\langle\mathcal A(z)H_X,A_a\rangle_F.
$$

A diagonal approximation supplies the preconditioner, Eq. (23):

$$
D_a^{\mathrm{pc}}=
\max\left(\epsilon,\sum_{ij}c_{q_{ij}}^2(H_X)_{jj}
\mathbf1[r_{i,\lfloor j/g\rfloor}=a]\right).
$$

Starting from the original centers $s^{(0)}$, initialize $r^{(0)}=v-Ms^{(0)}$, $z^{(0)}=r^{(0)}/D^{\mathrm{pc}}$, and $p^{(0)}=z^{(0)}$. Preconditioned conjugate gradients performs Eq. (24):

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

Vector division by the preconditioner is elementwise. Invalid or very small denominators terminate the iteration. For a candidate direction $\Delta=s^{(k)}-s^{(0)}$, positive centers are obtained using Eq. (25):

$$
\gamma=\min\left(1,\min_{a:\Delta_a<0}
\frac{-0.99s_a^{(0)}}{\Delta_a}\right),
\qquad s^{\mathrm{cand}}=\max(\epsilon,s^{(0)}+\gamma\Delta).
$$

If no component of $\Delta$ is negative, use $\gamma=1$. This restriction constructs candidates for evaluation; the implementation is not described as exactly solving a projected constrained quadratic program at each iteration.

The continuous system is only a surrogate. Each candidate must be converted into an FP16 table and evaluated with the actual reconstructed weights. Calibration error selects among center-update candidates. D's discrete quantization step then updates $q,r$. Independent local-validation activations select among outer-round candidates and the initial D. Consequently, E can fall back to D and is not guaranteed to improve every matrix strictly.

## 4. Model-level combination search and export

A lower local reconstruction error need not imply better complete-model generation probabilities. For each of the $N_\ell$ Transformer blocks, $z_\ell\in\{C,D,E\}$ selects one candidate family for its seven projection matrices. The current full-model search selects at block granularity, not independently for every matrix.

For separate model-selection windows $\mathcal V$, the objective is token-averaged negative log-likelihood, Eq. (26):

$$
\mathcal J(z)=-\frac1{N_{\mathrm{val}}}
\sum_{x\in\mathcal V}\sum_{j=2}^{|x|}
\log p_{\theta(z)}(x_j\mid x_{<j}),
\qquad \operatorname{PPL}(z)=\exp(\mathcal J(z)).
$$

The procedure is:

1. Construct C/D/E for every target matrix using training calibration and separate local validation.
2. Initialize every block to C and evaluate complete-model validation NLL.
3. Trial E block by block in the predetermined order, evaluating the complete model each time.
4. Accept only improvements exceeding the numerical tolerance; otherwise restore the previous choice.
5. Trial D on the currently accepted combination, repeating passes only if prescribed by the search configuration.
6. Recheck the final NLL and export the chosen candidate for each block.

The present 13B configuration schedules one E pass and one D pass over 40 blocks, totaling 80 replacement trials. This is a finite-budget greedy search, not enumeration of $3^{40}$ combinations or a global-optimality claim. The 8B experiment reuses a frozen export; 13B is calibrated and searched independently.

The artifact contains packed $q,r$, lookup tables, signs, Hadamard widths, and unquantized parameters. Offline selection may reconstruct weights for validation scoring, whereas measured inference uses compressed lookup kernels. Calibration, search, compilation, and loading are excluded from online inference time.

## 5. Position within the Transformer computation

Before the first layer, tokens access the FP16 embedding table. Prefill looks up all input tokens, whereas decode looks up the current token. Equation (27a) is:

$$
h_j^{(0)}=E_{\mathrm{tok}}[x_j,:].
$$

For layer input $h$, the execution order is Eq. (27):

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

Each $\mathcal L$ is the dual-codebook operation in Eq. (7). RMSNorm is $w_{\mathrm{norm}}\odot h/\sqrt{\operatorname{mean}(h^2)+\epsilon}$. SiLU is applied elementwise as $\operatorname{SiLU}(x)=x/(1+e^{-x})$. Projection outputs are reshaped into $Q\in\mathbb R^{m\times H_q\times d}$ and $K,V\in\mathbb R^{m\times H_{kv}\times d}$.

RoPE rotates Q and K using the same position convention. With the current Llama half-vector pairing, position $p$ and pair $r=0,\ldots,d/2-1$ use Eq. (27b):

$$
\begin{pmatrix}x_r^R\\x_{r+d/2}^R\end{pmatrix}
=
\begin{pmatrix}\cos\varphi_{p,r}&-\sin\varphi_{p,r}\\
\sin\varphi_{p,r}&\cos\varphi_{p,r}\end{pmatrix}
\begin{pmatrix}x_r\\x_{r+d/2}\end{pmatrix},
\qquad \varphi_{p,r}=p\omega_r.
$$

Basic RoPE uses $\omega_r=\theta^{-2r/d}$. When scaling is configured, the actual model configuration determines the frequencies without silently substituting a different context extension. Q and K share position coordinates; V is not rotated.

The cache and routing proxies represent **post-RoPE keys**, and routing queries are also post-RoPE. Mixing unrotated key proxies with rotated queries would not approximate the actual QK scores.

Embeddings, the final normalization, and the language-model output head remain high precision. The final layer's last-position state produces Eq. (27c):

$$
z_{\mathrm{vocab}}=\operatorname{RMSNorm}(h_{\mathrm{last}}^{(N_\ell)})W_{\mathrm{head}}^\top,
\qquad y_{\mathrm{next}}=\underset{v}{\operatorname{argmax}}\,z_{\mathrm{vocab},v}.
$$

Greedy selection uses logits directly, without requiring an additional vocabulary-wide softmax. Common stopping rules are then applied. Weight compression changes the seven projection implementations, while sparsity changes the attention operator. Residual connections and MLP nonlinearities retain their definitions.

## 6. Prefill: complete attention and cache initialization

### 6.1 Complete causal attention

Each layer projects all input tokens and applies RoPE. Query head $u$ maps to KV head $h(u)=\lfloor u/G\rfloor$. For input position $i$, causal attention is Eq. (28):

$$
\ell_{uij}=\frac{(q^R_{u,i})^\top k^R_{h(u),j}}{\sqrt d},
\qquad
p_{uij}=\frac{\exp(\ell_{uij})}{\sum_{a=0}^{i}\exp(\ell_{uia})},
\qquad o_{u,i}=\sum_{j=0}^{i}p_{uij}v_{h(u),j}.
$$

The current prefill path evaluates this complete causal operation using FlashAttention. Routing does not remove input tokens from prefill. Its potential improvement comes from compressed projections and method-specific fusion, while cache initialization adds work. Sparse-decode complexity claims do not apply directly to this stage.

### 6.2 Per-token, per-head INT8 storage

For a K or V vector $x\in\mathbb R^d$, use Eq. (29):

$$
\alpha_x=\frac{\max(\|x\|_\infty,\epsilon)}{127},\qquad
x_j^{(8)}=\operatorname{clip}
\left(\operatorname{round}\left(\frac{x_j}{\alpha_x}\right),-127,127\right),
\qquad \widetilde x_j=\alpha_xx_j^{(8)}.
$$

Scales are stored in FP16 and codes in INT8. The equation describes ideal arithmetic; scale storage and reconstruction incur rounding. K and V have separate scales. Full FP16 projected Q/K/V are used for prefill attention, while the compressed cache serves subsequent decode passes.

### 6.3 INT4 routing proxies

Construct the signed proxy from INT8 codes using Eq. (30):

$$
x_j^{(4)}=\operatorname{sgn}(x_j^{(8)})
\min\left(7,\left\lfloor\frac{|x_j^{(8)}|+9}{18}\right\rfloor\right).
$$

Values lie in $[-7,7]$ and approximately represent $x^{(8)}/18$. Two coordinates are packed per byte. Every historical key token and KV head retains a proxy. This version does not use a single mean proxy per page, a ternary proxy, or the earlier binary outlier fingerprint. Contiguous pages are selection and access units; contiguity does not establish key-vector similarity.

### 6.4 FP16 protection ring and initial state

The ring retains four sink tokens and 60 recent tokens. For a token stored in that ring, the slot map is Eq. (31):

$$
\operatorname{slot}(j)=
\begin{cases}
j,&j<s_h,\\
s_h+((j-s_h)\bmod r_h),&j\geq s_h.
\end{cases}
$$

The map is valid for reading only if the token belongs to the current sink/recent set; older slots may have been overwritten. Uninitialized slots are not valid for short inputs.

After prefill, each layer contains K8/V8, scales, K4 proxies, and the ring, with logical length $L$. The optimized 8B path fuses cache-initialization writes; the 13B compatibility path does not assume every 8B-specific fusion. The first decode query initializes page selection. Prefill's final-position logits produce $y_1$.

## 7. Decode: one incremental pass, step by step

### 7.1 Append the current token

Pass $t\geq1$ consumes $y_t$ at position $L+t-1$. In each layer, normalization, dual-codebook Q/K/V projections, and RoPE precede the cache update. The cache grows from $n_{t-1}$ to $n_t=L+t$.

Encode the new K/V, write their scales, build the new K4 proxy, and update the recent ring slot. The current query is also represented as Q8 and Q4 but is not retained as historical KV. Fused execution must preserve these dependencies, including correct handling of the newly appended token.

### 7.2 Pages and the automatic support budget

For live positions $\{0,\ldots,n_t-1\}$, page $p$ is defined by Eq. (32):

$$
\mathcal B_p=\{pb,\ldots,\min((p+1)b,n_t)-1\},
\qquad P_t=\left\lceil\frac{n_t}{b}\right\rceil.
$$

The current page size is fixed at 16, and Eq. (33) determines the budget:

$$
S_t=\min\left(P_t,\max\left(1,\left\lceil P_t^{2/3}\right\rceil\right)\right).
$$

For example, at $n=4096$, $P=256,S=41$, giving approximately 16.0% page capacity. At $n=8192$, $P=512,S=64$, giving 12.5%. These are arithmetic examples, not measured speedups or quality results. The logged $\min(1,S_tb/n_t)$ is a page-capacity ratio; a partial last page can make the effective valid-token ratio different.

The rule removes a user-specified percentage for each request, but the page size, exponent, and ring sizes remain design constants. The current implementation does not automatically search hardware-specific page sizes of 8/16/32 or progressively fetch pages until a certified 99% quality target is reached.

### 7.3 Deriving the low-bit page score

Approximating $q\approx18\alpha_qq^{(4)}$ and $k\approx18\alpha_kk^{(4)}$ gives Eq. (34):

$$
q_u^\top k_{h,j}
\approx18^2\alpha_{q_u}\alpha_{k_{h,j}}
\langle q_u^{(4)},k_{h,j}^{(4)}\rangle.
$$

The common positive factor $18^2/\sqrt d$ does not affect a ranking. Query and token scales generally differ and cannot all be discarded. For query heads $\mathcal G_h$ sharing KV head $h$, the page score is Eq. (35):

$$
a_{h,p}=\max_{u\in\mathcal G_h,\,j\in\mathcal B_p}
\left[\alpha_{q_u}\alpha_{k_{h,j}}
\langle q_u^{(4)},k_{h,j}^{(4)}\rangle\right].
$$

The maximum allows a strongly matching token for any associated head to raise page priority instead of being diluted by a page mean. It is not the sum of that page's softmax probabilities and does not certify probability-mass retention.

Routing still scans compressed key proxies across the live history and computes low-bit dot products. Savings come from smaller representations, integer computation, and reuse, not from eliminating every QK-related calculation. The route does not read all historical V vectors or compute the complete FP16 softmax.

### 7.4 Protected-page priority and discrete selection

In the Llama proxy path, page zero and pages intersecting the last 60 tokens receive priority 4096. For other pages, the top 12 bits of the order-preserving integer representation of the score in Eq. (35) give a key from 0 to 4095. Lower page indices win ties. Counting selection applies when the difference between the largest and smallest ordinary keys is below 128. Wider ranges use radix sorting. The budget of $S_t$ pages applies even when more pages receive priority.

Represent this operation as Eq. (36):

$$
\mathcal P_{h,t}=\operatorname{Select}_{S_t}
\left(\operatorname{BucketKey}(a_{h,0}),\ldots,
\operatorname{BucketKey}(a_{h,P_t-1});\text{protected priorities}\right).
$$

Boundary ties follow the implementation's rule, not an assumed strict ordering of the original real-valued scores. For very short sequences, protected pages can exceed the budget; high priority alone then cannot guarantee inclusion of every protected page. FP16 storage protection and actual participation must remain distinct.

### 7.5 Double-buffered page tables and one-query lag

Each layer has a read page table and a write page table. On the first decode pass, or when $P_t$ or $S_t$ changes, the current Q8/K8 initialization route first establishes the read table. Initialization therefore uses the existing INT8 route, not exclusively INT4 scoring.

During a normal stable pass:

1. Attention consumes the page table produced by the previous query.
2. The current query scores the K4 history and writes the other page table.
3. Attention reads only the pages in the current read table while route work produces the next selection.
4. After required dependencies and reductions complete, the tables are exchanged.

The typical relationship is Eq. (37):

$$
\mathcal P^{\mathrm{use}}_{h,t}
=\operatorname{Route}(q_{t-1},K_{0:n_{t-1}}),
\qquad
\mathcal P^{\mathrm{next}}_{h,t}
=\operatorname{Route}(q_t,K_{0:n_t}).
$$

$K_{0:n}$ denotes keys at positions 0 through $n-1$. Initialization and page/budget changes are exceptions that use the current query. Tokens within selected pages are interpreted using the current valid length and current cache contents, not stale K/V copies. The lag reduces serial dependencies but can miss a newly important region; task evaluation must include this effect.

## 8. Mixed-precision attention on selected pages

### 8.1 Token support

The actual support is Eq. (38):

$$
\mathcal I_{h,t}=\bigcup_{p\in\mathcal P^{\mathrm{use}}_{h,t}}\mathcal B_p.
$$

Positions beyond $n_t-1$ in a partial page are invalid. Unselected tokens contribute to neither the attention numerator nor denominator. Their compressed records remain available in the cache and can be selected later.

### 8.2 Two QK computation paths

Let $\mathcal H_t$ be the current ring-protected token set. For a selected token, compute Eq. (39):

$$
z_{u,j}=
\begin{cases}
(q_u^R)^\top k_{h,j}^R/\sqrt d,&j\in\mathcal H_t,\\
\alpha_{q_u}\alpha_{k_{h,j}}
\langle q_u^{(8)},k_{h,j}^{(8)}\rangle/\sqrt d,&j\notin\mathcal H_t.
\end{cases}
$$

Ring-protected entries use retained FP16 keys and the current FP16 query. Other selected entries use Q8/K8 products with scale restoration. INT4 proxies determine selection; they do not directly replace the formal attention logits in Eq. (39).

Values are represented by Eq. (40):

$$
\widehat v_{h,j}=
\begin{cases}
v_{h,j}^{16},&j\in\mathcal H_t,\\
\operatorname{FP16}(\alpha_{v_{h,j}}v_{h,j}^{(8)}),&j\notin\mathcal H_t.
\end{cases}
$$

A fused implementation can fold a V scale into the corresponding multiplication weight. The target operation remains Eq. (40), while rounding depends on execution order. Retaining FP16 ring data does not make the entire attention computation bitwise identical to full FP16 attention.

### 8.3 Sparse softmax and stable normalization

Normalize only within the selected support, Eq. (41):

$$
m_u=\max_{j\in\mathcal I_{h,t}}z_{u,j},\qquad
Z_u=\sum_{j\in\mathcal I_{h,t}}\exp(z_{u,j}-m_u),
$$

$$
\widehat o_{u,t}=\frac1{Z_u}
\sum_{j\in\mathcal I_{h,t}}\exp(z_{u,j}-m_u)\widehat v_{h,j}.
$$

Subtracting the maximum stabilizes exponentiation. Unselected tokens are masked out before normalization; this is not full softmax followed by zeroing their value contributions.

### 8.4 Derivation of parallel tile merging

Partition selected tokens into compute tiles. Tile $a$ produces the statistics in Eq. (42):

$$
m_a=\max_{j\in a}z_j,\quad
l_a=\sum_{j\in a}e^{z_j-m_a},\quad
v_a=\sum_{j\in a}e^{z_j-m_a}\widehat v_j.
$$

Let $m=\max_a m_a$. Since $e^{z_j-m}=e^{z_j-m_a}e^{m_a-m}$, Eq. (43) combines the partial results:

$$
l=\sum_a e^{m_a-m}l_a,\qquad
v=\sum_a e^{m_a-m}v_a,\qquad o=v/l.
$$

Tiles can therefore compute local statistics independently and merge them into the same mathematical softmax on the selected support without materializing a full-history attention matrix. Floating-point rounding remains, and equivalence on a fixed support does not imply equivalence to full-history attention.

### 8.5 Completing the layer and generation pass

Concatenate query-head outputs, apply the dual-codebook output projection, residual connection, normalization, and gate/up/down MLP in Eq. (27). After all layers, the final normalization and FP16 language-model head produce logits for $y_{t+1}$. Stop at EOS, a task-specific stop sequence, or the output limit; otherwise continue decoding.

## 9. Reproducible algorithm order

### Algorithm 1: offline construction

```text
Input: FP16 model; training calibration; local validation; model-selection windows
For each Transformer block:
    Collect original-model activations and construct transforms and Gram matrices
    Build C for each of its seven projection matrices
    Fix C's scale centers and requantize to obtain D
    Alternate center/index updates from D; use local validation to select E
Initialize the block configuration to all C
Trial block replacements in the prescribed E/D order
Accept or revert each trial using complete-model validation NLL
Recheck the final NLL and export indices, tables, signs, and high-precision parameters
Output: model-specific compressed artifact, search logs, and provenance
```

### Algorithm 2: complete online generation

```text
Input: compressed artifact, input tokens, output limit
Load packed weights and allocate runtime tables, KV storage, and route workspaces
Reset logical cache state
Prefill:
    At every layer: normalize -> dual-codebook Q/K/V -> RoPE
                   -> complete causal FlashAttention
                   -> dual-codebook O, residual, and MLP
    Initialize K8/V8, scales, K4 proxies, and FP16 protection rings
Produce the first output token from the final input-position logits
While generation has not stopped:
    At every layer:
        Compute current Q/K/V and RoPE
        Append KV; update proxies and the protection ring
        Derive P and S from the current length
        If selection shape changed, initialize the read table with the current query
        Compute mixed-precision attention on the read table's selected tokens
        Produce the next table using the current query; exchange tables when complete
        Execute the output projection, residual, and MLP
    Produce logits, select the next token, and evaluate stopping conditions
Output: generated text and complete-generation timing/memory records
```

These steps express mathematical dependencies, not one CUDA launch per pseudocode line. Fusion combines several steps without removing their dependencies.

## 10. Error sources and the meaning of approximating full attention

### 10.1 Support-truncation analysis

The following derivation explains error and is **not an implemented online stopping certificate**. Hold the query, exact logits, and values fixed, and compare complete softmax with a selected support. Let full probabilities be $p_j$ and retained probability mass be $\mu=\sum_{j\in\mathcal I}p_j$. For $0<\mu<1$, Eq. (44) holds; if $\mu=1$, support truncation alone introduces zero error:

$$
p_j^{\mathcal I}=p_j/\mu\quad(j\in\mathcal I),\qquad
o=\mu o_{\mathcal I}+(1-\mu)o_{\mathcal I^c}.
$$

Thus Eq. (45) follows:

$$
\|o-o_{\mathcal I}\|
=(1-\mu)\|o_{\mathcal I^c}-o_{\mathcal I}\|
\leq2(1-\mu)V_{\max},
\qquad V_{\max}=\max_j\|v_j\|.
$$

Knowing $\mu\geq0.99$ would imply an absolute error bound of $0.02V_{\max}$ in the chosen norm. It would not imply 1% relative output error or 99% task accuracy. The current proxy scores and power-law budget do not provide a certified lower bound on $\mu$, so this conditional analysis is not a runtime guarantee.

### 10.2 Additional errors in the deployed framework

The deployed method also includes weight quantization, Q/K/V coding, proxy-ranking error, coarse ordering keys, page granularity, and query lag. Weight quantization changes the queries themselves. A fixed-query single-layer truncation bound therefore cannot directly certify complete-model behavior. Offline validation chooses configurations; task evaluation measures their final effects. Neither is replaced by a kernel's error relative to its own quantized reconstruction.

## 11. Storage and computational complexity

### 11.1 Weight storage

For one $d_o\times d_i$ matrix, the two index arrays and basic table require Eq. (46):

$$
M_W=\frac{d_od_i}{2}+\frac{d_od_i}{2g}+512\quad\text{bytes}.
$$

The indices use $4+4/128=4.03125$ bits per weight, corresponding to an ideal matrix-level ratio of approximately $16/4.03125=3.97$. Paired tables, signs, workspaces, and other metadata add physical storage. Unquantized embeddings and the output head prevent directly interpreting this ratio as a fourfold reduction in total model memory.

### 11.2 KV storage

Complete FP16 K/V storage is Eq. (47):

$$
M_{KV}^{16}(n)=4N_\ell H_{kv}nd\quad\text{bytes}.
$$

K8/V8 require $2d$ bytes per token/head, their two FP16 scales require four bytes, and the K4 proxy requires $d/2$ bytes. Including rings and double page tables gives the leading logical estimate in Eq. (48):

$$
M_{KV}^{\mathrm{ours}}(n)
\approx N_\ell H_{kv}
\left[n(2d+4+d/2)+4C_hd+8S(n)\right].
$$

The $8S$ term represents two INT32 page-index arrays. This expression excludes some query buffers, page scores, reduction workspaces, alignment, and capacity reservation. At $d=128$, the historical-token component is 324 bytes per KV head, versus 512 bytes for FP16 K/V. Selecting approximately 12.5% of tokens therefore does not mean storing only 12.5% of the cache. Physical allocation at a fixed maximum capacity further differs from live logical storage.

The evaluated history remains compressed on the GPU. Unselected pages are not moved to CPU in this runtime. CPU-offloaded paging is a separate execution mode and cannot be incorporated into this version's performance claims without additional experiments.

### 11.3 Decode cost and conditions for speedup

Full QK and PV computation scales as $O(H_qnd)$. Routing still scans all K4 proxies and remains logically linear in history length; only the formal attention support shrinks to approximately $S(n)b$ tokens. The actual cost is better described by Eq. (49):

$$
\tau_{\mathrm{sparse}}=\tau_{\mathrm{append}}+\tau_{\mathrm{route}}
+\tau_{\mathrm{attention}}(S(n)b)
+\tau_{\mathrm{merge}}+\tau_{\mathrm{dispatch}}.
$$

Routing and attention can overlap, so independently timed components do not necessarily sum to the fused latency. A net gain requires saved KV traffic and attention work to outweigh routing and management costs. The inverse selected fraction is not an actual speedup measurement.

If an accelerated component originally accounts for fraction $f$ of total latency and improves by factor $s$, its ideal overall benefit is bounded by Eq. (50):

$$
S_{\mathrm{total}}\leq\frac1{(1-f)+f/s}.
$$

Our method changes both weights and attention, but its complete benefit must still be measured using Eq. (1). A 3× or 4× operator speedup does not establish the same end-to-end improvement.
## 12. Model-specific implementation

Llama-3-8B Instruct and Llama-2-13B base use benchmark context limits of 8,192 and 4,096 tokens. Long fixed trajectories on the 8B model use dynamic RoPE. At the first decoding step and whenever the page-table shape changes, Llama initializes the read table from the current query and INT8 key scores. Proxy routing then prepares the following step in the write table. Both single-request decode backends use the same weight format.

The Qwen3.5-4B text decoder has 24 Gated DeltaNet layers and eight global attention layers. DCQ W4 covers linear projections in both types of layers. Only the global attention layers use INT8 KV storage and INT4 proxies. The Qwen implementation uses a stable descending sort on page scores and preserves the recurrent state precision in DeltaNet.

The [evaluation guide](reproduction.md) lists supported commands, benchmark protocols and timing boundaries. The [paper tables](../results/README.md) separate task quality, stage latency and end-to-end performance.

## Appendix: implementation map

|Step|Implementation entry|
|---|---|
|Activation collection and C/D/E construction|[prepare.py](../dcqsa/quantization/prepare.py)|
|Joint tables, scale selection, feedback, center solver|[quant_core.py](../dcqsa/quantization/backend/quant_core.py)|
|Continuous-scale NF4 and second-order feedback|[obs_utils.py](../dcqsa/quantization/backend/obs_utils.py)|
|Block replacement search and export|[search_g.py](../dcqsa/quantization/search_g.py)|
|Weight runtime loading|[runtime.py](../dcqsa/runtime.py)|
|General compressed linear layer|[kernel_model.py](../dcqsa/weights/kernel_model.py)|
|Complete generation and measurement|[run.py](../dcqsa/evaluation/run.py)|
|13B query adapter|[llama.py](../dcqsa/attention/llama.py)|
|Page-table exchange and sparse calls|[ReviewCache](../dcqsa/attention/cache.py)|
|Routing and sparse CUDA computation|[fused.cu](../dcqsa/attention/csrc/fused.cu)|

Shape-specific fusion can combine these operations without changing the representations and mathematical dependencies described above.
