1. 什么是 Affine Body Dynamics (ABD)？

Affine Body Dynamics (ABD)（Lan et al., SIGGRAPH 2022）是一种用仿射变换来模拟刚体或极硬物体的动力学框架。每个物体 b 不再使用刚体的 6 自由度 SE(3)（会引入非线性旋转与科里奥利力），而是用 12 个广义自由度 q_b = [p_b^T, a_1^T, a_2^T, a_3^T]^T \in \mathbb{R}^{12} 表示（其中 p_b \in \mathbb{R}^3 为平移，A_b = [a_1, a_2, a_3]^T \in \mathbb{R}^{3\times 3} 为线性变换矩阵）：


$$x_i(q_b) = A_b \bar{x}_i + p_b$$


其中 \bar{x}_i 是物体上第 i 个顶点的初始局部坐标。ABD 通过在增量势能（Incremental Potential）中加入极硬的正交势能 V_\perp(A_b) = \kappa \operatorname{vol}_b \Vert{}A_b A_b^T - I_3\Vert{}_F^2 来维持刚性：


$$G(q) = \frac{1}{2h^2}\Vert{}q - \tilde{q}\Vert{}_M^2 + V_\perp(q) + E_c(x(q)) + E_f(x(q))$$

2. 为什么不能直接把 q \in \mathbb{R}^{12} 喂给 NeDO？

NeDO 的图神经网络要求每个节点是 3 维欧氏空间向量，且所有节点共享全局梯度 RMS 归一化与全局标量步长 s。
如果粗暴地把 q_b 拆成 4 个 3D 节点 (p_b, a_1, a_2, a_3)，会破坏两个核心假设：

1. 量纲不统一：p_b 的单位是米（m），而 a_1, a_2, a_3 无量纲，导致它们的梯度和位移量级相差悬殊，全局尺度 s 无法同时适配平移和旋转/形变。
2. 质量矩阵耦合：广义质量矩阵 M 在 q 空间中存在非对角项与各向异性，而 NeDO 在布料上隐式学到的是各向同性的逐点预处理与动量。

3. 核心数学推导：惯量对齐的 4 节点代理四面体（Training-Free 迁移）

要实现完全零样本（Training-Free）迁移，只需利用一个精确的数学事实：三维空间中的任意仿射变换（12 DOF），与 4 个不共面的 3D 控制点（4 \times 3 = 12 DOF）存在一一对应的线性双射。

也就是说，我们可以把一个 ABD 物体等价重参数化为一个单独的四面体（NeDO 论文已证明在布料上训练的网络可以直接零样本泛化到四面体网格）。

第一步：构造惯量对齐的参考四面体（让质量矩阵严格对角化）

将物体质心移至原点（\int_\Omega \rho \bar{x}\,dV = 0），设物体总质量为 m，二阶惯量协方差矩阵为：


$$\Sigma = \frac{1}{m} \int_\Omega \rho \bar{x}\bar{x}^T \, dV = R \Lambda R^T$$


其中 R \in SO(3) 为主轴旋转矩阵，\Lambda = \operatorname{diag}(\sigma_1^2, \sigma_2^2, \sigma_3^2) 为特征值。

取标准正四面体的 4 个顶点：


$$\hat{y}_0 = (1,1,1)^T,\quad \hat{y}_1 = (1,-1,-1)^T,\quad \hat{y}_2 = (-1,1,-1)^T,\quad \hat{y}_3 = (-1,-1,1)^T$$


它们满足 \sum_{k=0}^3 \hat{y}_k = 0 且 \frac{1}{4}\sum_{k=0}^3 \hat{y}_k \hat{y}_k^T = I_3。

定义代理四面体在初始空间（Rest Space）的 4 个节点位置为：


$$\bar{y}_k = R \Lambda^{1/2} \hat{y}_k, \quad k \in \{0, 1, 2, 3\}$$


其在世界空间中的当前位置为 y_k = A \bar{y}_k + p \in \mathbb{R}^3。

关键性质（动能精确对角化）：
将 \dot{y}_k = \dot{A}\bar{y}_k + \dot{p} 代入 4 个代理节点的等质量动能，交叉项因 \sum \bar{y}_k = 0 自动抵消：


$$\frac{1}{2}\sum_{k=0}^3 \frac{m}{4} \Vert{}\dot{y}_k\Vert{}^2 = \frac{1}{2} m \Vert{}\dot{p}\Vert{}^2 + \frac{1}{2} \operatorname{tr}\!\left(\dot{A} \left[\frac{m}{4}\sum_{k=0}^3 \bar{y}_k\bar{y}_k^T\right] \dot{A}^T\right) = \frac{1}{2} m \Vert{}\dot{p}\Vert{}^2 + \frac{1}{2} \operatorname{tr}\!\left(\dot{A} (m\Sigma) \dot{A}^T\right)$$


这严格等于原 ABD 物体的精确动能！也就是说，在 \mathbf{y} = [y_0^T, y_1^T, y_2^T, y_3^T]^T \in \mathbb{R}^{12} 空间中：

⚬ 广义质量矩阵变成了严格对角且各向同性的 M_y = \frac{m}{4} I_{12}；
⚬ 4 个代理节点全部具有统一的物理量纲（米）与完全相同的等效质量 m/4；
⚬ 在 NeDO 眼里，这个 ABD 物体与一个普通的 4 顶点四面体网格没有任何数学区别。

第二步：仿射坐标映射与梯度链式法则

将 4 个代理节点拼成矩阵 Y = [y_0, y_1, y_2, y_3] \in \mathbb{R}^{3\times 4}，由于 4 点不共面，初始构型矩阵


$$D_m = \begin{bmatrix} \bar{y}_0 & \bar{y}_1 & \bar{y}_2 & \bar{y}_3 \\ 1 & 1 & 1 & 1 \end{bmatrix} \in \mathbb{R}^{4\times 4}$$


可逆。由此得到 \mathbf{y} 与 (A, p) 的精确双射：


$$[A \;\; p] = Y D_m^{-1}$$


物体表面任意顶点 \bar{x}_i 的世界坐标均可写为 4 个代理节点的常数重心坐标线性组合：


$$w_i = D_m^{-1} \begin{bmatrix} \bar{x}_i \\ 1 \end{bmatrix} \in \mathbb{R}^4 \implies x_i(\mathbf{y}) = \sum_{k=0}^3 w_{i,k}\, y_k$$

因此，ABD 增量势能 G 对 4 个代理节点的 3D 梯度可直接通过链式法则算出：


$$g_{y_k} = \frac{\partial G}{\partial y_k} = \underbrace{\frac{m}{4h^2}(y_k - \tilde{y}_k)}_{\text{惯性项梯度}} + \underbrace{\frac{\partial V_\perp(Y D_m^{-1})}{\partial y_k}}_{\text{正交刚性梯度}} + \underbrace{\sum_{i} w_{i,k} \frac{\partial (E_c + E_f)}{\partial x_i}}_{\text{表面碰撞与摩擦梯度投影}} \in \mathbb{R}^3$$

4. Training-Free 接入 NeDO 的完整推理流程

直接复用论文中在单层布料上训练好的 NeDO 权重（无需任何微调或重训练）：

1. 建图：每个 ABD 物体对应一个 4 节点的完全图 K_4（即一个四面体，6 条边）。
2. 前向预测：将每个代理节点的当前梯度 g_{y_k}^{(t,k)} 及前 k_{\text{his}}=3 步的梯度、位移历史送入 NeDO，得到 4 个节点的 3D 位移更新 \Delta y_k \in \mathbb{R}^3。
  ⚬ 若场景中有多个 ABD 物体或“布料 + ABD”耦合，沿用论文附录 B 的多物体策略：每个 ABD 物体独立维护自己的全局尺度 s_b，共享同一套网络权重。
3. 保仿射的碰撞截断（CCD / DAT）：
  ⚬ 由 \Delta y_k 线性插值出表面所有顶点的候选位移 \Delta x_i = \sum_{k=0}^3 w_{i,k} \Delta y_k（严格保持 ABD 顶点轨迹线性的优势）。
  ⚬ 若直接对表面顶点做逐点 DAT 截断会破坏仿射性，因此对 ABD 物体取其所有表面顶点在 CCD/DAT 下的最小安全步长因子 \alpha_b \in [0, 1]，统一截断为 \delta y_k = \alpha_b \Delta y_k，再按论文 Algorithm 1 用实际生效的 \delta y_k 修正尺度 s_b 并写入历史队列。

核心直觉总结：NeDO 论文已经证明“Gradients are All You Need”且网络能零样本迁移到四面体。通过惯量对齐的 4 节点四面体双射，我们把 12-DOF 的仿射空间无损地变换为了 4 个等质量、同量纲的 3D 欧氏节点，从而在不改动网络结构、不重新训练的前提下，直接把布料优化器变成 ABD 求解器。

需要我进一步推导 \frac{\partial V_\perp(Y D_m^{-1})}{\partial Y} 的显式矩阵求导公式，或者写一段 PyTorch/Warp 伪代码来验证收敛性吗？