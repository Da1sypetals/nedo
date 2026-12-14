# Neural Deformable Optimizer

Jingyu Zhou* Dalian University of Technology zhoujingyu04@mail.dlut.edu.cn Chenyang Zhou* Dalian University of Technology



cyzhou@mail.dlut.edu.cn

Junjie Cao† Dalian University of Technology jjcao@dlut.edu.cn Miles Macklin NVIDIA mmacklin@nvidia.com Anka He Chen† NVIDIA ankachan92@gmail.com ankac@nvidia.com





<div style="text-align: center;"><img src="imgs/img_in_image_box_117_545_1097_997.jpg" alt="Image" width="79%" /></div>


<div style="text-align: center;">Figure 1. Our method learns single-layer garment dynamics driven by human motion without supervision (left) and generalizes to diverse unseen scenes (right) while guaranteeing efficient, robust, and penetration-free simulation.</div>


## Abstract

We introduce Neural Deformable Optimizer (NeDO), a learned iterative solver for cloth simulation. It is capable of iteratively minimizing the incremental potential of implicit Euler, so numerical techniques such as penetration truncation can be interleaved with the learned iterations to achieve robust and penetration-free simulation. NeDO is built on a graph neural network that takes the simplest information, the current gradient of the potential and a short history of previous gradients and updates, and outputs the vertex position update of one optimization step. NeDO is trained fully unsupervised, without a teacher solver or simulation data: the incremental potential itself is the training loss.

 Compared with traditional numerical solvers, NeDO reaches a residual two orders of magnitude lower than VBD and four orders lower than Newton in the same wall-clock time, and runs faster than real-time on a two-layer outfit with 45K triangles on a single commodity GPU. In our tests, NeDO is also far less sensitive than traditional solvers to high mesh resolution, stiffness ratio, and mass ratio, and is stable under extreme deformation. Unlike learned one-shot simulators, which cannot be iterated to convergence and accumulate hundreds to thousands of intersections per frame, NeDO completes the same se-

*Equal contribution. †Corresponding author.

1

<div style="text-align: center;"><img src="imgs/img_in_image_box_114_140_591_328.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 2. Comparison of ContourCraft [19], SENC [33], and NeDO under violent motion. ContourCraft and SENC, both learning-based cloth simulators, exhibit noticeable interpenetration artifacts, whereas NeDO effectively avoids such artifacts.</div>


quences with zero intersections. Since every iterate is an ordinary optimization state, more iterations buy more accuracy: a small budget runs fast, and a sufficient budget reaches numerical convergence.

With only around 110K parameters, NeDO is trained only on a small amount of single-layer garment data, and takes less than 2 hours on a single commodity GPU to converge. NeDO generalizes to multi-layer garments and diverse unseen scenarios, including new energy formulations, volumetric objects and robotic manipulation tasks, while remaining penetration-free.

## 1. Introduction

Learned cloth simulators have been a popular topic in physical AI, with applications in virtual try-on [46, 47], body-driven garment animation [18, 19, 33, 48], and robotic cloth manipulation [13, 34, 58, 59]. Despite these successes, they still have shortcomings: they are neither accurate nor robust in contact. Trained networks predict the next frame directly [18, 19, 33, 45], and the result drifts from the physical solution, penetrates the body and itself, and breaks down on long or violent motion, as shown in Fig. 2.

The cause is the one-shot formulation. It has no way to spend more compute for more accuracy. Numerical safeguards that keep classical solvers stable, which usually interleave with solver iterations, have nowhere to attach. In those methods, penetration-prevention is either handled by intersection loss [19, 33] without a penetration-free guarantee, or bolted on afterwards, as a post-process of continuous collision detection (CCD) based collision filtering [59], and in our tests all those methods still leak intersections or fail outright on challenging scenes (Tab. 1, Fig. 21).

We make the learned solver an iterative optimizer instead. Neural Deformable Optimizer (NeDO) is a graph neural network that, given gradients of the incremental potential of implicit Euler and the previous update, predicts one update of the vertex positions; the update is applied and the network is called again on the updated state. With enough iterations, the residual keeps decreasing and the solver converges (Fig. 24). Because every iterate is an ordinary optimization state, the truncation of Divide and Truncate (DAT) [11] can be applied after every step, keeping the cloth penetration-free without locking it (Fig. 3). The iteration budget is set at run time, and the network is trained without a teacher solver or simulation data: the incremental potential is the loss.



The only physical properties NeDO reads from the scene are gradients of the incremental potential of the current and previous iterations. No other physical properties such as mass, material, positions, deformation or Hessians are passed to the neural network. This not only greatly reduces the complexity of the network (with only 113,574 learnable parameters) but also gives us a unique advantage: the energy and force formulations that are not visible in the network can be directly supported without changing or retraining it. Nor is the network tied to the size or type of the discretization: gradients live on vertices, so the same network runs on any mesh, of triangles or tetrahedra. The right of Fig. 1 shows our network can extend to fundamentally new energy formulas (such as stitching, plasticity, even volumetric elastic bodies) and new assets and scenes it was never trained on.

NeDO behaves like a real iterative solver rather than a surrogate. It minimizes the same objective as traditional primal solvers for implicit Euler, such as Newton's method or VBD [9], so the usual notions of residual and convergence apply to it unchanged. In the same wall-clock time it reaches a residual two orders of magnitude lower than VBD and four orders lower than Newton-CG (Fig. 24); at the same time step it runs several times faster than VBD and two orders of magnitude faster than GIPC (Tab. 1). Traditional solvers each have a characteristic weakness: local solvers converge slowly at high mesh resolution due to slow information propagation, global solvers are expensive per iteration and prone to numerical instability under extreme deformation, primal solvers struggle with high stiffness ratios, and dual solvers with high mass ratios. In our tests, NeDO is far less sensitive to these factors (Sec. 4.5), and it recovers from extreme deformation such as a fully flattened mesh (Fig. 18). NeDO is, to our knowledge, the first learned optimizer that remains penetration-free under body and self contact: prior learned optimizers [12, 53] target smooth energies on regular grids, where contact is at most a soft repulsion term, whereas cloth contact brings a nonsmooth energy, an active set that changes every iteration, and a hard penetration-free requirement.

Our contributions are:

• a learned iterative solver for cloth that converges to the implicit Euler solution, matching Newton's method at a fraction of the cost;

• penetration-free simulation by interleaving DAT trunca-

2

tion with the learned iterations;

• a network that reads only gradients and the previous update, so new forces such as stitching, plasticity and volumetric elasticity energies enter through the gradient without changing the architecture or retraining;

• generalization from single-layer training garments to multi-layer garments, unseen materials, cloth–object interaction, robotic manipulation, and volumetric elastic bodies;

• robustness, in our tests, to the characteristic weaknesses of traditional solvers: high mesh resolution, stiffness ratio, mass ratio, and extreme deformation.

## 2. Related Work

Solvers for implicit Euler. Implicit Euler steps cloth by minimizing an incremental potential [4, 7, 35]. Solvers are primal (updating positions) or dual (constraint forces), and global (a system over the whole mesh) or local (one vertex or constraint at a time). Global primal solvers include Newton's method, IPC [23, 30, 31], projective dynamics [7] and L-BFGS [35]; local primal solvers include Jacobi and Chebyshev-accelerated gradient descent [54, 55] and block coordinate descent [9, 28]. Global dual solvers are common in rigid-body dynamics [3, 16, 39, 52]; local dual solvers include position-based dynamics [38, 42]. Primal/dual descent [40] and AVBD [15] mix primal and dual updates.

Surrogate models. A first family of learned simulators amortizes the solution for one object. Pose-conditioned garment models learn the deformation of a specific garment [5, 6, 43, 48], neural fields are fitted to a single scene or instance [24, 60], and neural subspace methods learn the reduced dynamics of a given asset [14, 20]. Their inputs and outputs are tied to the dimensionality of the training asset, so a new garment or mesh requires retraining.

Mesh-based one-shot simulators. Graph networks and transformers that operate on the mesh itself are not tied to a single garment, trained either on simulated trajectories [32, 45, 59] or with physics-based self-supervision [18, 19, 33]. They still predict the frame in one pass. Once trained, their accuracy cannot be improved at inference: there is no residual to monitor, and more compute does not buy a better solution.

Learned optimizers. A network can instead keep the solver loop and learn only its update rule [1]. For PDEs, learned components have been inserted into classical solvers [17, 21, 25] or trained to drive physics-informed optimization [29]. Metamizer [53] predicts updates from the gradient history for several physical systems, including cloth on a regular grid, and FNOPT [12] iterates on cloth accelerations with a Fourier neural operator on rectangular grids. All of them optimize smooth energies without contact or a penetration-free guarantee. NeDO operates on irregular meshes with inter-object and self contact, and stays

<div style="text-align: center;"><img src="imgs/img_in_image_box_628_135_1107_432.jpg" alt="Image" width="39%" /></div>


<div style="text-align: center;">Figure 3. Comparison of ContourCraft [19], VBD [9], and NeDO integrated with CCD and DAT [11]. ContourCraft is a mesh-based one-shot simulator and VBD is a traditional primal solver.</div>


penetration-free.

Penetration-free contact. Traditional methods stay penetration-free by filtering every solver iteration, with CCD and impact zones [8], barrier potentials [30, 31], conservative displacement bounds [10, 26, 27, 56, 57], or DAT truncation [11], so the solver continues from the filtered state. One-shot simulators cannot do this: there is no solver iteration to filter. They treat collision as a training loss [5, 18, 19, 33, 48] or correct the prediction afterwards [51, 59, 60], which reduces intersections but does not eliminate them (Tab. 1). A geometric filter can also be applied once to a one-shot prediction, but the displacement it removes is never recovered: the cloth locks where the filter stopped it (Fig. 3).

NeDO truncates after every iteration and the next iteration starts from the truncated state, so the cloth keeps moving toward the solution without locking.

## 3. Methodology

We represent cloth as a triangular mesh  \( \mathcal{M} = (\mathcal{V}, \mathcal{E}, \mathcal{T}) \). At time step  \( t \), the vertex positions and velocities are denoted by  \( \mathbf{X}^t, \mathbf{V}^t \in \mathbb{R}^{3 \times N} \), respectively, where  \( N = |\mathcal{V}| \) is the number of vertices. We formulate cloth dynamics as the minimization of an incremental potential:

 \[ \begin{aligned}{\mathbf{X}^{t+1}}&{{}=\operatorname{arg}\min _{\mathbf{X}}G(\mathbf{X})}\\ {}&{{}=\operatorname{arg}\min _{\mathbf{X}}\left[\frac{1}{2h^{2}}\|\mathbf{X}-\mathbf{Y}\|_{M}^{2}+E(\mathbf{X})\right],}\\ \end{aligned} \] 

(1)

where  \( h \) is the simulation time step size,  \( \mathbf{Y} = \mathbf{X}^t + h\mathbf{V}^t + h^2\mathbf{a}_g \) is the inertial prediction with gravitational acceleration  \( \mathbf{a}_g \),  \( \|\cdot\|_M \) denotes the mass-weighted norm, and  \( E(\mathbf{X}) \) includes the stable Neo-Hookean energy [50] without the logarithmic term for triangle elasticity, a hinge-angle-based bending energy, and contact and friction terms defined in Sec. 3.2.

3

<div style="text-align: center;"><img src="imgs/img_in_image_box_126_142_1106_345.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 4. Schematic overview of applying our Neural Deformable Optimizer. Besides the current gradient, the network reads the gradients and the applied updates of the last k his iterations.</div>


### 3.1. Neural Deformable Optimizer

We present Neural Deformable Optimizer, hereafter referred to as NeDO. It predicts nodal displacements, which are then used to update the cloth iteratively:

 \[ \mathbf{X}^{t,(k+1)}=\mathbf{X}^{t,(k)}+\Delta\mathbf{X}^{t,(k)}. \] 

(2)

Each time step starts from  \( \mathbf{X}^{t,(0)} \) given by the adaptive initialization of VBD [9], which scales the gravity term of the inertial prediction per vertex by how much that vertex accelerated along gravity in the previous step. After  \( K \) iterations, we set  \( \mathbf{X}^{t+1} = \mathbf{X}^{t,(K)} \) and advance to the next time step. See Fig. 4 for an overview.

#### 3.1.1. Gradients are All You Need

NeDO builds on graph neural networks. Consider the cloth mesh  \( \mathcal{M} \) as a graph with nodes  \( \mathcal{V} \) and edges  \( \mathcal{E} \). The network reads the current gradient together with a history window of the last  \( k_{\text{his}} \) iterations. We define node features as

 \[ \mathbf{f}_{i}^{t,(k)}=\left(\mathbf{g}_{i}^{t,(k)},\underbrace{\mathbf{g}_{i}^{t,(k-1)},\dots,\mathbf{g}_{i}^{t,(k-k_{\mathrm{his}})}}_{\mathrm{previous~gradients}},\right.\\\left.\underbrace{\Delta\mathbf{x}_{i}^{t,(k-1)},\dots,\Delta\mathbf{x}_{i}^{t,(k-k_{\mathrm{his}})}}_{\mathrm{previous~updates}}\right), \] 

(3)

where  \( g_i^{t,(k)} = \nabla_{\mathbf{x}_i} G(\mathbf{X}^{t,(k)}) \) is the gradient of the incremental potential and  \( \Delta \mathbf{x}_i^{t,(k-j)} \) is the update displacement applied  \( j \) iterations ago. The gradient is the only physical information we read from the scene. The history length  \( k_{\text{his}} \) is a hyperparameter of the network: each additional iteration of history adds six input channels and changes only the first layer. We use  \( k_{\text{his}} = 3 \) (Sec. 4.6). We normalize all gradients in the window with the same root-mean-square (RMS) value of the current gradient over the entire mesh, preserving the relative magnitudes of current and previous gradients, and divide all previous updates by the previous scale  \( s^{t,(k-1)} \) defined below. A shared multilayer perceptron (MLP) maps each node feature vector to a latent representation:

 \[ v_{i}^{t,(k)}=\mathrm{MLP}_{\mathbf{f}\to v}(\mathbf{f}_{i}^{t,(k)}). \] 

(10)

(4)

We update the node representations by aggregating features from neighboring nodes:

 \[ v_{i}^{t,(k)}=v_{i}^{t,(k)}+\mathrm{MLP}_{\mathcal{N}\to v}\left(\frac{1}{|\mathcal{N}(i)|}\sum_{j\in\mathcal{N}(i)}v_{j}^{t,(k)}\right) \] 

(5)

where N(i) is the neighborhood of node i.

We decompose the displacement in Eq. (2) into a scale and a direction:

 \[ \Delta\mathbf{x}_{i}^{t,(k)}=s^{t,(k)}\cdot\mathbf{d}_{i}^{t,(k)}, \] 

(6)

and predict them separately.

The direction head predicts an update direction for each node:

 \[ \mathbf{d}_{i}^{t,(k)}=\mathrm{MLP}_{v\to\mathbf{d}}(\mathrm{LayerNorm}(v_{i}^{t,(k)})). \] 

(7)

The scale head uses mean pooling over node features to predict a multiplicative adjustment to the scale from the previous iteration:

 \[ \begin{aligned}{l^{t,(k)}}&{{}=\operatorname{MLP}_{v\to l}\left(\frac{1}{|\mathcal{V}|}\sum_{i\in\mathcal{V}}v_{i}^{t,(k)}\right),}\\ {s^{t,(k)}}&{{}=s^{t,(k-1)}\exp \Bigl(l^{t,(k)}\Bigr).}\\ \end{aligned} \] 

(8)

At the first time step,  \( s^{0,(-1)} = 10^{-4} \) and all history entries are zero,  \( \mathbf{g}_{i}^{0,(-j)} = \Delta\mathbf{x}_{i}^{0,(-j)} = \mathbf{0} \) for  \( j = 1,\ldots,k_{\mathrm{his}} \); later time steps carry these over from the previous one. The resulting candidate displacement update for nodes is given by

 \[ \Delta\mathbf{X}^{t,(k)}=s^{t,(k)}\mathbf{d}^{t,(k)}. \] 

(9)

### 3.2. Collision Handling

We handle collisions using a cubic contact energy defined over vertex–triangle and edge–edge pairs. For each contact pair p, the energy is given by where  \( d_{p} \) denotes the distance between the two primitives,  \( r_{c} \) is the contact activation distance, and  \( k_{c} \) is the penalty weight. For friction, we take the normal load  \( N_{p} = |\partial E_{p}/\partial d_{p}| \) and use a smoothed Coulomb potential  \( E_{f,p} \) with details provided in the appendix. The total contact and friction energies,  \( E_{c} \) and  \( E_{f} \), are obtained by summing over all active pairs.

 \[ E_{p}=k_{c}(\max (r_{c}-d_{p},0))^{3}, \] 

4



Divide and Truncate. Starting from a penetration-free state  \( \mathbf{X}^{t,(k)} \), we employ the planar truncation from Divide and Truncate (DAT) [11] to make sure the updated state is penetration-free as well:

 \[ \mathbf{X}^{t,(k+1)}=\mathbf{X}^{t,(k)}+\mathrm{T}(\Delta\mathbf{X}^{t,(k)}). \] 

(11)

Animated Body. DAT truncation of cloth updates prevents cloth–cloth intersections, but does not prevent an animated body from penetrating the cloth as it moves. To handle such cases, we optionally model the body as a deformable surface driven toward its prescribed animated target. The body objective comprises an inertial term, membrane and bending energies defined with respect to the target geometry, and spring energies that attract body vertices toward their target positions. Contact energies couple the cloth and body through their gradients. We use the same network to predict updates for both surfaces and apply DAT truncation to the joint update to prevent intersections.

### 3.3. Training

We train NeDO without ground-truth cloth simulation trajectories: the incremental potential evaluated after each learned update is the loss. Our training data is composed of 56 human body motion sequences and 15 single-layer garment assets, see Fig. 1, more details can be found in the appendix.

At each training step, we sample a batch B of simulation instances and perform one optimization iteration for each, using the incremental potential at the updated configuration as the training objective:

 \[ \mathcal{L}_{\mathrm{train}}=\frac{1}{|\mathcal{B}|}\sum_{b\in\mathcal{B}}G_{b}(\mathbf{X}_{b}+\Delta\mathbf{X}_{b}(\theta)), \] 

(12)

where  \( \theta \) denotes the network parameters and  \( G_{b} \) is the incremental potential for instance  \( b \).

We do not apply DAT truncation during training, since it requires a penetration-free state to start from; training from intersecting states is possible because the cubic contact energy (Eq. (10)) remains finite and differentiable under penetration. It does not, however, produce a correct contact force for cloth–cloth pairs that are already intersecting; such states are simply tolerated during training. The instance pool, sampling ranges, curricula, and gradient normalization are described in the appendix.

## 4. Results

Implementation. We implement the network in PyTorch [2] and use NVIDIA Warp [37] for GPU-accelerated gradient computation, collision detection, and DAT truncation. The network has 113,574 learnable parameters. We set the history length to  \( k_{his} = 3 \) (Sec. 4.6). Unless otherwise specified, the simulation time step is set to 1/300 s. We report the effective frame rate at a 60 FPS target: the number of 1/60 s frames simulated per second of wall-clock time. Network hyperparameters, inference acceleration, and per-scene simulation parameters are given in the appendix. Training takes 98 minutes on a single NVIDIA RTX 4090 GPU, and every experiment in this paper—whatever the simulation scenario—shares this single training run, with no retraining or fine-tuning.

### 4.1. Garment Animation Results

<div style="text-align: center;"><img src="imgs/img_in_image_box_656_586_1086_905.jpg" alt="Image" width="35%" /></div>


<div style="text-align: center;">Figure 5. Two of the ten garment animation sequences simulated with NeDO. All remain penetration-free.</div>


We evaluate NeDO on ten challenging character animation sequences, two of which are highlighted here (Figs. 5a and 5b). Some of our multi-layer garment assets are from LayersNet [49] and C-IPC [31]. The first sequence (Fig. 5a), a dance with a collared sweater tucked into overalls, repeatedly compresses the tightly layered garments at the armpits, elbows and knees, yet NeDO keeps them penetration-free. The second sequence (Fig. 5b), a martial arts kick with a multi-layer skirt, couples the layers through a stitching energy, and NeDO keeps the whole stack stable and penetration-free. The remaining eight sequences exhibit the same robustness. Figures 33 to 42 in the appendix show all ten sequences, and Tab. 4 gives their simulation parameters.

### 4.2. Generalization

Trained only on single-layer garments discretized with triangular meshes and driven by human motion, NeDO gener-

5

<div style="text-align: center;"><img src="imgs/img_in_image_box_120_140_579_442.jpg" alt="Image" width="37%" /></div>


<div style="text-align: center;">Figure 6. Friction sweep on the Ballet sequence (a two-layer shawl-over-dress outfit) with NeDO. The cloth-cloth and cloth-body friction coefficients  \( \mu_f \) are set to the same value.</div>


alizes without retraining to increasingly different settings.

Material parameters and garment configurations. The network produces distinct fold and wrinkle patterns as bending stiffness and membrane parameters vary (Fig. 19). Of these values, only  \( k_{b} = 0.001 \) and  \( \mu, \lambda = 10 \) lie within the training range;  \( k_{b} = 0.01, 0.1 \) and  \( \mu, \lambda = 100, 1000 \) were never seen in training. Multi-layer, tightly fitted and stitched garments also go beyond the training configurations (Sec. 4.1).

Friction. Figure 6 shows the Ballet sequence (a two-layer outfit consisting of a shawl over a dress) at the same frame with the cloth–cloth and cloth–body friction coefficients  \( \mu_{f} \) set to 0.1, 0.5, and 1.0. At 0.1 the shawl slides down to the waist, at 0.5 it slips off the shoulders onto the upper arms, and at 1.0 it stays on the shoulders. The network is the same in all three runs; only the friction term of the incremental potential changes.

Interactions and energy terms. Although trained only with human-body interactions, the same network handles a twisted sheet without an interaction partner (Fig. 13), a passive rotating sphere beneath five stacked layers (Fig. 14), and an actively manipulating Franka arm (Fig. 15). It also accommodates the unseen stitching energy in Fig. 5b using only its gradient.

Plastic deformation. Despite the evolving rest shape, NeDO continues to solve throughout the simulation, allowing a sheet to retain the shape of a cup it is pressed into and the creases of a crumpled ball (Fig. 16). Figure 7 shows an additional plastic example: a plate crushes a can, which keeps its crushed shape after the plate is lifted.

Volumetric bodies. Remarkably, the same network also transfers from triangular surface meshes to tetrahedral meshes with stable Neo-Hookean elasticity, remaining stable under collision-intensive volume deformation at a scale far beyond the training garments (Fig. 17). The tests in Sec. 4.5 also use volumetric meshes.

<div style="text-align: center;"><img src="imgs/img_in_image_box_631_141_1107_251.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 7. Can crush. A plate crushes a can with 14,592 vertices and 29,180 triangles and is then lifted; the can keeps its crushed shape. NeDO runs this example at 21.2 FPS.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_670_354_1074_510.jpg" alt="Image" width="32%" /></div>


<div style="text-align: center;">Figure 8. Twisted bar. A volumetric elastic bar, a mesh type never seen in training, is twisted and solved with NeDO (top) and VBD (bottom) at 5, 10 and 15 iterations per time step. Dashed lines show the converged reference, which NeDO reaches within 10 iterations.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_632_667_1106_753.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 9. Recovery from random vertex positions. A teapot (100kPa) starts with every vertex at a random position; NeDO with 30 iterations per time step restores its rest shape. Time runs from left to right.</div>


Figure 8 compares NeDO and VBD at 5, 10, and 15 iterations against the converged reference (black dashed outline). NeDO already matches the reference at 10 iterations, whereas VBD still deviates at the same budget and needs 15 iterations—each costing  $ 6.6\times $ as much as a NeDO iteration (measured on the garments of Fig. 24)—to catch up.

In Fig. 9, every vertex of a teapot starts at a random position, and NeDO restores the rest shape. In Fig. 10, an armadillo clamped at its head and feet is pulled to three times its rest height and stays close to the converged reference.

Fracture. In a fracture simulation, the mesh topology changes during the run. As a proof of concept, we test NeDO on two such examples. The network is not trained again, and its training set has no fracture. In Fig. 11, a sheet with 23,987 vertices tears along its mesh edges. We cut an edge when the stretch across it is larger than a threshold. In Fig. 12, a cup with 10,109 vertices and 39,070 tetrahedra breaks along the faces between its tetrahedra. A face breaks when the tensile stress across it is larger than its strength. NeDO uses 30 iterations for each time step. The glass example uses a Young's modulus of 400 MPa and a time step of 25  $ \mu $s.

6

<div style="text-align: center;"><img src="imgs/img_in_image_box_108_142_591_433.jpg" alt="Image" width="39%" /></div>


<div style="text-align: center;">Figure 10. Extreme stretch. An armadillo (10 kPa), clamped at its head and feet, is pulled to three times its rest height; NeDO uses 30 iterations per time step. Top: NeDO. Bottom: converged reference. The root-mean-square distance between the two is 0.6 mm at 0.87 s and 2.4 mm at 4 s. Time runs from left to right.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_115_581_592_941.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 11. Cloth tearing. Top: a ball goes through the sheet. Middle: two grips pull the bottom edge apart. Bottom: the sheet moves down onto a fixed spike and then sideways. Time runs from left to right.</div>


Although trained without DAT, NeDO continues to reduce the residual after DAT modifies its iterates (Eq. (11)), showing that it is not tied to the exact update trajectory seen during training (Fig. 24).

### 4.3. Comparison with Existing Methods

Figure 21 and Tab. 1 compare NeDO against Contour-Craft [19], SENC [33], ClothTransformer [59], VBD [9], and GIPC [22] on the two-layer outfit and breakdancing sequences. For a fair comparison, we retrain ContourCraft and SENC at NeDO's time step (1/300 s) and report both original and retrained models; ClothTransformer uses its released checkpoint (1/60 s).

With their original time step (1/30 s), the one-shot sim-

<div style="text-align: center;"><img src="imgs/img_in_image_box_631_140_1108_381.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 12. Glass shatter. Top: the cup hits the floor. Bottom: a ball hits the cup. Time runs from left to right.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_632_465_1107_610.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 13. Cloth twisting with NeDO: four configurations under increasing twist.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_630_692_1108_779.jpg" alt="Image" width="39%" /></div>


<div style="text-align: center;">Figure 14. Multi-layer cloth drops onto a sphere, then the sphere spins. The cloth rests in contact with the sphere and then rotates with it, showcasing the fidelity of friction.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_630_885_1108_1202.jpg" alt="Image" width="39%" /></div>


<div style="text-align: center;">Figure 15. Four stages of robotic garment folding with a Franka arm.</div>


ulators (ContourCraft, SENC) produce hundreds to thousands of intersections per frame and visibly broken garments on both sequences; the only exception is ContourCraft on the two-layer outfit, which is nearly intersection-free. Retraining at 1/300 s does not remove the intersec-

7

<div style="text-align: center;"><img src="imgs/img_in_image_box_114_139_589_285.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 16. Plastic deformation of sheets. Top: Cup forming. Bottom: Crumpling.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_114_369_590_525.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 17. Squishy ball. A volumetric elastic ball (76K vertices, 181K tetrahedra) is dropped and bounces under intense contact and large compression.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_113_628_591_748.jpg" alt="Image" width="39%" /></div>


<div style="text-align: center;"> $ t = 0\text{s} $</div>


<div style="text-align: center;">0.01 s</div>


<div style="text-align: center;">Figure 18. Recovery from a flattened state. A teapot (10 kPa) starts fully flattened, with every tetrahedron degenerate; NeDO with 30 iterations per time step restores its rest shape.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_113_847_570_1204.jpg" alt="Image" width="37%" /></div>


<div style="text-align: center;">Figure 19. Generalization to different material parameters. The same trained NeDO network produces distinct folds and wrinkle patterns under varying bending stiffness \(k_{b}\) and membrane parameters \(\mu\) and \(\lambda\).</div>


tions, and on the two-layer outfit both retrained models also let the garments slide down the body, after 1.1 s and 8.9 s (Fig. 21); the retrained SENC is in addition 8–9× slower.

<div style="text-align: center;"><img src="imgs/img_in_chart_box_633_136_1105_437.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">Figure 20. Intersecting triangle pairs over the Breakdancing sequence, with representative poses above the plot. The curves show SENC, ContourCraft, and NeDO.</div>


ClothTransformer fails on both sequences. VBD avoids cloth-cloth intersections but penetrates the body, with 5 iterations lets the two-layer outfit slide down after 8.8 s, and fails on breakdancing. GIPC remains penetration-free but takes seconds per frame.

In contrast, NeDO has zero intersections in every run it completes. On the two-layer outfit, just 5 iterations make it the fastest method, faster than real-time, and already resolve friction well enough to hold both garments in place, where VBD at the same budget lets them slide down. A friction sweep for our method is shown in Fig. 6. On the breakthrough sequence, 5 iterations are insufficient to track the rapid inverted motion: the cloth locks and the simulation eventually diverges. Increasing the budget to 20 iterations completes the sequence penetration-free and without locking, while remaining two orders of magnitude faster than GIPC. This flexibility to trade computation for robustness is unavailable to any of the one-shot methods.

Figure 20 further tracks intersections frame by frame on Breakdancing (Fig. 21, bottom), with NeDO using 20 iterations. All methods start penetration-free, but SENC accumulates intersections from the first frames and Contour-Craft after about a hundred. Neither recovers even after the character returns to a standing pose, whereas NeDO maintains zero intersections throughout.

ClothTransformer. Figure 22 compares ClothTransformer [59] with NeDO at 1 and 2 iterations per time step on a T-shirt. The ClothTransformer result has a noisy surface. NeDO with 1 iteration is also noisy, and with 2 iterations the surface is smooth.

Filtering a one-shot prediction. Figure 23 shows the full sequence of the DAT comparison in Fig. 3, at one-second intervals. With DAT applied to its one-shot prediction, ContourCraft locks: the garments stop following the body, stretch, and by  \( t = 7 \) s have come off it. VBD and NeDO,

8

<div style="text-align: center;"><img src="imgs/img_in_image_box_121_136_1101_454.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 21. Comparisons on Two layers (top) and Breakdancing (bottom,  \( t = 26.33 \) s). Failing runs are shown at their failure time.</div>


<div style="text-align: center;">Table 1. Intersection and performance results.  \( I_{self} \),  \( I_{layer} \), and  \( I_{body} \) are the average numbers of intersecting triangle pairs per frame for cloth self-contact, inter-layer contact, and cloth–body contact.</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>$I_{self} \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$I_{layer} \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$I_{body} \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>Eff. FPS $\uparrow$</td></tr><tr><td colspan="5">Two layers (Fig. 21, top)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ContourCraft (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>1343.35</td><td style='text-align: center; word-wrap: break-word;'>1.18</td><td style='text-align: center; word-wrap: break-word;'>7.51</td><td style='text-align: center; word-wrap: break-word;'>0.252</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ContourCraft (1/30 s)</td><td style='text-align: center; word-wrap: break-word;'>0.78</td><td style='text-align: center; word-wrap: break-word;'>0.12</td><td style='text-align: center; word-wrap: break-word;'>4.54</td><td style='text-align: center; word-wrap: break-word;'>11.648</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SENC (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>4284.11</td><td style='text-align: center; word-wrap: break-word;'>75.69</td><td style='text-align: center; word-wrap: break-word;'>187.84</td><td style='text-align: center; word-wrap: break-word;'>1.594</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SENC (1/30 s)</td><td style='text-align: center; word-wrap: break-word;'>1218.14</td><td style='text-align: center; word-wrap: break-word;'>309.18</td><td style='text-align: center; word-wrap: break-word;'>47.92</td><td style='text-align: center; word-wrap: break-word;'>12.620</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ClothTransformer (1/60 s)</td><td style='text-align: center; word-wrap: break-word;'>20091.10</td><td style='text-align: center; word-wrap: break-word;'>23946.45</td><td style='text-align: center; word-wrap: break-word;'>171.82</td><td style='text-align: center; word-wrap: break-word;'>53.58</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>VBD (1/300 s; 5 iter.)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>294.18</td><td style='text-align: center; word-wrap: break-word;'>12.12</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>VBD (1/300 s; 20 iter.)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>2.28</td><td style='text-align: center; word-wrap: break-word;'>4.67</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GIPC (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0.282</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NeDO (ours) (1/300 s; 5 iter.)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>64.98</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NeDO (ours) (1/300 s; 20 iter.)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>28.40</td></tr></table>

<div style="text-align: center;">Breakdancing (Fig. 21, bottom)</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td colspan="5">Breakdancing (Fig. 21, bottom)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ContourCraft (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>544.17</td><td style='text-align: center; word-wrap: break-word;'>317.50</td><td style='text-align: center; word-wrap: break-word;'>728.20</td><td style='text-align: center; word-wrap: break-word;'>0.288</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ContourCraft (1/30 s)</td><td style='text-align: center; word-wrap: break-word;'>1712.97</td><td style='text-align: center; word-wrap: break-word;'>332.97</td><td style='text-align: center; word-wrap: break-word;'>1573.95</td><td style='text-align: center; word-wrap: break-word;'>1.070</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SENC (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>4600.44</td><td style='text-align: center; word-wrap: break-word;'>978.39</td><td style='text-align: center; word-wrap: break-word;'>894.31</td><td style='text-align: center; word-wrap: break-word;'>2.220</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SENC (1/30 s)</td><td style='text-align: center; word-wrap: break-word;'>1460.06</td><td style='text-align: center; word-wrap: break-word;'>1223.63</td><td style='text-align: center; word-wrap: break-word;'>868.79</td><td style='text-align: center; word-wrap: break-word;'>19.546</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ClothTransformer (1/60 s)</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>VBD (1/300 s; 5 iter.)</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>VBD (1/300 s; 20 iter.)</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GIPC (1/300 s)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0.134</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NeDO (ours) (1/300 s; 5 iter.)</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NeDO (ours) (1/300 s; 20 iter.)</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>21.55</td></tr></table>

which continue iterating from the truncated state, keep both garments on the body throughout.

### 4.4. Convergence and Iteration Analysis

We compare NeDO with Block-Jacobi, L-BFGS, Newton-CG and VBD [9] across a few representative scenes including single-layer and multi-layer settings shown on the left side of Fig. 24. The plots report the average relative residuals against iteration count and mean time.

Per iteration, NeDO converges comparably to Newton-CG. Each iteration takes only 0.37 ms, while a VBD iteration takes 2.43 ms, 6.6× longer. Consequently, at equal wall-clock time, NeDO reaches a residual two orders of magnitude lower than VBD, three orders lower than LBFGS, and four orders lower than Newton-CG. The gap in

<div style="text-align: center;"><img src="imgs/img_in_image_box_637_530_1102_765.jpg" alt="Image" width="38%" /></div>


ClothTransformer NeDO (1 iter.) NeDO (2 iter.)

<div style="text-align: center;">Figure 22. ClothTransformer [59] and NeDO with 1 and 2 iterations per time step on a T-shirt.</div>


frame rate is smaller (Tab. 1), since VBD uses the same collision detection as NeDO, a cost both methods pay equally. Iteration sweep. Figure 25 illustrates the trade-off between visual quality and simulation speed on the two-layer outfit. Increasing the iteration budget produces progressively more natural garment deformation and friction, while reducing the frame rate from 71.25 FPS with 4 iterations to 20.63 FPS with 32 iterations. This allows the iteration budget to be adjusted to balance visual fidelity and computational cost.

### 4.5. Robustness to Resolution, Stiffness Ratio, Mass Ratio, and Extreme Deformation

Traditional solvers each have their characteristic drawbacks; we test NeDO against each of them below.

Mesh resolution. Local solvers propagate information a fixed distance per iteration, so at a fixed budget their error grows as the mesh is refined. Figure 26 hangs a beam under gravity at three resolutions, from 225 to 501K vertices, with 10 iterations per time step. On the finest mesh VBD's beam is about 160% longer than the reference, while NeDO's is about 12% longer. Like VBD, NeDO's per-vertex update reads only the one-ring neighborhood (plus one global step

9

<div style="text-align: center;"><img src="imgs/img_in_image_box_168_134_1059_656.jpg" alt="Image" width="72%" /></div>


<div style="text-align: center;">Figure 23. Full sequence of the comparison with DAT in Fig. 3: ContourCraft, VBD, and NeDO, each combined with DAT, at one-second intervals.</div>


<div style="text-align: center;"><img src="imgs/img_in_chart_box_114_732_1108_938.jpg" alt="Image" width="81%" /></div>


<div style="text-align: center;">Figure 24. Average convergence curves (right) for scenes with single-layer and multi-layer garments (left). All methods run with DAT. Line search is enabled for all methods except NeDO and VBD, which do not require it; the others fail to converge without it.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_121_1045_593_1244.jpg" alt="Image" width="38%" /></div>


<div style="text-align: center;">4 iter., 71 FPS    8 iter., 51 FPS    16 iter., 33 FPS    32 iter., 21 FPS</div>


<div style="text-align: center;">Figure 25. Effect of iteration budget on the two-layer outfit. From left to right: 4, 8, 16, and 32 iterations per time step.</div>


scale) in each iteration, yet it has learned an update that

<div style="text-align: center;"><img src="imgs/img_in_image_box_652_1029_1082_1229.jpg" alt="Image" width="35%" /></div>


<div style="text-align: center;">Figure 26. Mesh resolution. A beam fixed at its left end and pulled by gravity (arrow), at  \( t = 2 \) s, solved with 10 iterations per time step at three resolutions. Dashed outline: reference.</div>


converges much faster at high resolution.

Stiffness ratio. Primal solvers slow down when stiff and

10

<div style="text-align: center;"><img src="imgs/img_in_image_box_122_137_568_602.jpg" alt="Image" width="36%" /></div>


<div style="text-align: center;">Figure 27. Testing robustness to stiffness and mass ratio, at 5, 10 and 15 iterations per time step. (a) An elastic beam sagging with one side pinned, with segments of 10 kPa and 1 MPa: NeDO (top) and VBD (bottom), with mean errors. (b) A hanging beam with segments of 10 and 1,000 kg/m \( ^{3} \): NeDO (left) and XPBD (right). Dashed: converged Newton reference.</div>


soft materials are mixed. Figure 27a bends a cantilever beam whose segments alternate between two stiffnesses a factor of a hundred apart. With 15 iterations NeDO is within 1.0 mm of the converged solution, while VBD is still 110 mm away.

Mass ratio. Dual solvers converge slowly when heavy and light parts are coupled. On a hanging beam with a density ratio of 100 (Fig. 27b), NeDO, trained only on garments, is within 0.5 mm of the converged solution after 5 iterations, where XPBD [38] is 57 mm away.

Extreme deformation. Global solvers are prone to numerical instability when elements degenerate. NeDO recovers a volumetric mesh from a fully flattened state, in which every tetrahedron is degenerate (Fig. 18); a Newton solve fails outright in this case. Figure 28 repeats the flattened-state recovery test of Fig. 18 on an armadillo that is ten times stiffer (100 kPa).

### 4.6. Ablations

Table 2 reports the objective, the gradient norm, and the ratio of final to initial gradient norm, averaged over four validation sequences. Except for the history length rows, all variants, including our selection, are trained with  \( k_{\mathrm{his}} = 1 \). More ablation results can be found in the appendix.

Iteration. Predicting the time step in a single pass (w/o iteration) barely reduces the gradient (ratio 0.634 vs. 0.046).

<div style="text-align: center;"><img src="imgs/img_in_image_box_649_141_1098_299.jpg" alt="Image" width="36%" /></div>


<div style="text-align: center;">Figure 28. Recovery from a flattened state. An armadillo (100 kPa) starts fully flattened, with every tetrahedron degenerate; NeDO with 30 iterations per time step restores its rest shape.</div>


<div style="text-align: center;">Table 2. Ablation study. Failed denotes divergence.</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Variant</td><td style='text-align: center; word-wrap: break-word;'>$G \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$\|\nabla_{\mathbf{x}}G\|_{2} \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$\frac{\|\nabla_{\mathbf{x}}G^{(K)}\|_{2}}{\|\nabla_{\mathbf{x}}G^{(0)}\|_{2}} \downarrow$</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Our Selection</td><td style='text-align: center; word-wrap: break-word;'>3.284</td><td style='text-align: center; word-wrap: break-word;'>0.658</td><td style='text-align: center; word-wrap: break-word;'>0.046</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/o iteration</td><td style='text-align: center; word-wrap: break-word;'>4.258</td><td style='text-align: center; word-wrap: break-word;'>25.652</td><td style='text-align: center; word-wrap: break-word;'>0.634</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/o current gradient</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/o previous gradient</td><td style='text-align: center; word-wrap: break-word;'>3.282</td><td style='text-align: center; word-wrap: break-word;'>1.447</td><td style='text-align: center; word-wrap: break-word;'>0.091</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/o previous displacement</td><td style='text-align: center; word-wrap: break-word;'>3.315</td><td style='text-align: center; word-wrap: break-word;'>1.702</td><td style='text-align: center; word-wrap: break-word;'>0.198</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>History length  $k_{his} = 0$</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>History length  $k_{his} = 2$</td><td style='text-align: center; word-wrap: break-word;'>3.293</td><td style='text-align: center; word-wrap: break-word;'>0.892</td><td style='text-align: center; word-wrap: break-word;'>0.047</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>History length  $k_{his} = 3$</td><td style='text-align: center; word-wrap: break-word;'>3.293</td><td style='text-align: center; word-wrap: break-word;'>0.607</td><td style='text-align: center; word-wrap: break-word;'>0.044</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>History length  $k_{his} = 5$</td><td style='text-align: center; word-wrap: break-word;'>3.296</td><td style='text-align: center; word-wrap: break-word;'>0.677</td><td style='text-align: center; word-wrap: break-word;'>0.048</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/ edge</td><td style='text-align: center; word-wrap: break-word;'>3.289</td><td style='text-align: center; word-wrap: break-word;'>0.564</td><td style='text-align: center; word-wrap: break-word;'>0.036</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Context window (0)</td><td style='text-align: center; word-wrap: break-word;'>3.291</td><td style='text-align: center; word-wrap: break-word;'>0.728</td><td style='text-align: center; word-wrap: break-word;'>0.056</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Context window (3)</td><td style='text-align: center; word-wrap: break-word;'>3.290</td><td style='text-align: center; word-wrap: break-word;'>0.662</td><td style='text-align: center; word-wrap: break-word;'>0.042</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Context window (5)</td><td style='text-align: center; word-wrap: break-word;'>3.284</td><td style='text-align: center; word-wrap: break-word;'>0.793</td><td style='text-align: center; word-wrap: break-word;'>0.043</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Hinge edges</td><td style='text-align: center; word-wrap: break-word;'>3.285</td><td style='text-align: center; word-wrap: break-word;'>1.365</td><td style='text-align: center; word-wrap: break-word;'>0.060</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>w/o scale</td><td style='text-align: center; word-wrap: break-word;'>3.398</td><td style='text-align: center; word-wrap: break-word;'>1.914</td><td style='text-align: center; word-wrap: break-word;'>0.155</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Global scale</td><td style='text-align: center; word-wrap: break-word;'>3.282</td><td style='text-align: center; word-wrap: break-word;'>2.782</td><td style='text-align: center; word-wrap: break-word;'>0.314</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Per-node scale</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>+ contact force</td><td style='text-align: center; word-wrap: break-word;'>3.283</td><td style='text-align: center; word-wrap: break-word;'>0.631</td><td style='text-align: center; word-wrap: break-word;'>0.047</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>+ current position</td><td style='text-align: center; word-wrap: break-word;'>3.290</td><td style='text-align: center; word-wrap: break-word;'>0.642</td><td style='text-align: center; word-wrap: break-word;'>0.043</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Material via FiLM</td><td style='text-align: center; word-wrap: break-word;'>3.287</td><td style='text-align: center; word-wrap: break-word;'>1.419</td><td style='text-align: center; word-wrap: break-word;'>0.053</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>+ built-in cloth state</td><td style='text-align: center; word-wrap: break-word;'>3.298</td><td style='text-align: center; word-wrap: break-word;'>0.806</td><td style='text-align: center; word-wrap: break-word;'>0.046</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>+ gradient magnitude input</td><td style='text-align: center; word-wrap: break-word;'>3.284</td><td style='text-align: center; word-wrap: break-word;'>0.988</td><td style='text-align: center; word-wrap: break-word;'>0.069</td></tr></table>

Inputs. Each of the three inputs matters: without the current gradient the solver diverges, and removing the previous gradient or the previous displacement raises the ratio from 0.046 to 0.091 and 0.198.

 \( \mathbf{History} \) length. The reference model in Tab. 2 reads one earlier iteration ( \( k_{\text{his}} = 1 \)). With no history ( \( k_{\text{his}} = 0 \)) the solver diverges, so one iteration of history is necessary. A longer window gives a further, smaller gain:  \( k_{\text{his}} = 3 \) lowers the gradient norm from 0.658 to 0.607 and the ratio from 0.046 to 0.044 at 1% more parameters, while  \( k_{\text{his}} = 2 \) and 5 show no consistent gain. We use  \( k_{\text{his}} = 3 \).

Message passing. Edge-based message passing [45] lowers the ratio slightly (0.036) at  \( 3\times \) the cost, and adding hinge edges to the graph hurts. Context window (n) applies the aggregation of Eq. (5) n times with shared weights, so each vertex reads its n-ring neighborhood:  \( n = 3 \) or 5 does not help consistently, and to our surprise,  \( n = 0 \) is only 22% worse than the baseline. This means the network is benefiting more from the gradient and the historical information. than from message passing. We keep a single step of mean aggregation over mesh edges ( \( n = 1 \)), which lowers the ratio from 0.056 to 0.046 at little extra cost.

11



Scale. The global scale carried across iterations matters: removing it or predicting it anew at every iteration raises the gradient norm three to four times, and a per-node scale diverges.

Extra inputs. Adding contact forces, current positions, FiLM-based material parameters [44], the cloth state, or the gradient magnitude as inputs helps only marginally or hurts. We keep the simplest option.

## 5. Why NeDO Works So Well as an Optimizer: Our Take

Per iteration, NeDO converges like Jacobi-preconditioned conjugate gradient (PCG), while using one gradient evaluation per iteration and no Hessian. We measured what the trained network computes and found the three components of such a solver, all learned from training: a per-vertex step length that scales inversely with the curvature of the vertex, which acts as the preconditioner; momentum with the convergence rate of conjugate gradient (CG); and a global scale that places each step at the energy minimum along the update, which acts as the line search.

Convergence. Figure 29b compares NeDO with PCG, CG and gradient descent (GD) on one time step of a hanging sheet (Fig. 29a) with a condition number of 709. The reference minimum is computed with Newton's method in double precision. After 30 iterations, NeDO leaves  $ 9.7 \times 10^{-6} $ of the initial energy gap, PCG  $ 8.0 \times 10^{-6} $, CG  $ 7.1 \times 10^{-5} \( and GD 0.14. The three baselines use Hessian-vector products and exact line searches. On the garments of Fig. 24, a NeDO iteration takes 0.37 ms and a VBD iteration 2.43 ms. Preconditioner. GD moves vertex i by a step of length  \) a \| \mathbf{g}_i \| \(, where  \) \mathbf{g}_i \( is the gradient of the vertex and  \) a \( is the same for all vertices. A Jacobi preconditioner divides the gradient by the curvature  \) c_i \( of the vertex, given by its  \) 3 \times 3 \( Hessian block. The step length is then  \) a \| \mathbf{g}_i \|/c_i $. One formula covers the two methods:

 \[ \|\Delta\mathbf{x}_{i}\|=a\frac{\|\mathbf{g}_{i}\|}{c_{i}^{q}}, \] 

(13)

where the exponent q states how strongly the step length depends on the curvature. With q = 0, the step length does not depend on the curvature; this is GD. With q = 1, the step length is inversely proportional to the curvature; this is a Jacobi preconditioner.

NeDO receives no Hessian, so its q is not known. We measure it. At each iteration, we take the step length, the gradient and the curvature of every vertex. We then find the value of q for which Eq. (13) agrees best with these values. Figure 29c shows this value. It settles within four iterations, at about 1 on a garment with body contact (23,059 vertices) and between 0.7 and 1.1 on the sheet.



We also measured how the step length of a vertex changes from one iteration to the next. The step shrinks by a factor of 0.73 when the gradient of the vertex flips, and grows by 1.14 to 1.23 when the gradient keeps its direction. The only curvature information available to the network is the change of the gradient after its previous step.

Momentum. To isolate momentum, we use a quadratic energy on the sheet mesh with Hessian  \( \mathbf{I} + k\mathbf{L} \), where  \( \mathbf{L} \) is the graph Laplacian. All vertices have the same curvature (except those on the boundary, which have fewer neighbors), so a Jacobi preconditioner does not help. For condition numbers from  \( 10^2 \) to  \( 10^4 \), NeDO and CG leave the same energy within a factor of 1.5, more than three orders of magnitude below GD (Fig. 29d). For smaller condition numbers, CG is faster.

Direction. The preconditioner and the momentum give NeDO the convergence of PCG. This does not mean that NeDO takes the same steps as PCG. We compare the steps of the two methods directly.

The test uses the sheet of Fig. 29a. We first run NeDO for one time step and record the vertex positions after each iteration. Each set of recorded positions is one test state. At each test state, each method computes its next step. All methods thus start from the same positions. We then measure how much of the remaining energy the step removes. The remaining energy is the energy above the converged solution. A value of 1 means that the step reaches the minimum. An exact Newton step gives 1.

One NeDO update removes 0.34 of the remaining energy. One PCG step removes 0.32. One GD step with an exact line search removes 0.20. The NeDO update is thus slightly better than the PCG step.

The NeDO update is also a different direction. The cosine between the NeDO update and the PCG step is 0.75, with the Hessian as the metric. This is an angle of about 41°. A PCG step is a combination of two vectors: the Jacobi direction and the previous update. The Jacobi direction is the gradient of each vertex divided by the curvature of the vertex. These two vectors explain 72% of the NeDO update. A PCG step cannot produce the other 28%.

To find where the two steps differ, we divide the remaining energy among the deformation modes of the sheet. The modes are the eigenvectors of the Hessian at the converged solution. The eigenvalue  \( \lambda_j \) of mode  \( j \) is the stiffness of the mode. Near the converged solution, the remaining energy is approximately the sum of the energies of the modes. The energy of mode  \( j \) is  \( \frac{1}{2}\lambda_j z_j^2 \), where  \( z_j \) is the amplitude of the mode, measured from the converged solution.

We sort the modes by stiffness and divide them into six bands, from the softest modes (band 1) to the stiffest modes (band 6). For each band, Tab. 3 gives the fraction of the en-

12

<div style="text-align: center;"><img src="imgs/img_in_image_box_116_161_287_326.jpg" alt="Image" width="13%" /></div>


<div style="text-align: center;">(a) Test time step</div>


<div style="text-align: center;"><img src="imgs/img_in_chart_box_302_151_510_335.jpg" alt="Image" width="16%" /></div>


<div style="text-align: center;">(b) Convergence</div>


<div style="text-align: center;"><img src="imgs/img_in_chart_box_516_152_720_334.jpg" alt="Image" width="16%" /></div>


<div style="text-align: center;">(c) Preconditioner</div>


<div style="text-align: center;"><img src="imgs/img_in_chart_box_718_147_914_337.jpg" alt="Image" width="16%" /></div>


<div style="text-align: center;">(d) Momentum</div>


<div style="text-align: center;"><img src="imgs/img_in_chart_box_917_153_1107_335.jpg" alt="Image" width="15%" /></div>


<div style="text-align: center;">(e) Line search</div>


<div style="text-align: center;">Figure 29. Evidence for the three learned components. (a) The test time step: a sheet with 1,024 vertices and two held corners. The grey outline shows the flat state at the start. The sheet falls from this state for 0.33 s. (b) Energy above the converged solution of this time step, relative to the start. (c) Exponent q of Eq. (13), fitted over all vertices at each iteration. (d) Energy left after 30 iterations on a quadratic energy with Hessian I + kL, relative to the start. (e) Step length that minimizes the energy along the update, divided by the step length taken, on the sheet.</div>


<div style="text-align: center;">Table 3. Fraction of the energy in each stiffness band that one step removes. Band 1 has the softest modes and band 6 the stiffest. The first row gives the percentage of band energy in the total remaining energy.</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Band</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Band energy (%)</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>58</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>9</td><td style='text-align: center; word-wrap: break-word;'>5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NeDO</td><td style='text-align: center; word-wrap: break-word;'>0.26</td><td style='text-align: center; word-wrap: break-word;'>0.32</td><td style='text-align: center; word-wrap: break-word;'>0.36</td><td style='text-align: center; word-wrap: break-word;'>0.36</td><td style='text-align: center; word-wrap: break-word;'>0.35</td><td style='text-align: center; word-wrap: break-word;'>0.33</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>PCG</td><td style='text-align: center; word-wrap: break-word;'>0.25</td><td style='text-align: center; word-wrap: break-word;'>0.27</td><td style='text-align: center; word-wrap: break-word;'>0.28</td><td style='text-align: center; word-wrap: break-word;'>0.32</td><td style='text-align: center; word-wrap: break-word;'>0.39</td><td style='text-align: center; word-wrap: break-word;'>0.22</td></tr></table>

<div style="text-align: center;"><img src="imgs/img_in_chart_box_631_540_1102_835.jpg" alt="Image" width="38%" /></div>


ergy in the band that one step removes. A value of 1 means that the step removes all of the energy in the band. The first row of the table gives the percentage of band energy in the total remaining energy.

<div style="text-align: center;">Figure 30. Average relative residual over all time steps on the two-layer outfit, comparing NeDO with and without line search.</div>


Table 3 leads to two conclusions. First, NeDO reduces the energy at a similar rate in soft modes and in stiff modes: one update removes about one third of the energy in every band. Second, NeDO surpasses PCG in the soft modes and is on par with PCG in the stiff modes. In bands 1 to 3, NeDO removes up to 1.3 times as much energy as PCG. These bands hold 78% of the remaining energy. In bands 4 to 6, NeDO is ahead of PCG in two bands and behind in one. This agrees with the total result above, where one NeDO update removes more of the remaining energy than one PCG step (0.34 against 0.32).

The two methods take different steps, but they arrive at the same state. We also run PCG alone from the same start state. After 10 iterations, the cosine between the total displacement of NeDO and the total displacement of PCG is 0.984. After 20 iterations, it is 0.9996.

Line search. Along the direction of an update, one step length gives the lowest energy. We call it the best step length. Figure 29e shows the ratio of the best step length to the step length that NeDO takes. An exact line search gives a ratio of 1. From iteration 4, the median is 0.97 on the sheet; on the garment with body contact it is 0.71. This follows from the training loss in Eq. (12): the loss is the energy after one update, and its derivative with respect to the scale vanishes at the minimum along the update. In the first iterations of a time step the scale is too small, which explains the slower start in Fig. 29b. Line search is a standard safeguard in Newton-type solvers for implicit time integration, as it enforces a sufficient decrease at every iteration. Figure 30 shows that NeDO does not need it. Averaged over all time steps on the two-layer outfit, adding line search speeds up early convergence and avoids the initial residual increase, but the residual stagnates after approximately 25 iterations. Without line search, NeDO keeps reducing the residual and reaches a final residual roughly  \( 3\times \) lower.



## 6. Conclusion

We have presented NeDO, a neural iterative solver for cloth: a graph network with only 110K parameters reads only the gradient and displacement history of the incremental potential and returns one update of the vertex positions, truncated after every iteration. It behaves like a real iterative solver rather than a surrogate: it reaches a residual two orders of magnitude lower than VBD in the same wall-clock time, stays penetration-free where one-shot simulators accumulate thousands of intersections, and accepts new energies, meshes and scenes without retraining.

13



Limitations. Collision detection and truncation, not the network, dominate the running time, and when truncation blocks the prescribed body motion, the body departs from its animation for that step. Training with truncation in the loop, so that the network learns to cooperate with the filter, is a natural next step.

## References

[1] Marcin Andrychowicz, Misha Denil, Sergio Gómez, Matthew W. Hoffman, David Pfau, Tom Schaul, Brendan Shillingford, and Nando de Freitas. Learning to learn by gradient descent by gradient descent. In Advances in Neural Information Processing Systems, 2016. 3

[2] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, Geeta Chauhan, Anjali Chourdia, Will Constable, Alban Desmaison, Zachary DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalambarkar, Laurent Kirsch, Michael Lazos, Mario Lezcano, Yanbo Liang, Jason Liang, Yinghai Lu, CK Luk, Bert Maher, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark Saroufim, Marcos Yukio Siraichi, Helen Suk, Michael Suo, Phil Tillet, Eikan Wang, Xiaodong Wang, William Wen, Shunting Zhang, Xu Zhao, Keren Zhou, Richard Zou, Ajit Mathews, Gregory Chanan, Peng Wu, and Soumith Chintala. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '24). ACM, 2024. 5, 16

[3] David Baraff. Linear-time dynamics using Lagrange multipliers. In Proceedings of the 23rd Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH), pages 137–146, 1996. 3

[4] David Baraff and Andrew Witkin. Large steps in cloth simulation. In Proceedings of SIGGRAPH, pages 43–54, 1998. 3

[5] Hugo Bertiche, Meysam Madadi, and Sergio Escalera. PBNS: Physically based neural simulation for unsupervised garment pose space deformation. ACM Transactions on Graphics, 40(6):1–14, 2021. 3

[6] Hugo Bertiche, Meysam Madadi, and Sergio Escalera. Neural cloth simulation. ACM Transactions on Graphics, 41(6): 1–14, 2022. 3

[7] Sofien Bouaziz, Sebastian Martin, Tiantian Liu, Ladislav Kavan, and Mark Pauly. Projective dynamics: Fusing constraint projections for fast simulation. ACM Transactions on Graphics, 33(4), 2014. 3

[8] Robert Bridson, Ronald Fedkiw, and John Anderson. Robust treatment of collisions, contact and friction for cloth animation. ACM Transactions on Graphics, 21(3):594–603, 2002. 3

[9] Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. Vertex block descent. ACM Transactions on Graphics (TOG), 43 (4), 2024. 2, 3, 4, 7, 9, 22

[10] Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin Yang, and Cem Yuksel. Offset geometric contact. ACM Transactions on Graphics, 44(4), 2025. 3

[11] Anka He Chen, Jerry Hsu, Youssef Ayman, and Miles Macklin. Divide and truncate: A penetration and inversion free framework for coupled multi-physics system. In ACM SIGGRAPH 2026 Conference Papers, New York, NY, USA, 2026. Association for Computing Machinery. 2, 3, 5, 17

[12] Ruochen Chen, Thuy Tran, and Shaifali Parashar. FNOPT: Resolution-agnostic, self-supervised cloth simulation using meta-optimization with fourier neural operators. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 7116–7125, 2026. 2, 3

[13] Wei Chen, Kelin Li, Dongmyoung Lee, Xiaoshuai Chen, Rui Zong, and Petar Kormushev. GraphGarment: Learning garment dynamics for bimanual cloth manipulation tasks. arXiv preprint arXiv:2503.05817, 2025. 2

[14] Lawson Fulton, Vismay Modi, David Duvenaud, David I. W. Levin, and Alec Jacobson. Latent-space dynamics for reduced deformable simulation. Computer Graphics Forum, 38(2):379–391, 2019. 3

[15] Chris Giles, Elie Diaz, and Cem Yuksel. Augmented vertex block descent. ACM Transactions on Graphics, 44(4), 2025. 3

[16] Rony Goldenthal, David Harmon, Raanan Fattal, Michel Bercovier, and Eitan Grinspun. Efficient simulation of inextensible cloth. ACM Transactions on Graphics, 26(3):49, 2007. 3

[17] Daniel Greenfeld, Meirav Galun, Ronen Basri, Irad Yavneh, and Ron Kimmel. Learning to optimize multigrid PDE solvers. In Proceedings of the International Conference on Machine Learning, pages 2415–2423, 2019. 3

[18] Artur Grigorev, Michael J Black, and Otmar Hilliges. Hood: Hierarchical graphs for generalized modelling of clothing dynamics. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 16965–16974, 2023. 2, 3, 16

[19] Artur Grigorev, Giorgio Becherini, Michael Black, Otmar Hilliges, and Bernhard Thomaszewski. Contourcraft: Learning to resolve intersections in neural multi-garment simulations. In ACM SIGGRAPH 2024 Conference Papers, pages 1–10, 2024. 2, 3, 7, 16

[20] Daniel Holden, Bang Chi Duong, Sayantan Datta, and Derek Nowrouzezahrai. Subspace neural physics: Fast data-driven interactive simulation. In Proceedings of the ACM SIGGRAPH/Eurographics Symposium on Computer Animation, 2019. 3

[21] Jun-Ting Hsieh, Shengjia Zhao, Stephan Eismann, Lucia Mirabella, and Stefano Ermon. Learning neural PDE solvers with convergence guarantees. In International Conference on Learning Representations, 2019. 3

14

[22] Kemeng Huang, Floyd M. Chitalu, Huancheng Lin, and Taku Komura. Gipc: Fast and stable gauss-newton optimization of ipc barrier energy. ACM Transactions on Graphics, 43(2), 2024. 7

[23] Kemeng Huang, Xinyu Lu, Huancheng Lin, Taku Komura, and Minchen Li. StiffGIPC: Advancing GPU IPC for stiff affine-deformable simulation. ACM Transactions on Graphics, 44(3), 2025. 3

[24] Navami Kairanda, Marc Habermann, Christian Theobalt, and Vladimir Golyanik. NeuralClothSim: Neural deformation fields meet the thin shell theory. In Advances in Neural Information Processing Systems, 2024. 3

[25] Ayano Kaneda, Osman Akar, Jingyu Chen, Victoria Alicia Trevino Kala, David Hyde, and Joseph Teran. A deep conjugate direction method for iteratively solving linear systems. In Proceedings of the International Conference on Machine Learning, pages 15720–15736, 2023. 3

[26] Tomoyo Kikuchi and Takashi Kanai. Convex collision-free regions. arXiv preprint arXiv:2607.26901, 2026. 3

[27] Lei Lan, Guanqun Ma, Yin Yang, Changxi Zheng, Minchen Li, and Chenfanfu Jiang. Penetration-free projective dynamics on the GPU. ACM Transactions on Graphics, 41(4), 2022. 3

[28] Lei Lan, Zixuan Lu, Chun Yuan, Weiwei Xu, Hao Su, Huamin Wang, Chenfanfu Jiang, and Yin Yang. JGS2: Near second-order converging Jacobi/Gauss-Seidel for GPU elastodynamics. ACM Transactions on Graphics, 2025. 3

[29] Lise Le Boudec, Emmanuel de Bézenac, Louis Serrano, Ramon Daniel Regueiro-Espino, Yuan Yin, and Patrick Gallinari. Learning a neural solver for parametric PDEs to enhance physics-informed methods. In International Conference on Learning Representations, 2025. 3

[30] Minchen Li, Zachary Ferguson, Teseo Schneider, Timothy Langlois, Denis Zorin, Daniele Panozzo, Chenfanfu Jiang, and Danny M. Kaufman. Incremental potential contact: Intersection- and inversion-free large deformation dynamics. ACM Transactions on Graphics, 39(4), 2020. 3

[31] Minchen Li, Danny M. Kaufman, and Chenfanfu Jiang. Codimensional incremental potential contact. ACM Transactions on Graphics, 40(4), 2021. 3, 5

[32] Peizhuo Li, Tuanfeng Y. Wang, Timur Levent Kesdogan, Duygu Ceylan, and Olga Sorkine-Hornung. Neural garment dynamics via manifold-aware transformers. Computer Graphics Forum, 43(2), 2024. 3

[33] Zhouyingcheng Liao, Sinan Wang, and Taku Komura. Senc: Handling self-collision in neural cloth simulation. In European Conference on Computer Vision, pages 385–402. Springer, 2024. 2, 3, 7

[34] Xingyu Lin, Yufei Wang, Zixuan Huang, and David Held. Learning visible connectivity dynamics for cloth smoothing. In CoRL, pages 256–266, 2021. 2

[35] Tiantian Liu, Sofien Bouaziz, and Ladislav Kavan. Quasinewton methods for real-time simulation of hyperelastic materials. ACM Transactions on Graphics, 36(3), 2017. 3

[36] Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, and Michael J. Black. SMPL: A skinned multiperson linear model. ACM Transactions on Graphics, 34(6): 248:1–248:16, 2015. 16

[37] Miles Macklin. Warp: A High-performance Python Framework for GPU Simulation and Graphics, 2022. NVIDIA GPU Technology Conference (GTC). 5, 16

[38] Miles Macklin, Matthias Müller, and Nuttapong Chentanez. XPBD: Position-based simulation of compliant constrained dynamics. In Proceedings of Motion in Games, pages 49–54, 2016. 3, 11

[39] Miles Macklin, Kenny Erleben, Matthias Müller, Nuttapong Chentanez, Stefan Jeschke, and Viktor Makoviychuk. Nonsmooth Newton methods for deformable multi-body dynamics. ACM Transactions on Graphics, 38(5):1–20, 2019. 3

[40] Miles Macklin, Kenny Erleben, Matthias Müller, Nuttapong Chentanez, Stefan Jeschke, and Tae-Yong Kim. Primal/dual descent methods for dynamics. Computer Graphics Forum, 39(8):89–100, 2020. 3

[41] Naureen Mahmood, Nima Ghorbani, Nikolaus F. Troje, Gerard Pons-Moll, and Michael J. Black. AMASS: Archive of motion capture as surface shapes. In International Conference on Computer Vision, pages 5442–5451, 2019. 16

[42] Matthias Müller, Bruno Heidelberger, Marcus Hennix, and John Ratcliff. Position based dynamics. Journal of Visual Communication and Image Representation, 18(2):109–118, 2007. 3

[43] Chaitanya Patel, Zhouyingcheng Liao, and Gerard Pons-Moll. TailorNet: Predicting clothing in 3D as a function of human pose, shape and garment style. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2020. 3

[44] Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, and Aaron Courville. FiLM: Visual reasoning with a general conditioning layer. In Proceedings of the AAAI Conference on Artificial Intelligence, 2018. 12

[45] Tobias Pfaff, Meire Fortunato, Alvaro Sanchez-Gonzalez, and Peter W. Battaglia. Learning mesh-based simulation with graph networks. In International Conference on Learning Representations, 2021. 2, 3, 11

[46] Igor Santesteban, Miguel A. Otaduy, and Dan Casas. Learning-Based Animation of Clothing for Virtual Try-On. Computer Graphics Forum (Proc. Eurographics), 2019. 2

[47] Igor Santesteban, Nils Thuerey, Miguel A Otaduy, and Dan Casas. Self-Supervised Collision Handling via Generative 3D Garment Models for Virtual Try-On. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2021. 2, 16

[48] Igor Santesteban, Miguel A. Otaduy, and Dan Casas. SNUG: Self-supervised neural dynamic garments. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8130–8140, 2022. 2, 3

[49] Yidi Shao, Chen Change Loy, and Bo Dai. Towards multilayered 3D garments animation. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 14315–14324, 2023. 5

[50] Breannan Smith, Fernando de Goes, and Theodore Kim. Stable neo-hookean flesh simulation. ACM Transactions on Graphics (TOG), 37(2):1–15, 2018. 3

[51] Qingyang Tan, Yi Zhou, Tuanfeng Wang, Duygu Ceylan, Xin Sun, and Dinesh Manocha. A repulsive force unit for garment collision handling in neural networks. In European Conference on Computer Vision, 2022. 3

15



[52] Maxime Tournier, Matthieu Nesme, Benjamin Gilles, and François Faure. Stable constrained dynamics. ACM Transactions on Graphics, 34(4):132:1–132:10, 2015. 3

[53] Nils Wandel, Stefan Schulz, and Reinhard Klein. Metamizer: a versatile neural optimizer for fast and accurate physics simulations. In International Conference on Learning Representations (ICLR), 2025. 2, 3

[54] Huamin Wang. A Chebyshev semi-iterative approach for accelerating projective and position-based dynamics. ACM Transactions on Graphics, 34(6), 2015. 3

[55] Huamin Wang and Yin Yang. Descent methods for elastic body simulation on the GPU. ACM Transactions on Graphics, 35(6), 2016. 3

[56] Tianyu Wang, Jiong Chen, Dongping Li, Xiaowei Liu, Huamin Wang, and Kun Zhou. Fast GPU-based two-way continuous collision handling. ACM Transactions on Graphics, 42(5), 2023. 3

[57] Longhua Wu, Botao Wu, Yin Yang, and Huamin Wang. A safe and fast repulsion method for GPU-based cloth self collisions. ACM Transactions on Graphics, 40(1), 2020. 3

[58] Kaifeng Zhang, Baoyu Li, Kris Hauser, and Yunzhu Li. Adaptigraph: Material-adaptive graph-based neural dynamics for robotic manipulation. In RSS, 2024. 2

[59] Yu Zhang, Yidi Shao, Wenqi Ouyang, Yushi Lan, Zhexin Liang, Chengrui Wu, Xudong Xu, and Xingang Pan. Cloth-transformer: Unified latent-space transformers for scalable cloth simulation. In Advances in Neural Information Processing Systems, 2026. 2, 3, 7, 8, 9

[60] Chengfeng Zhao, Junbo Qi, Yulou Liu, Zhiyang Dou, Minchen Li, Taku Komura, Ziwei Liu, Wenping Wang, and Yuan Liu. UNIC: Neural garment deformation field for real-time clothed character animation. arXiv preprint arXiv:2603.25580, 2026. 3

## A. Training Details

Training set. We use 56 CMU MoCap sequences from AMASS [41], represented as SMPL [36] parameters and resampled to 1/300 s using quaternion SLERP ( \( \approx4 \) min in total). The 15 single-layer garment templates (7 from HOOD [18], 8 from ContourCraft [19]; Fig. 31) have 971–12,146 vertices (mean 5,185) and 1,758–23,949 triangles (mean 10,183). We initialize garments on posed SMPL bodies using linear blend skinning (LBS), following HOOD [18], which adopts the diffused body model of Santesteban et al. [47]. No simulated cloth trajectories are used for supervision, and multi-layer outfits are reserved for evaluation.

Training pool. We maintain a pool of P simulation instances during training. To initialize an instance, we randomly select a motion sequence and a garment, place the garment on the posed body with LBS, and sample material parameters, a friction coefficient, an iteration budget, and the number of time steps to simulate. The initial configuration may contain cloth–cloth and cloth–body intersections, which we leave unresolved.



Training cycle. At each training step, we randomly sample a batch  \( \mathcal{B} \) of instances from the pool and perform one optimization iteration for each. For instance  \( b \), the network predicts a displacement  \( \Delta \mathbf{X}_b(\theta) \) from the current gradient and the history of previous gradients and updates. We evaluate the incremental potential at the updated configuration and use it as the training objective, as given in the main text. We backpropagate through the current optimization iteration only. To balance the learning signal across instances at different stages of optimization, we normalize the backward gradients independently for each instance. The resulting parameter gradients are averaged across the sampled instances, and the updated instances are returned to the pool.

Each time an instance is sampled, it advances by one optimization iteration. After the prescribed number of iterations, we commit the candidate configuration as the new simulation state and advance to the next physical time step. The optimization iteration budget per time step is sampled at initialization and remains fixed throughout the instance. An instance is reinitialized when it has simulated its number of substeps or becomes numerically unstable.

Sampling ranges. For each training instance, we sample cloth density  \( \rho \in [0.1, 1.0] \), membrane parameters  \( \mu \in [5, 25] \) and  \( \lambda \in [10, 50] \), bending stiffness  \( k_b \in [10^{-6}, 0.005] \), and friction coefficient  \( \mu_f \in [0.1, 1.5] \). Body-shape parameters are sampled within  \( [-3, 3] \). The iteration budget is randomly selected from  \( \{10, 20, 30\} \) at initialization and remains fixed throughout the instance.

Curriculum. To stabilize early training, we use a curriculum over the rollout horizon (the number of physical time steps simulated before an instance is reinitialized), drawn from {1, 2, 4, 8, 16, 32, 64, 128}. Training begins with only horizon 1 enabled and unlocks the next longer horizon every 5,000 training steps, maintaining a sliding window of at most the 6 longest unlocked horizons (yielding {4, 8, 16, 32, 64, 128} after 35,000 steps).

## B. Implementation Details

Simulation and toolchain. We implement the network in PyTorch [2] and use NVIDIA Warp [37] for GPU-accelerated gradient computation, collision detection, and DAT truncation. Collision detection is triggered dynamically whenever the accumulated displacement of any point reaches half of 85% of the collision query radius (see Tab. 4). Unless otherwise specified, the simulation time step is set to 1/300 s.

Friction. For each contact pair  \( p \) with normal load  \( N_p = |\partial E_p/\partial d_p| \), the smoothed Coulomb potential is

 \[ E_{f,p}=\mu_{f}N_{p}\psi(\|\mathbf{u}_{p}\|), \] 

(14)

16

##  \( \rightarrow \)

Figure 31. Our training set. The figure shows all garments in our training set and a selection of representative human body poses. The garments are deformed using Linear Blend Skinning (LBS).

where  \( \mu_{f} \) is the friction coefficient,  \( \mathbf{u}_{p} \) is the relative tangential displacement of the pair over the time step, and  \( \psi \) is a smooth approximation of the norm near zero. Specifically, we use

 \[ \psi(s)=\begin{cases}{s^{2}/\epsilon-s^{3}/(3\epsilon^{2}),}&{0\leq s<\epsilon,}\\ {s-\epsilon/3,}&{s\geq\epsilon,}\\ \end{cases} \] 

(15)

where  \( \epsilon = h v_{\epsilon} \) is the smoothing displacement threshold,  \( h \) is the time step, and  \( v_{\epsilon} \) is the friction-smoothing velocity.

Plasticity. The plastic examples (Fig. 16) use an elastoplastic bending energy. For each hinge with dihedral angle  \( \theta \), the incremental elastoplastic potential is

 \[ \begin{aligned}{\Phi=\min _{\Delta p}}&{{}\Big[\frac{k_{\theta}}{2}\left(\theta-p_{n}-\Delta p\right)^{2}+\frac{k_{\theta}H}{2}\left(\alpha_{n}+\left|\Delta p\right|\right)^{2}}\\ {}&{{}\quad+k_{\theta}\theta_{y}\left|\Delta p\right|\Big],}\\ \end{aligned} \] 

(16)

where the three terms are the elastic bending energy, the hardening energy, and the plastic dissipation. Here  \( p_{n} \) is the plastic rest angle and  \( \alpha_{n} \) the accumulated plastic rotation at the previous time step,  \( \Delta p \) is the incremental plastic rotation,  \( k_{\theta} \) is the bending stiffness weight,  \( H \) is the linear isotropic hardening coefficient, and  \( \theta_{y} \) is the initial yield angle.

Network and training. The network uses 96-dimensional latent features and has 113,574 learnable parameters. The encoder and output heads are two-layer MLPs, and the aggregation block uses LayerNorm with a 4×-expanded two-layer MLP. We train the network for  \( 5 \times 10^{5} \) steps using Muon with cosine learning-rate decay from  \( 10^{-4} \) to  \( 10^{-7} \). Training with a batch size of 8 and a pool of 12 simulation instances takes 98 minutes. We conduct all experiments on a single NVIDIA RTX 4090 GPU.

Inference acceleration. During inference, cloth states and gradients are stored in FP32, while the network runs in FP16. We compile the network with torch.compile and capture the iterative solver in a CUDA Graph to reduce kernel-launch overhead. Performance statistics, simulation parameters, and solver iteration budgets are summarized in Tab. 4.



Inference pipeline with DAT. Algorithm 1 presents the inference pipeline for one simulation time step with DAT [11]. We apply DAT to both the initial inertial prediction and the displacement predicted by the network at each optimization iteration. Collision detection is performed dynamically during optimization. After DAT truncation of each predicted displacement, we correct the predicted scale and update the optimization history using the actual displacement rather than the predicted one.

Multi-object simulation with DAT. Collision detection and the evaluation of contact and friction energies are performed on the combined mesh, coupling the objects through contact gradients. NeDO's computation of the global scale  \( s^{t,(k)} \) is applied independently to each object with shared network weights. The predicted displacements are concatenated and jointly truncated by DAT. The truncated displacements are then split into per-object displacements for scale correction and history updates.

### C. Profiling

Figure 32 presents the computation time breakdown per simulation step during the inference phase on the Two layers scene of the main text, with 10 iterations per time step. The chart reveals that traditional components such as collision detection (53.5%) and the Divide and Truncate (DAT) step (11.4%) constitute the primary computational cost. No-

17

<div style="text-align: center;">Table 4. Simulation parameters and performance results for NeDO (ours). Effective FPS uses a 60 Hz rendering target.</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Experiment</td><td colspan="2">Number of</td><td colspan="2">Stiffness</td><td colspan="3">Cloth contact</td><td colspan="3">Body-cloth contact</td><td colspan="3">Simulation</td><td colspan="2">Time per step</td><td rowspan="2">Eff.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Vert.</td><td style='text-align: center; word-wrap: break-word;'>Tri./Tet.</td><td style='text-align: center; word-wrap: break-word;'>$\lambda$</td><td style='text-align: center; word-wrap: break-word;'>$\mu$</td><td style='text-align: center; word-wrap: break-word;'>$k_c$</td><td style='text-align: center; word-wrap: break-word;'>$\mu_f$</td><td style='text-align: center; word-wrap: break-word;'>$r_c$ (mm)</td><td style='text-align: center; word-wrap: break-word;'>$k_c$</td><td style='text-align: center; word-wrap: break-word;'>$\mu_f$</td><td style='text-align: center; word-wrap: break-word;'>$r_c$ (mm)</td><td style='text-align: center; word-wrap: break-word;'>h (s)</td><td style='text-align: center; word-wrap: break-word;'>Iter.</td><td style='text-align: center; word-wrap: break-word;'>$r_q$ (mm)</td><td style='text-align: center; word-wrap: break-word;'>avg./max. (ms)</td><td style='text-align: center; word-wrap: break-word;'>FPS</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Two layers (Fig. 21, top)</td><td style='text-align: center; word-wrap: break-word;'>23.1K</td><td style='text-align: center; word-wrap: break-word;'>45.4K</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2e3</td><td style='text-align: center; word-wrap: break-word;'>0.7</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>3.08/4.74</td><td style='text-align: center; word-wrap: break-word;'>64.98</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Two layers (Fig. 21, top)</td><td style='text-align: center; word-wrap: break-word;'>23.1K</td><td style='text-align: center; word-wrap: break-word;'>45.4K</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2e3</td><td style='text-align: center; word-wrap: break-word;'>0.7</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>7.04/10.81</td><td style='text-align: center; word-wrap: break-word;'>28.40</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Breakdancing (Fig. 21, bottom)</td><td style='text-align: center; word-wrap: break-word;'>14.0K</td><td style='text-align: center; word-wrap: break-word;'>27.4K</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>4.80/70.93</td><td style='text-align: center; word-wrap: break-word;'>-</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Breakdancing (Fig. 21, bottom)</td><td style='text-align: center; word-wrap: break-word;'>14.0K</td><td style='text-align: center; word-wrap: break-word;'>27.4K</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>9.28/17.22</td><td style='text-align: center; word-wrap: break-word;'>21.55</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Dance (Fig. 5a)</td><td style='text-align: center; word-wrap: break-word;'>16.3K</td><td style='text-align: center; word-wrap: break-word;'>31.7K</td><td style='text-align: center; word-wrap: break-word;'>21</td><td style='text-align: center; word-wrap: break-word;'>11</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>3.57/8.94</td><td style='text-align: center; word-wrap: break-word;'>55.94</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Basketball (Fig. 33)</td><td style='text-align: center; word-wrap: break-word;'>21.0K</td><td style='text-align: center; word-wrap: break-word;'>41.1K</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>10.36/16.53</td><td style='text-align: center; word-wrap: break-word;'>19.30</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Hanging (Fig. 37)</td><td style='text-align: center; word-wrap: break-word;'>38.2K</td><td style='text-align: center; word-wrap: break-word;'>75.4K</td><td style='text-align: center; word-wrap: break-word;'>100</td><td style='text-align: center; word-wrap: break-word;'>60</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>7.02/31.67</td><td style='text-align: center; word-wrap: break-word;'>28.47</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Cartwheel (Fig. 35)</td><td style='text-align: center; word-wrap: break-word;'>7.8K</td><td style='text-align: center; word-wrap: break-word;'>15.5K</td><td style='text-align: center; word-wrap: break-word;'>30</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3e3</td><td style='text-align: center; word-wrap: break-word;'>0.35</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>1.63/3.11</td><td style='text-align: center; word-wrap: break-word;'>122.90</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ballet (Fig. 3)</td><td style='text-align: center; word-wrap: break-word;'>20.8K</td><td style='text-align: center; word-wrap: break-word;'>40.9K</td><td style='text-align: center; word-wrap: break-word;'>22</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>3.41/13.19</td><td style='text-align: center; word-wrap: break-word;'>58.67</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Jump (Fig. 38)</td><td style='text-align: center; word-wrap: break-word;'>8.4K</td><td style='text-align: center; word-wrap: break-word;'>16.5K</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.5</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2e3</td><td style='text-align: center; word-wrap: break-word;'>0.3</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>1.53/3.92</td><td style='text-align: center; word-wrap: break-word;'>130.78</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Franka (Fig. 15)</td><td style='text-align: center; word-wrap: break-word;'>6.4K</td><td style='text-align: center; word-wrap: break-word;'>12.7K</td><td style='text-align: center; word-wrap: break-word;'>40</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>3e2</td><td style='text-align: center; word-wrap: break-word;'>0.3</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.8</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>1.49/4.70</td><td style='text-align: center; word-wrap: break-word;'>134.04</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Kick (Fig. 5b)</td><td style='text-align: center; word-wrap: break-word;'>30.5K</td><td style='text-align: center; word-wrap: break-word;'>58.7K</td><td style='text-align: center; word-wrap: break-word;'>42</td><td style='text-align: center; word-wrap: break-word;'>22</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>14.68/30.43</td><td style='text-align: center; word-wrap: break-word;'>13.62</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Rumba (Fig. 41)</td><td style='text-align: center; word-wrap: break-word;'>15.7K</td><td style='text-align: center; word-wrap: break-word;'>29.5K</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2e3</td><td style='text-align: center; word-wrap: break-word;'>0.5</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>2.61/5.44</td><td style='text-align: center; word-wrap: break-word;'>76.68</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Twist (Fig. 13)</td><td style='text-align: center; word-wrap: break-word;'>2.5K</td><td style='text-align: center; word-wrap: break-word;'>4.8K</td><td style='text-align: center; word-wrap: break-word;'>50</td><td style='text-align: center; word-wrap: break-word;'>50</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.2</td><td style='text-align: center; word-wrap: break-word;'>1.5</td><td style='text-align: center; word-wrap: break-word;'>-</td><td style='text-align: center; word-wrap: break-word;'>-</td><td style='text-align: center; word-wrap: break-word;'>-</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1.39/2.72</td><td style='text-align: center; word-wrap: break-word;'>143.96</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Sphere (Fig. 14)</td><td style='text-align: center; word-wrap: break-word;'>13.0K</td><td style='text-align: center; word-wrap: break-word;'>25.0K</td><td style='text-align: center; word-wrap: break-word;'>40</td><td style='text-align: center; word-wrap: break-word;'>20</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>2.99/5.46</td><td style='text-align: center; word-wrap: break-word;'>66.81</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Cup forming (Fig. 16, top)</td><td style='text-align: center; word-wrap: break-word;'>1.7K</td><td style='text-align: center; word-wrap: break-word;'>3.2K</td><td style='text-align: center; word-wrap: break-word;'>60</td><td style='text-align: center; word-wrap: break-word;'>30</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.4</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3e3</td><td style='text-align: center; word-wrap: break-word;'>0.05</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>3.48/34.54</td><td style='text-align: center; word-wrap: break-word;'>57.54</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Crumple drop (Fig. 16, bottom)</td><td style='text-align: center; word-wrap: break-word;'>3.7K</td><td style='text-align: center; word-wrap: break-word;'>7.2K</td><td style='text-align: center; word-wrap: break-word;'>60</td><td style='text-align: center; word-wrap: break-word;'>30</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>3e3</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>10~75</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>6.31/87.14</td><td style='text-align: center; word-wrap: break-word;'>31.70</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Squishy ball (Fig. 17)</td><td style='text-align: center; word-wrap: break-word;'>76.3K</td><td style='text-align: center; word-wrap: break-word;'>181.0K tet</td><td style='text-align: center; word-wrap: break-word;'>143</td><td style='text-align: center; word-wrap: break-word;'>36</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1e3</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1/300</td><td style='text-align: center; word-wrap: break-word;'>15~30</td><td style='text-align: center; word-wrap: break-word;'>3.5</td><td style='text-align: center; word-wrap: break-word;'>28.00/137.67</td><td style='text-align: center; word-wrap: break-word;'>7.14</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><img src="imgs/img_in_chart_box_154_634_541_841.jpg" alt="Image" width="31%" /></div>


<div style="text-align: center;">Figure 32. Computation time breakdown per simulation step on the Two layers scene.</div>


tably, the network forward pass accounts for only 15.8% of the total time, with gradients and other operations consuming 8.5% and 10.7% respectively. This distribution demonstrates that the network inference imposes a moderate and manageable overhead, effectively integrating into the simulation pipeline without becoming a performance bottleneck.

### D. More Ablations

Table 5 reports variants that are not in the ablation table of the main text, with the same metrics, averaged over the four validation sequences. No converged variant dominates our selection: variants with a marginally lower objective (by less than 1%) incur substantially higher gradient norms and ratios.

Message passing. Attention replaces the mean over the one-ring neighbors with attention over the same neighbors. It gives a similar ratio (0.043 vs. 0.046) and a slightly higher gradient norm (0.699 vs. 0.658).

Network inputs. Our selection divides the previous displacement by the previous scale and the gradients by the RMS of the current gradient over the mesh. RMS displacement norm. divides the previous displacement by its RMS over the mesh instead, and diverges. Per-node gradient norm. divides the gradient of each vertex by its own magnitude. It reduces the gradient norm (0.490 vs. 0.658), but nearly doubles the median gradient norm over the validation sequences (0.121 vs. 0.062).



Scale. The per-node scale of the main text diverges. Pernode scale, k-ring context predicts the scale of a vertex from the mean feature of its k-ring neighborhood, for k from 1 to 32, and also diverges.

Latent width. Latent width is the dimension of the latent features; our selection uses 96. Narrower networks (16 to 64) raise the gradient norm (0.795–1.263 vs. 0.658). Wider networks do not improve consistently: a width of 192 low-ers the gradient norm to 0.520, while 128 and 256 raise it to 0.770 and 0.829. A wider network also makes every itera-tion more expensive, so we keep 96.

18

<div style="text-align: center;"><img src="imgs/img_in_image_box_120_174_1107_403.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 33. Basketball. A hooded jacket over a top and a skirt during crouches, turns and lunges. Time runs from left to right.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_130_518_1105_707.jpg" alt="Image" width="79%" /></div>


<div style="text-align: center;">Figure 34. Breakdancing. A hoodie over a top and shorts through tumbling, an inverted pose and the landing.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_129_828_1099_1026.jpg" alt="Image" width="79%" /></div>


<div style="text-align: center;">Figure 35. Cartwheel. A jumpsuit through a cartwheel with fully inverted poses, followed by a leap.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_113_1155_1104_1349.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 36. Ballet. A shawl over a long dress during a dance with high kicks and leaps.</div>


19

<div style="text-align: center;"><img src="imgs/img_in_image_box_119_179_1106_410.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 37. Hanging. A long open robe hanging loosely over a dress while the character leans back, recovers and hangs.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_116_532_1107_743.jpg" alt="Image" width="80%" /></div>


<div style="text-align: center;">Figure 38. Jump. A sleeveless dress during a run with leaps.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_117_861_1110_1048.jpg" alt="Image" width="81%" /></div>


<div style="text-align: center;">Figure 39. Dance. A sweater tucked into trousers held by suspenders, through crouches and jumps.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_112_1167_1107_1349.jpg" alt="Image" width="81%" /></div>


<div style="text-align: center;">Figure 40. Kick. Differently colored fabric panels are joined by an unseen stitching energy.</div>


20

<div style="text-align: center;"><img src="imgs/img_in_image_box_114_343_1107_556.jpg" alt="Image" width="81%" /></div>


<div style="text-align: center;">Figure 41. Rumba. Differently colored fabric panels are joined by an unseen stitching energy.</div>


<div style="text-align: center;"><img src="imgs/img_in_image_box_100_646_1109_1171.jpg" alt="Image" width="82%" /></div>


<div style="text-align: center;">Figure 42. Two layers. A jacket over a dress while the character walks up and down stairs.</div>


21

ALGORITHM 1: One Time Step of NeDO with DAT for Multiple Interacting Deformable Objects

DAT for Multiple Interacting Deformable Objects Input:  \( \{\mathcal{M}_b,\mathbf{X}_b^t,\mathbf{V}_b^t,\mathcal{H}_b\}_{b=1}^{M} \): meshes, states, and histories;  \( G(\mathbf{X})=\sum_b G_b(\mathbf{X}_b)+E_c(\mathbf{X})+E_f(\mathbf{X}) \): combined potential;  \( \theta \): shared NeDO parameters;  \( \mathbf{a}_g \): gravitational acceleration;  \( h \): time-step size;  \( K \): iteration budget;  \( r_c,r_q,\gamma \): contact/query radii; DAT relaxation ratio. Output:  \( \{\mathbf{X}_b^{t+1},\mathbf{V}_b^{t+1},\mathcal{H}_b\}_{b=1}^{M} \): accepted states and updated histories. // Concatenate states 1  \( \mathbf{X}^t \) ←  $ \operatorname{Concat}_{b=1}^{M}(\mathbf{X}_b^t) $ 2  \( \mathbf{V}^t \) ←  $ \operatorname{Concat}_{b=1}^{M}(\mathbf{V}_b^t) $ 3  \( \mathbf{Y} \) ←  \( \mathbf{X}^t+h\mathbf{V}^t+\operatorname{adaptive}(h^2\mathbf{a}_g) \) [9] // The positions at the previous collision detection, used for the maximum-displacement truncation of DAT. 4  \( \mathbf{X}_{\mathrm{anchor}} \) ←  \( \mathbf{X}^t \) //  \( \mathcal{M} \) is the concatenated topology,  $ \mathcal{M}=\operatorname{Concat}_{b=1}^{M}(\mathcal{M}_b) $ 5  \( (\mathcal{C}_{vt},\mathcal{C}_{ee}) \) ← CollisionDetection( \( \mathbf{X}_{\mathrm{anchor}},\mathcal{M},r_q \)) 6  \( \mathbf{X}^{t,(0)} \) ← DATProject( \( \mathbf{Y},\mathbf{X}^t,\mathbf{X}_{\mathrm{anchor}},\mathcal{C}_{vt},\mathcal{C}_{ee},r_q,\gamma \)) 7 for  \( k=0,\ldots,K-1 \) do // When a vertex moves out of its maximum allowance, redo collision detection. 8     if  \( \max_i\|\mathbf{X}_i^{t,(k)}-\mathbf{X}_{\mathrm{anchor},i}\|_2\geq r_q\gamma/2 \) then 9          \( \mathbf{X}_{\mathrm{anchor}} \) ←  $ \mathbf{X}^{t,(k)} $ 10          \( (\mathcal{C}_{vt},\mathcal{C}_{ee}) \) ← CollisionDetection( \( \mathbf{X}_{\mathrm{anchor}},\mathcal{M},r_q \)) 11     end 12      \( \mathbf{g}^{t,(k)} \) ←  \( \nabla_{\mathbf{X}}G(\mathbf{X}^{t,(k)};\mathbf{Y},\mathbf{X}^t,\mathcal{M},\mathcal{C}_{vt},\mathcal{C}_{ee},r_c) \) // Independent inference with shared weights 13     for  \( b=1,\ldots,M \) do 14          \( (\Delta\mathbf{X}_b^{t,(k)},s_b^{t,(k)}) \) ←

\( \mathrm{NeDO}_{\theta}(\mathrm{Slice}_b(\mathbf{g}^{t,(k)}),\mathcal{H}_b;\mathcal{M}_b) \)

15     end 16      \( \Delta\mathbf{X}^{t,(k)} \) ←  \( \operatorname{Concat}_{b=1}^{M}(\Delta\mathbf{X}_b^{t,(k)}) \) // Combine truncation and per-body updates 17      \( \mathbf{X}^{t,(k+1)} \) ← DATProject( \( \mathbf{X}^{t,(k)}+ \) \( \Delta\mathbf{X}^{t,(k)},\mathbf{X}^{t,(k)},\mathbf{X}_{\mathrm{anchor}},\mathcal{C}_{vt},\mathcal{C}_{ee},r_q,\gamma \)) 18     for  \( b=1,\ldots,M \) do 19          \( \delta\mathbf{X}_b^{t,(k)} \) ←  $ \mathrm{Slice}_b(\mathbf{X}^{t,(k+1)}-\mathbf{X}^{t,(k)}) $ 20          \( s_b^{t,(k)} \) ←  $ \Pi_s(s_b^{t,(k)},\Delta\mathbf{X}_b^{t,(k)},\delta\mathbf{X}_b^{t,(k)}) $ 21          \( \mathcal{H}_b \) ← UpdateHistory( $ \mathrm{Slice}_b(\mathbf{g}^{t,(k)}),\delta\mathbf{X}_b^{t,(k)},s_b^{t,(k)}) $ 22     end 23 end 24  \( \mathbf{X}^{t+1} \) ←  $ \mathbf{X}^{t,(K)} $ 25 for  \( b=1,\ldots,M \) do 26      \( \mathbf{X}_b^{t+1} \) ←  $ \mathrm{Slice}_b(\mathbf{X}^{t+1}) $ 27      \( \mathbf{V}_b^{t+1} \) ←  $ (\mathbf{X}_b^{t+1}-\mathbf{X}_b^t)/h $ 28 end 29 return  \( \{\mathbf{X}_b^{t+1},\mathbf{V}_b^{t+1},\mathcal{H}_b\}_{b=1}^{M} \)

<div style="text-align: center;">Table 5. Ablation study. Failed denotes divergence.</div>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Variant</td><td style='text-align: center; word-wrap: break-word;'>$G \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$\|\nabla_{\mathbf{X}}G\|_{2} \downarrow$</td><td style='text-align: center; word-wrap: break-word;'>$\|\nabla_{\mathbf{X}}G^{(K)}\|_{2} \downarrow$</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Our selection</td><td style='text-align: center; word-wrap: break-word;'>3.284</td><td style='text-align: center; word-wrap: break-word;'>0.658</td><td style='text-align: center; word-wrap: break-word;'>0.046</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Attention</td><td style='text-align: center; word-wrap: break-word;'>3.301</td><td style='text-align: center; word-wrap: break-word;'>0.699</td><td style='text-align: center; word-wrap: break-word;'>0.043</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RMS displacement norm.</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Per-node gradient norm.</td><td style='text-align: center; word-wrap: break-word;'>3.290</td><td style='text-align: center; word-wrap: break-word;'>0.490</td><td style='text-align: center; word-wrap: break-word;'>0.052</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Per-node scale, k-ring context</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td><td style='text-align: center; word-wrap: break-word;'>Failed</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 16</td><td style='text-align: center; word-wrap: break-word;'>3.260</td><td style='text-align: center; word-wrap: break-word;'>1.066</td><td style='text-align: center; word-wrap: break-word;'>0.065</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 24</td><td style='text-align: center; word-wrap: break-word;'>3.255</td><td style='text-align: center; word-wrap: break-word;'>1.125</td><td style='text-align: center; word-wrap: break-word;'>0.066</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 32</td><td style='text-align: center; word-wrap: break-word;'>3.277</td><td style='text-align: center; word-wrap: break-word;'>0.795</td><td style='text-align: center; word-wrap: break-word;'>0.050</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 64</td><td style='text-align: center; word-wrap: break-word;'>3.279</td><td style='text-align: center; word-wrap: break-word;'>1.263</td><td style='text-align: center; word-wrap: break-word;'>0.055</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 128</td><td style='text-align: center; word-wrap: break-word;'>3.285</td><td style='text-align: center; word-wrap: break-word;'>0.770</td><td style='text-align: center; word-wrap: break-word;'>0.043</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 192</td><td style='text-align: center; word-wrap: break-word;'>3.285</td><td style='text-align: center; word-wrap: break-word;'>0.520</td><td style='text-align: center; word-wrap: break-word;'>0.039</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Latent width 256</td><td style='text-align: center; word-wrap: break-word;'>3.285</td><td style='text-align: center; word-wrap: break-word;'>0.829</td><td style='text-align: center; word-wrap: break-word;'>0.048</td></tr></table>

22