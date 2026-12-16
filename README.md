# \# Polyconvex Physics-Augmented Neural Networks (PANNs) for Hyperelasticity \& BCC Lattice Homogenization

# 

# A continuum-mechanics-informed deep learning codebase built with \*\*JAX\*\*, \*\*Equinox\*\*, and \*\*Klax\*\* to model hyperelastic constitutive behavior ($\\mathbf{P} = \\partial W / \\partial \\mathbf{F}$) and homogenized Body-Centered Cubic (BCC) lattice metamaterials. Rather than relying solely on unconstrained black-box regression, this project enforces physical structure through \*\*Input-Convex Neural Networks (ICNNs)\*\*, symmetry invariants, Sobolev value-and-gradient training, continuum mechanics diagnostics, and $\\mathrm{SO}(3)$ observer data augmentation.

# 

# \## Project Walkthrough

# 

# \### 1. Unconstrained Baseline \& Load-Path Weighting (`train\_weighted\_ffnn.py`)

# \* \*\*Baseline Model (`NaiveFFNN`):\*\* Maps the six independent components of the right Cauchy–Green tensor $\\mathbf{C} = \\mathbf{F}^T\\mathbf{F}$ directly to the nine components of the First Piola–Kirchhoff (PK1) stress tensor $\\mathbf{P}$ using `softplus` hidden layers\[cite: 4].

# \* \*\*Load-Path Norm Weighting (`WeightedMSE`):\*\* Scales sample contributions by the inverse mean Frobenius norm $1/w$ of each calibration load path (`biaxial`, `pure\_shear`, `uniaxial`) so paths with larger stress magnitudes do not dominate training\[cite: 3, 8].

# \* \*\*Evaluation:\*\* Benchmarks stress parity and component-wise trajectories on calibration data as well as unseen test paths (`biax\_test`, `mixed\_test`)\[cite: 8].

# 

# \### 2. Invariant-Based Physics-Augmented Neural Networks (`train\_invariant\_pann.py`)

# \* \*\*Polyconvex Architecture (`PANN`):\*\* Formulates strain energy $W^I(\\mathbf{F})$ as a sequential ICNN over symmetry invariants—such as $(I\_1, J, -J, I\_4, I\_5)$ for transverse isotropy—using `NonNegativeLinear` layers ($\\mathbf{W}\_{\\mathrm{pos}} = \\operatorname{softplus}(\\mathbf{W}\_{\\mathrm{raw}}) \\ge 0$) and `softplus` activations\[cite: 4].

# \* \*\*Automatic Differentiation:\*\* Computes PK1 stress directly via reverse-mode autodiff ($\\mathbf{P} = \\partial W^I / \\partial \\mathbf{F}$) and evaluates scalar strain energy via `.energy(F)`\[cite: 4, 10].

# \* \*\*Physical Diagnostics:\*\* Checks closed-loop thermodynamic work ($\\oint \\mathbf{P} : d\\mathbf{F}$), angular momentum symmetry ($\\mathbf{P}\\mathbf{F}^T = \\mathbf{F}\\mathbf{P}^T$), objectivity under rotation, stress-free reference behavior at $\\mathbf{F} = \\mathbf{I}$, strain-energy non-negativity, and volumetric growth conditions\[cite: 10, 15].

# 

# \### 3. Sobolev Training \& Single-Path Extrapolation (`sobolev\_pann\_experiments.py`)

# \* \*\*Loss Formulations (`losses.py`):\*\* Compares value-only supervision on strain energy $W$, gradient-only supervision on PK1 stress $\\mathbf{P}$, and combined \*\*Sobolev\*\* supervision (`LossStrategy2\_ValueAndGradient`) on both $W$ and $\\mathbf{P}$ using load-path normalizations\[cite: 3, 11].

# \* \*\*Cross-Path Generalization:\*\* Tests how well models calibrated on a single deformation mode (`uniaxial`, `pure\_shear`, or `biaxial`) extrapolate across multi-axial and unseen test paths while preserving thermodynamic consistency\[cite: 11].

# 

# \### 4. Sample Complexity \& Architecture Ablation on Concentric Paths (`concentric\_generalization\_study.py`)

# \* \*\*Multi-Mode Experiment Runner:\*\* Supports four modes via a central control panel:

# &#x20; \* `single\_inspect`: Single-split parity and component-wise stress inspection\[cite: 12].

# &#x20; \* `dataset\_sweep`: Sweeps calibration load-path counts across repeated random splits and saves summary `.npz` files\[cite: 12].

# &#x20; \* `arch\_ablation`: Sweeps `(n\_hidden, width)` configurations to compare test error vs. trainable parameter count\[cite: 12].

# &#x20; \* `plot\_only`: Regenerates generalization and architecture ablation plots from saved `.npz` results\[cite: 12].

# 

# \### 5. BCC Lattice Homogenization, Cubic Symmetry, \& $\\mathrm{SO}(3)$ Augmentation (`bcc\_data\_scaling.py`, `train\_cubic\_pann.py`, `deformation\_gradient\_pann\_objectivity.py`, `so3\_augmentation\_wf.py`)

# \* \*\*Output Scaling (`bcc\_data\_scaling.py`):\*\* Loads BCC metamaterial calibration and test trajectories and rescales outputs ($W^\* = aW$, $\\mathbf{P}^\* = a\\mathbf{P}$) so stress magnitudes sit near $\\mathcal{O}(1)$\[cite: 4, 13].

# \* \*\*Cubic Invariant PANN (`train\_cubic\_pann.py`):\*\* Uses `CubicPANN` over cubic invariants $(I\_1, I\_2, J, -J, I\_7, I\_{11})$ with `WeightedSobolevMSE` on strain energy values and stress gradients\[cite: 4, 12].

# \* \*\*Deformation-Gradient PANN (`deformation\_gradient\_pann\_objectivity.py`):\*\* Uses `DeformationGradientPANN` ($W^{\\mathbf{F}}$) on $(\\mathbf{F}, \\operatorname{cof}\\mathbf{F}, \\det\\mathbf{F}) \\in \\mathbb{R}^{19}$ with an unrestricted first layer followed by non-negative convex layers, and evaluates objectivity across uniformly sampled $\\mathrm{SO}(3)$ observers\[cite: 4, 13].

# \* \*\*$\\mathrm{SO}(3)$ Data Augmentation (`so3\_augmentation\_wf.py`):\*\* Augments training data with ensembles of $\\mathrm{SO}(3)$ observer rotations ($\\vert{}\\mathcal{G}\_{\\mathrm{obj}}\\vert{} \\in \\{1, 8, 16, 32, 64\\}$) and measures convergence of objectivity residuals and rotated-frame stress accuracy on disjoint test observers $\\mathcal{G}\_{\\mathrm{test}}$\[cite: 4, 14].

# 

# \## Repository Structure

# 

# hyperelasticity/

# ├── models.py                               # NaiveFFNN, NonNegativeLinear, PANN, SobolevPANN, CubicPANN, DeformationGradientPANN

# ├── losses.py                               # Load-path norms, MSE, WeightedMSE, and value/gradient/Sobolev loss strategies

# ├── data.py                                 # Hyperelastic, invariant, concentric, BCC scaling, and SO(3) augmentation utilities

# ├── verify\_physics.py                       # Thermodynamic loop, reference-state, growth, angular momentum, and SO(3) checks

# ├── plot\_recipes.py                         # Parity, component-wise stress, energy, scaling, sweep, and ablation plots

# ├── train\_weighted\_ffnn.py                  # Baseline FFNN calibration with load-path weighting

# ├── train\_invariant\_pann.py                 # Invariant PANN calibration and physics verification

# ├── sobolev\_pann\_experiments.py             # Value-only vs. gradient-only vs. Sobolev \& single-path studies

# ├── concentric\_generalization\_study.py      # Concentric load-path sample-complexity and architecture ablation study

# ├── bcc\_data\_scaling.py                     # BCC dataset loading, output scaling (a), and trajectory visualization

# ├── train\_cubic\_pann.py                     # Cubic-invariant PANN Sobolev calibration and verification on BCC data

# ├── deformation\_gradient\_pann\_objectivity.py# W^F model calibration and multi-observer SO(3) objectivity evaluation

# ├── so3\_augmentation\_wf.py                  # SO(3) observer augmentation sweep and convergence diagnostics

# ├── calibration/                            # Calibration load-path datasets

# ├── test/                                   # Held-out test load-path datasets

# ├── BCC\_dataset/                            # BCC lattice metamaterial calibration and test datasets

# └── pyproject.toml                          # Project metadata and dependency specifications

# 

# \## Setup \& Running Experiments

# 

# 1\. \*\*Create and activate an environment\*\* (using `uv` or your preferred Python environment manager) with the dependencies listed in `pyproject.toml` (`jax`, `equinox`, `klax`, `jaxtyping`, `numpy`, `scipy`, `matplotlib`)\[cite: 4, 15].

# 2\. \*\*Run a script from the `hyperelasticity` directory\*\*, for example:

# 

# python train\_weighted\_ffnn.py

# python train\_invariant\_pann.py

# python sobolev\_pann\_experiments.py

# python bcc\_data\_scaling.py

# python train\_cubic\_pann.py

# python deformation\_gradient\_pann\_objectivity.py

# python so3\_augmentation\_wf.py

# 

# \*(Note: `concentric\_generalization\_study.py` expects concentric `.txt` trajectories and a `strain\_energy` function—if you run it standalone, ensure `strain\_energy` is available or imported cleanly and set `CONCENTRIC\_DIR` or place the data in a local `concentric/` folder)\*

