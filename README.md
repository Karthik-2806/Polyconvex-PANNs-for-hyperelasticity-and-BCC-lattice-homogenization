Polyconvex Physics-Augmented Neural Networks (PANNs) for Hyperelasticity & BCC Lattice Homogenization
A continuum-mechanics-informed deep learning codebase built with JAX, Equinox, and Klax to model hyperelastic constitutive behavior ($\mathbf{P} = \partial W / \partial \mathbf{F}$) and homogenized Body-Centered Cubic (BCC) lattice metamaterials. Rather than relying solely on unconstrained black-box regression, this project enforces physical structure through Input-Convex Neural Networks (ICNNs), symmetry invariants, Sobolev value-and-gradient training, continuum mechanics diagnostics, and $\mathrm{SO}(3)$ observer data augmentation.
---
Project Walkthrough
1. Unconstrained Baseline & Load-Path Weighting (`train_weighted_ffnn.py`)
Baseline Model (`NaiveFFNN`): Maps the six independent components of the right Cauchy–Green tensor $\mathbf{C} = \mathbf{F}^\top \mathbf{F}$ directly to the nine components of the First Piola–Kirchhoff (PK1) stress tensor $\mathbf{P}$ using `softplus` hidden layers.
Load-Path Norm Weighting (`WeightedMSE`): Scales sample contributions by the inverse mean Frobenius norm $1/w$ of each calibration load path (`biaxial`, `pure_shear`, `uniaxial`) so paths with larger stress magnitudes do not dominate training.
Evaluation: Benchmarks stress parity and component-wise trajectories on calibration data as well as unseen test paths (`biax_test`, `mixed_test`).
2. Invariant-Based Physics-Augmented Neural Networks (`train_invariant_pann.py`)
Polyconvex Architecture (`PANN`): Formulates strain energy $W^I(\mathbf{F})$ as a sequential ICNN over symmetry invariants—such as $(I_1, J, -J, I_4, I_5)$ for transverse isotropy—using `NonNegativeLinear` layers ($W_{\text{pos}} = \text{softplus}(W_{\text{raw}}) \ge 0$) and `softplus` activations.
Automatic Differentiation: Computes PK1 stress directly via reverse-mode autodiff ($\mathbf{P} = \partial W^I / \partial \mathbf{F}$) and evaluates scalar strain energy via `.energy(F)`.
Physical Diagnostics: Checks closed-loop thermodynamic work ($\oint \mathbf{P} : d\mathbf{F}$), angular momentum symmetry ($\mathbf{P}\mathbf{F}^\top = \mathbf{F}\mathbf{P}^\top$), objectivity under rotation, stress-free reference behavior at $\mathbf{F} = \mathbf{I}$, strain-energy non-negativity, and volumetric growth conditions.
3. Sobolev Training & Single-Path Extrapolation (`sobolev_pann_experiments.py`)
Loss Formulations (`losses.py`): Compares value-only supervision on strain energy $W$, gradient-only supervision on PK1 stress $\mathbf{P}$, and combined Sobolev supervision (`LossStrategy2_ValueAndGradient`) on both $W$ and $\mathbf{P}$ using load-path normalizations.
Cross-Path Generalization: Tests how well models calibrated on a single deformation mode (`uniaxial`, `pure_shear`, or `biaxial`) extrapolate across multi-axial and unseen test paths while preserving thermodynamic consistency.
4. Sample Complexity & Architecture Ablation on Concentric Paths (`concentric_generalization_study.py`)
Multi-Mode Experiment Runner: Supports four modes via a central control panel:
`single_inspect`: Single-split parity and component-wise stress inspection.
`dataset_sweep`: Sweeps calibration load-path counts across repeated random splits and saves summary `.npz` files.
`arch_ablation`: Sweeps `(n_hidden, width)` configurations to compare test error vs. trainable parameter count.
`plot_only`: Regenerates generalization and architecture ablation plots from saved `.npz` results.
5. BCC Lattice Homogenization, Cubic Symmetry, & $\mathrm{SO}(3)$ Augmentation
Output Scaling (`bcc_data_scaling.py`): Loads BCC metamaterial calibration and test trajectories and rescales outputs ($W^* = a W$, $\mathbf{P}^* = a \mathbf{P}$) so stress magnitudes sit near $\mathcal{O}(1)$.
Cubic Invariant PANN (`train_cubic_pann.py`): Uses `CubicPANN` over cubic invariants $(I_1, I_2, J, -J, I_7, I_{11})$ with `WeightedSobolevMSE` on strain energy values and stress gradients.
Deformation-Gradient PANN (`deformation_gradient_pann_objectivity.py`): Uses `DeformationGradientPANN` ($W^F$) on $(\mathbf{F}, \operatorname{cof}\mathbf{F}, \det\mathbf{F})$ in $\mathbb{R}^{19}$ with an unrestricted first layer followed by non-negative convex layers, and evaluates objectivity across uniformly sampled $\mathrm{SO}(3)$ observers.
$\mathrm{SO}(3)$ Data Augmentation (`so3_augmentation_wf.py`): Augments training data with ensembles of $\mathrm{SO}(3)$ observer rotations ($|\mathcal{G}{\text{obj}}| \in {1, 8, 16, 32, 64}$) and measures convergence of objectivity residuals and rotated-frame stress accuracy on disjoint test observers $\mathcal{G}{\text{test}}$.
---
Repository Structure
```text
hyperelasticity/
├── models.py                                # NaiveFFNN, NonNegativeLinear, PANN, SobolevPANN, CubicPANN, DeformationGradientPANN
├── losses.py                                # Load-path norms, MSE, WeightedMSE, and value/gradient/Sobolev loss strategies
├── data.py                                  # Hyperelastic, invariant, concentric, BCC scaling, and SO(3) augmentation utilities
├── verify_physics.py                        # Thermodynamic loop, reference-state, growth, angular momentum, and SO(3) checks
├── plot_recipes.py                          # Parity, component-wise stress, energy, scaling, sweep, and ablation plots
├── train_weighted_ffnn.py                   # Baseline FFNN calibration with load-path weighting
├── train_invariant_pann.py                  # Invariant PANN calibration and physics verification
├── sobolev_pann_experiments.py              # Value-only vs. gradient-only vs. Sobolev & single-path studies
├── concentric_generalization_study.py       # Concentric load-path sample-complexity and architecture ablation study
├── bcc_data_scaling.py                      # BCC dataset loading, output scaling (a), and trajectory visualization
├── train_cubic_pann.py                      # Cubic-invariant PANN Sobolev calibration and verification on BCC data
├── deformation_gradient_pann_objectivity.py # W^F model calibration and multi-observer SO(3) objectivity evaluation
├── so3_augmentation_wf.py                   # SO(3) observer augmentation sweep and convergence diagnostics
├── calibration/                             # Calibration load-path datasets
├── test/                                    # Held-out test load-path datasets
├── BCC_dataset/                             # BCC lattice metamaterial calibration and test datasets
└── pyproject.toml                           # Project metadata and dependency specifications
```
---
Setup & Running Experiments
1. Environment Setup
Create and activate a virtual environment inside the `hyperelasticity` directory using `uv` (or standard `venv` + `pip`) and install the dependencies defined in `pyproject.toml` (`jax`, `equinox`, `klax`, `jaxtyping`, `numpy`, `scipy`, `matplotlib`):
```bash
# Using uv
uv venv
uv pip install -e .
```
```bash
# Or using standard Python venv + pip
python -m venv .venv
source .venv/bin/activate      # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```
2. Running the Scripts
Run any of the experiment scripts from the `hyperelasticity` directory:
```bash
# 1. Baseline FFNN with load-path norm weighting
python train_weighted_ffnn.py

# 2. Invariant-based PANN calibration & physics verification
python train_invariant_pann.py

# 3. Sobolev (value + gradient) training & single-path extrapolation
python sobolev_pann_experiments.py

# 4. Concentric path sample-complexity & architecture ablation
python concentric_generalization_study.py

# 5. BCC lattice dataset preparation & output scaling diagnostics
python bcc_data_scaling.py

# 6. Cubic-invariant PANN calibration & verification on BCC data
python train_cubic_pann.py

# 7. Deformation-gradient PANN (W^F) & multi-observer SO(3) objectivity check
python deformation_gradient_pann_objectivity.py

# 8. SO(3) observer data augmentation sweep for W^F
python so3_augmentation_wf.py
```
> **Note on `concentric_generalization_study.py`:** Ensure your concentric trajectory dataset is placed in a local `concentric/` folder (or update `CONCENTRIC_DIR` in the script's control panel) and that the analytical `strain_energy` reference function is imported properly before running.