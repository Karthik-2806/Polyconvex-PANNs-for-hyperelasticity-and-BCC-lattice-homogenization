# Polyconvex Physics-Augmented Neural Networks (PANNs) for Hyperelasticity & BCC Lattice Homogenization

A continuum-mechanics-informed deep learning codebase built with **JAX**, **Equinox**, and **Klax** to model hyperelastic constitutive behavior (`P = ∂W / ∂F`) and homogenized Body-Centered Cubic (BCC) lattice metamaterials. Rather than relying solely on unconstrained black-box regression, this project enforces physical structure through **Input-Convex Neural Networks (ICNNs)**, symmetry invariants, Sobolev value-and-gradient training, continuum mechanics diagnostics, and `SO(3)` observer data augmentation.

## Project Walkthrough

### 1. Unconstrained Baseline & Load-Path Weighting (`calibrate_weighted_ffnn.py`)

* **Baseline Model (`NaiveFFNN`):** Maps the six independent components of the right Cauchy–Green tensor `C = F^T F` directly to the nine components of the First Piola–Kirchhoff (PK1) stress tensor `P` using `softplus` hidden layers.
* **Load-Path Norm Weighting (`WeightedMSE`):** Scales sample contributions by the inverse mean Frobenius norm `1/w` of each calibration load path (`biaxial`, `pure_shear`, `uniaxial`) so paths with larger stress magnitudes do not dominate training.
* **Evaluation:** Benchmarks stress parity and component-wise trajectories on calibration data as well as unseen test paths (`biax_test`, `mixed_test`).

### 2. Invariant-Based Physics-Augmented Neural Networks (`calibrate_pann.py`)

* **Polyconvex Architecture (`PANN`):** Formulates strain energy `W^I(F)` as a sequential ICNN over symmetry invariants—such as `(I_1, J, -J, I_4, I_5)` for transverse isotropy—using `NonNegativeLinear` layers (`W_pos = softplus(W_raw) >= 0`) and `softplus` activations.
* **Automatic Differentiation:** Computes PK1 stress directly via reverse-mode autodiff (`P = ∂W^I / ∂F`) and evaluates scalar strain energy via `.energy(F)`.
* **Physical Diagnostics:** Checks closed-loop thermodynamic work (`∮ P : dF`), angular momentum symmetry (`P F^T = F P^T`), objectivity under rotation, stress-free reference behavior at `F = I`, strain-energy non-negativity, and volumetric growth conditions.

### 3. Sobolev Training & Single-Path Extrapolation (`calibrate_sobolev_pann.py`)

* **Loss Formulations (`losses.py`):** Compares value-only supervision on strain energy `W`, gradient-only supervision on PK1 stress `P`, and combined **Sobolev** supervision (`LossStrategy2_ValueAndGradient`) on both `W` and `P` using load-path normalizations.
* **Cross-Path Generalization:** Tests how well models calibrated on a single deformation mode (`uniaxial`, `pure_shear`, or `biaxial`) extrapolate across multi-axial and unseen test paths while preserving thermodynamic consistency.

### 4. Sample Complexity & Architecture Ablation on Concentric Paths (`generalization_and_architecture_study.py`)

* **Multi-Mode Experiment Runner:** Supports four modes via a central control panel:
  * `single_inspect`: Single-split parity and component-wise stress inspection.
  * `dataset_sweep`: Sweeps calibration load-path counts across repeated random splits and saves summary `.npz` files.
  * `arch_ablation`: Sweeps `(n_hidden, width)` configurations to compare test error vs. trainable parameter count.
  * `plot_only`: Regenerates generalization and architecture ablation plots from saved `.npz` results.

### 5. BCC Lattice Homogenization, Cubic Symmetry, & `SO(3)` Augmentation (`bcc_data_scaling.py`, `calibrate_cubic_pann.py`, `deformation_gradient_pann.py`, `so3_augmentation_of_def_grad_pann.py`)

* **Output Scaling (`bcc_data_scaling.py`):** Loads BCC metamaterial calibration and test trajectories and rescales outputs (`W* = a W`, `P* = a P`) so stress magnitudes sit near `O(1)`.
* **Cubic Invariant PANN (`calibrate_cubic_pann.py`):** Uses `CubicPANN` over cubic invariants `(I_1, I_2, J, -J, I_7, I_11)` with `WeightedSobolevMSE` on strain energy values and stress gradients.
* **Deformation-Gradient PANN (`deformation_gradient_pann.py`):** Uses `DeformationGradientPANN` (`W^F`) on `(F, cof F, det F) in R^19` with an unrestricted first layer followed by non-negative convex layers, and evaluates objectivity across uniformly sampled `SO(3)` observers.
* **`SO(3)` Data Augmentation (`so3_augmentation_of_def_grad_pann.py`):** Augments training data with ensembles of `SO(3)` observer rotations (`|G_obj| in {1, 8, 16, 32, 64}`) and measures convergence of objectivity residuals and rotated-frame stress accuracy on disjoint test observers `G_test`.

## Repository Structure

```text
hyperelasticity/
├── models.py                                # NaiveFFNN, NonNegativeLinear, PANN, SobolevPANN, CubicPANN, DeformationGradientPANN
├── losses.py                                # Load-path norms, MSE, WeightedMSE, and value/gradient/Sobolev loss strategies
├── data.py                                  # Hyperelastic, invariant, concentric, BCC scaling, and SO(3) augmentation utilities
├── verify_physics.py                        # Thermodynamic loop, reference-state, growth, angular momentum, and SO(3) checks
├── plot_recipes.py                          # Parity, component-wise stress, energy, scaling, sweep, and ablation plots
├── calibrate_weighted_ffnn.py               # Baseline FFNN calibration with load-path weighting
├── calibrate_pann.py                        # Invariant PANN calibration and physics verification
├── calibrate_sobolev_pann.py                # Value-only vs. gradient-only vs. Sobolev & single-path studies
├── generalization_and_architecture_study.py # Concentric load-path sample-complexity and architecture ablation study
├── bcc_data_scaling.py                      # BCC dataset loading, output scaling (a), and trajectory visualization
├── calibrate_cubic_pann.py                  # Cubic-invariant PANN Sobolev calibration and verification on BCC data
├── deformation_gradient_pann.py             # W^F model calibration and multi-observer SO(3) objectivity evaluation
├── so3_augmentation_of_def_grad_pann.py     # SO(3) observer augmentation sweep and convergence diagnostics
├── calibration/                             # Calibration load-path datasets
├── test/                                    # Held-out test load-path datasets
├── BCC_dataset/                             # BCC lattice metamaterial calibration and test datasets
└── pyproject.toml                           # Project metadata and dependency specifications
```

## Setup & Running Experiments

1. **Create and activate an environment** (using `uv` or your preferred Python environment manager) with the dependencies listed in `pyproject.toml` (`jax`, `equinox`, `klax`, `jaxtyping`, `numpy`, `scipy`, `matplotlib`).
2. **Run a script from the `hyperelasticity` directory**, for example:

```bash
python calibrate_weighted_ffnn.py
python calibrate_pann.py
python calibrate_sobolev_pann.py
python bcc_data_scaling.py
python calibrate_cubic_pann.py
python deformation_gradient_pann.py
python so3_augmentation_of_def_grad_pann.py
```

*(Note: `generalization_and_architecture_study.py` expects concentric `.txt` trajectories and a `strain_energy` function—if you run it standalone, ensure `strain_energy` is available or imported cleanly and set `CONCENTRIC_DIR` or place the data in a local `concentric/` folder.)*