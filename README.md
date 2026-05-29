# WindROM POD Racer

A parametric Reduced-Order Model (ROM) for learning **parameter- and time-dependent PDE dynamics** in complex flow scenarios.

The model combines:

* A **CNN-based autoencoder** for spatial compression
* A **self-attention / cross-attention Transformer** for temporal and parametric dynamics

The latent space dimension is controlled with:

```bash
--num_obs
```

---

# Model Architecture

## Autoencoder (CNN)

The convolutional autoencoder compresses high-dimensional flow fields into a latent representation.

Parameter dependency is injected directly into the autoencoder:

* **Encoder parameterization:** `CNN.py` line 58
* **Decoder parameterization:** `CNN.py` line 66

---

## Transformer Dynamics Model

The Transformer operates in latent space and predicts future latent states.

### Self-Attention

Learns temporal evolution by predicting the next latent token from previous latent states.

### Cross-Attention

Conditions predictions on the physical parameters (e.g. inflow velocity).

This allows the model to generalize across different flow regimes and parameter configurations.

---

# Dataset Structure

The dataset is stored as a dictionary with four elements:

---

## `fields`

Parametric space-time flow fields.

Shape:

```python
fields.shape = [5, T, 3, nx, ny]
```

Contains 5 different inflow velocities and 3 physical fields:

1. `U`
2. `V`
3. `Vorticity`

### Training Configuration

Two parameter trajectories are discarded during training.

This selection is hardcoded in:

```python
DynSystem_Data.py
```

at line 24 using:

```python
traj_to_keep
```

Recommended strategy:

* discard one interpolation sample
* discard one extrapolation sample

After selection:

```python
train/test data shape = [3, T, 3, nx, ny]
```

The train/test split is performed **along the time dimension**:

```python
train_data = [3, T_train, 3, nx, ny]
test_data  = [3, T_test, 3, nx, ny]
```

---

## `forces`

Parameter-dependent 1D time signals.

Shape:

```python
forces.shape = [5, T, force_dim]
```

Current configuration:

```python
force_dim = 4
```

Signals are stored in the following order:

1. Total force (`Ctot`)
2. Lift coefficient (`Cl`)
3. Drag coefficient (`Cd`)
4. Pitching moment (`Cm`)

The train/test split follows the same structure as the flow fields.

---

## `params`

Physical parameters associated with each trajectory.

Shape:

```python
params.shape = [5, param_dim]
```

Current configuration:

```python
param_dim = 1
```

Only the inflow velocity is considered.

Notes:

* Parameters are time-independent
* No train/test split is applied
* Discarded trajectories are excluded from evaluation

---

## `scales`

Normalization statistics for the dataset.

Normalization is applied:

* parameter-wise
* field-wise
* force-wise

For each trajectory, the following quantities are normalized independently:

* `U`
* `V`
* `Vorticity`
* `Ctot`
* `Cd`
* `Cl`
* `Cm`

Each variable is normalized to:

* zero mean
* unit variance

The corresponding scaling parameters are stored in:

```python
scales
```

---

# Data Generation

To generate the dataset:

1. Import:

```bash
cfs/klemming/projects/supr/kthmech/ycl/share_VAWT/parametric_uRANS
```

from **Dardel**

2. Run:

```bash
python data_generation.py
```

---

# Training

Train the model with:

```bash
python main.py
```

---

# Evaluation

An evaluation notebook is provided to:

* visualize reconstructions
* analyze rollout predictions
* compare interpolation vs extrapolation performance
* evaluate force predictions

---

# Summary

WindROM POD Racer learns low-dimensional representations of parametric fluid dynamics and evolves them through attention-based sequence modeling.

The framework is designed for:

* nonlinear flow dynamics
* parametric generalization
* reduced-order modeling
* long-time prediction of PDE systems
