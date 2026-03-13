# Self-Improving EFM - JAX Reproduction

## 1. Project Overview
This project reproduces the Self-Improving Embodied Flow Matching algorithm. By building the `dm_control` physics simulation environment under the `JAX` framework, we reconstruct the trajectory generation logic for embodied agents in complex physical spaces.

This project focuses on two key research concepts:
* **Predictive Learning**: Building model-based dynamic simulations to allow the agent to predict future physical states in its "mind."
* **Latent Planning**: Utilizing Flow Matching algorithms to perform trajectory optimization in abstract state spaces, enabling efficient action sequence generation.

---

## 2. Engineering Environment (The "Docker-First" Approach)
Due to the high dependency of `jaxlib` on underlying CUDA/compilation environments, this project uses a **containerized deployment scheme** to ensure high reproducibility across different hardware architectures.

### Quick Start
1. **Build Environment**:
   ```bash
   docker build -t efms-jax .
   docker run -it --rm -p 8888:8888 -v "$(pwd)":/app efms-jax

---

## 3. Technical Troubleshooting & Environment Configuration
To maintain stability across newer `JAX`/`Matplotlib` releases and the legacy codebase, we have implemented the following core fixes:

### 3.1 Dependency Management
To ensure full compatibility between core `JAX` components and the underlying computation library (`jaxlib`), please configure the following core dependency versions in your `pyproject.toml` or `requirements.txt`. This strictly prevents common runtime version mismatch errors and environment instability.

```toml
# Recommended versions for stable API access
dependencies = [
    "jax==0.4.19",
    "jaxlib==0.4.19",
    "dm-haiku==0.0.12",
    "optax==0.1.7",
    "scipy==1.10.1",
    "tensorflow==2.15.0",
    "tensorflow-probability==0.23.0",
    "dm-control",
    "mujoco",
    "mediapy",
    "moviepy",
    "matplotlib",
    "numpy<2.0.0",
    "jupyter",
]
```
### 3.2 JAX Tree API Migration
**Issue:** `AttributeError: module 'jax' has no attribute 'tree'` and subsequent failures in `jax.tree.map` due to recent JAX refactoring.

**Fix:** Injected a dynamic patch to ensure backward compatibility without modifying existing source code.
```python
import jax
# Dynamically alias tree_util to jax.tree for compatibility
if not hasattr(jax, 'tree'):
    jax.tree = jax.tree_util
if not hasattr(jax.tree, 'map'):
    setattr(jax.tree, 'map', jax.tree_util.tree_map)
```
---

### 3.3 Matplotlib Legacy API Support
**Issue:** `AttributeError: 'FigureCanvasAgg' object has no attribute 'tostring_rgb'`.

**Fix:** Updated the rendering pipeline to use `buffer_rgba()` and truncated the alpha channel to maintain compatibility with modern Matplotlib versions.