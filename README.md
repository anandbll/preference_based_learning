# Preference-Based Learning (PBL) Library

A modular, research-oriented Python library that integrates Reinforcement Learning (specifically Soft Actor-Critic) and Meta-RL (PEARL) with active Preference-Based Learning. This library allows agents to learn complex policies directly from comparative trajectory feedback/preferences (e.g., human-in-the-loop or teacher preferences) rather than requiring manually engineered reward functions.

---

## 🌟 Key Features

- **RL Agent Support:** Includes a custom PyTorch implementation of the [Soft Actor-Critic (SAC)](https://arxiv.org/abs/1801.01290) algorithm.
- **Multiple Preference Learning Models:**
  - **Neural Ensemble Model (`NeuralModel`):** Learns preferences via an ensemble of Multi-Layer Perceptrons trained with cross-entropy loss.
  - **Bayesian Model (`BayesianModel`):** Utilizes Metropolis-Hastings Markov Chain Monte Carlo (MCMC) sampling to infer posterior belief over the user's reward parameters.
  - **Gaussian Process Model (`GaussianModel`):** Models the reward function non-parametrically using Gaussian Processes and Laplace approximation.
- **Active Query Sampling Strategies:**
  - Uniform sampling
  - Disagreement-based sampling
  - Entropy-based sampling
  - K-Center clustering
  - Hybrid active strategies (K-Center + Disagreement / Entropy)
- **Flexible Workspaces:** Modules for active preference training (`Workspace`), pure SAC training (`SacWorkspace`), meta active preference learning (`MetaWorkspace`), and multitask environments (`MultiTaskWorkspace`).
- **CNN-based Architecture Support:** Built-in support for processing occupancy grids and 2D arrays, specifically designed for tasks like social navigation.

---

## 📁 Repository Structure

```text
├── pbl/                      # Core codebase
│   ├── agent/                # SAC actor, critic, and neural network architectures (MLP & CNN)
│   ├── algo/                 # Training and testing workspace orchestrators
│   ├── replay_buffer/        # Experience replay buffer with reward relabeling support
│   ├── reward_model/         # Preference reward models (Neural, Bayesian, Gaussian Process)
│   ├── default.py            # Default PEARL/SAC experiment hyperparameter settings
│   └── utils.py              # Environment creation wrappers, seeding, and logger utilities
├── tests/                    # Unit and integration test suites
├── main.py                   # Main script/entrypoint for training runs
├── environment.yaml          # Conda environment definition file
├── requirements.txt          # Python dependencies
├── setup.cfg                 # Metadata and packaging configuration
└── pyproject.toml            # Python packaging build-system definitions
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (recommended for neural model and SAC training, fallback to CPU is supported)

### 1. Set Up Conda Environment
Use the provided `environment.yaml` file to create and configure a Conda environment:
```bash
conda env create -f environment.yaml
conda activate pbl
```

### 2. Install Package Dependencies
Install the package in editable mode:
```bash
pip install -e .
```
Alternatively, install packages directly via pip:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Training an Agent
The main entrypoint for the preference-based learning training pipeline is `main.py`. This script configures the SAC agent, selects a preference model (e.g. `NeuralModel`), defines the target environment (e.g. `SocialNavigation-v0`), and starts training:

```bash
python main.py
```

### Adjusting Configurations
Configurations are managed hierarchically using `exputils.AttrDict`. You can configure hyperparameters in `main.py`:

```python
config = eu.AttrDict(
    num_train_steps=1e5,
    device="cuda",              # Use "cuda" or "cpu"
    seed=0,
    max_feedback=2800,          # Maximum number of comparative labels from the teacher
    reward_model=eu.AttrDict(
        cls=NeuralModel,
        config=eu.AttrDict(
            mb_size=100,
            n_ensemble=3
        )
    )
)
```

