# Self-Improving PyTorch Implementation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A PyTorch implementation of Self-Improving for the PointMass environment. This project demonstrates how to train a policy using a two-stage approach: supervised fine-tuning followed by self-improvement with REINFORCE.

## 📋 Overview

This is a reinforcement learning algorithm that learns to predict the time-to-success while simultaneously learning a policy. This implementation features:

- **PointMass Environment**: A 2D point mass navigation task
- **PD Controller Data Generation**: Generate expert demonstrations using a PD controller
- **Stage 1 - Supervised Fine-Tuning**: Train the model on expert demonstrations
- **Stage 2 - Self-Improvement**: Improve the policy using REINFORCE with time-to-success predictions
- **Visualization Tools**: Generate trajectory videos and prediction plots

## 🚀 Installation

### Option 1: Local Installation


#### Prerequisites

- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv) (recommended) 

#### Setup with uv

```bash
# Clone the repository
git clone <your-repository-url>
cd pointmass-timer

# Install dependencies and project
uv pip install -e .

# For development dependencies
uv pip install -e ".[dev]"
```

### Option 2: Docker Installation (Recommended for Mac Intel)

If you're on Mac Intel or want a containerized environment, Docker is the easiest way to run this project.

#### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) installed on your system
- At least 4GB of RAM allocated to Docker

#### Dockerfile

```dockerfile
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MPLBACKEND=agg

# Install system dependencies for OpenGL rendering and other utilities
RUN apt-get update && apt-get install -y \
    libgl1-mesa-dev \
    libgl1-mesa-glx \
    libosmesa6-dev \
    libglew-dev \
    mesa-utils \
    patchelf \
    gcc \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY pointmass_timer/ ./pointmass_timer/

# Install dependencies and project
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --system -e .

# Create directory for checkpoints
RUN mkdir -p checkpoints

# Expose port for Jupyter (optional)
EXPOSE 8888

```


### Project Structure

```
self-improving-efms.github.io/
├── pointmass_timer/
│   ├── config/                 # Configuration files
│   │   └── default.yaml
│   ├── envs/                   # PointMass environment
│   │   └── pointmass.py
│   ├── data/                   # Dataset generation and handling
│   │   └── dataset.py
│   ├── models/                  # Neural network models
│   │   └── timer_networks.py
│   ├── training/                 # Training modules
│   │   ├── stage1_sft.py        # Stage 1: Supervised Fine-Tuning
│   │   └── stage2_reinforce.py   # Stage 2: REINFORCE
│   ├── utils/                    # Utilities
│   │   ├── distance_converter.py
│   │   └── visualization.py
│   └── main.py                    # Main entry point
├── checkpoints/                   # Saved model checkpoints
├── pyproject.toml                   # Project configuration
└── README.md                        # This file
```

## 🎯 Running Experiments

### Quick Start

Run the complete pipeline (dataset generation + Stage 1 + Stage 2 + visualization) with default settings:

```bash
uv run python pointmass_timer/main.py --mode all --config pointmass_timer/config/default.yaml
```

### Step-by-Step Execution

#### 1. Generate Dataset

Generate expert demonstrations using a PD controller:

```bash
uv run python pointmass_timer/main.py --mode generate --config pointmass_timer/config/default.yaml
```

This will create `pointmass_dataset.pkl` containing trajectories.

#### 2. Stage 1: Supervised Fine-Tuning

Train the model on the generated dataset:

```bash
uv run python pointmass_timer/main.py --mode stage1 --config pointmass_timer/config/default.yaml
```

The trained model will be saved to `checkpoints/stage1.pt`.

#### 3. Stage 2: Self-Improvement with REINFORCE

Improve the policy using REINFORCE:

```bash
uv run python pointmass_timer/main.py --mode stage2 --config pointmass_timer/config/default.yaml
```

The improved model will be saved to `checkpoints/stage2.pt`.

#### 4. Visualize Results

Generate trajectory videos and evaluation metrics:

```bash
uv run python pointmass_timer/main.py --mode visualize --config pointmass_timer/config/default.yaml --checkpoint_stage2 checkpoints/stage2.pt
```

This will create:
- `trajectory_1.mp4` to `trajectory_5.mp4` - Individual trajectory videos
- Evaluation statistics in the console output

### Custom Configuration

You can modify `pointmass_timer/config/default.yaml` to adjust:

- Environment parameters
- Dataset size and generation settings
- Model architecture
- Training hyperparameters
- Visualization settings

Example configuration snippet:

```yaml
# Data generation
data:
  num_episodes: 10000        # Number of episodes to generate
  num_waypoints_per_episode: 5
  train_ratio: 0.9

# Training
training:
  global_minibatch_size: 256
  num_minibatches: 128
  learning_rate: 0.0003
  stage1_num_steps: 32768     # Number of SGD steps for Stage 1
  stage2_num_steps: 2048       # Number of REINFORCE steps for Stage 2
  gamma: 0.9                   # Discount factor for REINFORCE
```

### Small-Scale Testing

For quick testing with smaller parameters:

```yaml
# Modify config/default.yaml
data:
  num_episodes: 100
  num_waypoints_per_episode: 2

training:
  global_minibatch_size: 64
  num_minibatches: 32
  stage1_num_steps: 1000
  stage2_num_steps: 200
```

## 📊 Results

After successful training, you should see:

- **Stage 1**: Training and validation loss curves
- **Stage 2**: REINFORCE loss, success rate, return statistics, and episode length plots
- **Visualization**: MP4 videos showing the policy in action with time-to-success predictions

Example evaluation output:
```
Evaluating policy...
Success Rate: 0.88
Returns: -53.05 +/- 44.19
Episode Lengths: 63.36 +/- 47.49
Max Episode Length: 140
Min Episode Length: 1
```