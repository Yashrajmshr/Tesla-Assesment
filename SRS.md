# Software Requirements Specification (SRS)
## Multi-Agent Autonomous Highway Driving System (MARL)

---

## 1. Introduction

### 1.1 Purpose
The purpose of this document is to define the software requirements for the Multi-Agent Autonomous Highway Driving System. This system utilizes Multi-Agent Reinforcement Learning (MARL) to train a fleet of autonomous vehicles to navigate a simulated highway environment safely and efficiently.

### 1.2 Document Conventions
This document follows standard IEEE SRS formatting. Terms such as `MAPPO` (Multi-Agent Proximal Policy Optimization), `Dec-POMDP` (Decentralized Partially Observable Markov Decision Process), and `CTDE` (Centralized Training, Decentralized Execution) are used strictly in their reinforcement learning contexts.

### 1.3 Intended Audience and Reading Suggestions
This document is intended for AI researchers, machine learning engineers, and software developers involved in autonomous vehicle simulation. Readers should have a foundational understanding of Reinforcement Learning (RL), specifically policy gradient methods and multi-agent coordination.

### 1.4 Product Scope
The software simulates a multi-agent highway environment where autonomous vehicles operate under partial observability. The primary goal of the trained agents is to minimize travel time (maximize speed) while adhering to a strict safety constraint (minimizing the probability of collision per 1000 km). The system provides the complete pipeline: environment configuration, neural network architecture, MAPPO training loop, Lagrangian constraint enforcement, and evaluation/visualization dashboards.

### 1.5 References
- `highway-env`: A minimalist environment for decision-making in autonomous driving (Farama Foundation).
- MAPPO Algorithm: Multi-Agent Proximal Policy Optimization implementation details.
- Lagrangian Constrained RL: Methods for enforcing hard constraints in reinforcement learning.

---

## 2. Overall Description

### 2.1 Product Perspective
This system is a standalone research and simulation tool. It acts as a wrapper around the open-source `highway-env` simulator, injecting custom multi-agent reward shaping, observation masking, and a custom distributed training architecture.

### 2.2 Product Functions
- **Simulate Highway Traffic:** Render and step through a multi-lane highway environment with a mix of RL-controlled agents and background IDM (Intelligent Driver Model) vehicles.
- **Enforce Partial Observability:** Restrict each agent's observation space to a local sensor radius (e.g., 150m) to simulate real-world sensor limitations.
- **Centralized Training (CTDE):** Utilize a centralized Critic network that observes the global state of the environment to stabilize the training of individual agents.
- **Decentralized Execution:** Allow individual Actor networks to make driving decisions (lane changes, acceleration/deceleration) using only local observations.
- **Safety Enforcement:** Dynamically adjust the training penalty for collisions using a Lagrangian dual variable to keep the collision rate below a target threshold per 1000 km.
- **Metrics Dashboard:** Generate visualizations for training progress, including reward curves, speed averages, and collision rates.

### 2.3 User Classes and Characteristics
- **ML/AI Engineers:** Users who will modify hyperparameters, tweak reward functions, and analyze training metrics. They interact primarily via CLI and Python scripts.

### 2.4 Operating Environment
- **OS:** Windows / Linux / macOS.
- **Runtime:** Python 3.10+.
- **Dependencies:** `torch`, `gymnasium`, `highway-env`, `numpy`, `pandas`, `matplotlib`, `tensorboard`.
- **Hardware:** Multi-core CPU is required; GPU (CUDA) is highly recommended for accelerated training.

### 2.5 Design and Implementation Constraints
- The system must adhere strictly to the Dec-POMDP formulation; agents cannot share live sensor data during execution.
- The environment step frequency and policy frequency are constrained by the underlying `highway-env` simulator parameters.

### 2.6 Assumptions and Dependencies
- It is assumed that the `highway-env` library maintains API stability with `gymnasium`.
- Background traffic behaves according to the deterministic IDM model, providing a predictable yet dynamic obstacle set for the RL agents.

---

## 3. External Interface Requirements

### 3.1 User Interfaces
- **Command Line Interface (CLI):** Users trigger training (`train.py`) and evaluation (`evaluate.py`) via the terminal, passing optional arguments like `--episodes`, `--device`, and `--checkpoint`.
- **Live Rendering:** A PyGame-based 2D overhead view of the highway, showing vehicle trajectories and agent decisions during evaluation.
- **Visual Dashboards:** TensorBoard web interface (`localhost:6006`) and static Matplotlib PNG dashboards generated post-training.

### 3.2 Hardware Interfaces
No specific hardware interfaces are required beyond standard CPU/GPU compute nodes.

### 3.3 Software Interfaces
- **Gymnasium API:** The system interfaces with `highway-env` using the standard Gym `reset()`, `step()`, and `render()` protocols.
- **PyTorch API:** All neural network definitions, gradient computations, and tensor manipulations interface with the Torch backend.

---

## 4. System Features

### 4.1 Multi-Agent PPO (MAPPO) Core
- **Description:** The core learning algorithm. It updates policy weights based on generalized advantage estimation (GAE) over collected rollouts.
- **Inputs:** Replay buffer containing states, actions, rewards, and global states.
- **Outputs:** Updated weights for the Actor and Critic networks.

### 4.2 Decentralized Partial Observability Model
- **Description:** A masking layer in the environment wrapper that zeroes out data of vehicles outside a specified radius (e.g., 150m) from each ego-agent.
- **Inputs:** Raw global kinematics from `highway-env`.
- **Outputs:** Filtered, local 1D observation arrays for each agent.

### 4.3 Lagrangian Safety Constraint
- **Description:** A dynamic penalty system that tracks the rolling collision rate per 1000 km. If the rate exceeds the threshold (e.g., 0.5), a lambda ($\lambda$) multiplier increases via gradient ascent, heavily penalizing unsafe actions.
- **Inputs:** Collision boolean flags from the environment; total distance driven.
- **Outputs:** Adjusted actor loss function incorporating the safety penalty.

### 4.4 Rollout Buffer & Experience Collection
- **Description:** A memory buffer that stores multi-agent transitions for PPO updates.
- **Inputs:** `(obs, action, reward, log_prob, value, done, global_state)` per timestep.
- **Outputs:** Batched tensors for the MAPPO update phase.

---

## 5. Other Nonfunctional Requirements

### 5.1 Performance Requirements
- The simulation must run fast enough to complete 5,000 episodes (approx. 1,000,000 timesteps) within 3 hours on a standard multi-core CPU.
- Memory footprint should remain below 4GB during standard training rollouts.

### 5.2 Safety Requirements
- **Simulated Safety:** The primary goal of the software is to achieve a collision rate of strictly `< 0.5` collisions per 1000 driven kilometers.

### 5.3 Software Quality Attributes
- **Configurability:** All major hyperparameters (network size, learning rates, sensor range, traffic density) must be centralized in a single `config.py` file to prevent hardcoded magic numbers.
- **Modularity:** The environment wrapper, RL agent, training loop, and visualization modules must be decoupled to allow swapping out algorithms or environments in the future.

---
*End of Document*
