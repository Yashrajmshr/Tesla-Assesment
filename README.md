# Multi-Agent Autonomous Highway Driving (MARL)

A **Decentralized Partially Observable MDP (Dec-POMDP)** system where autonomous vehicles cooperate on a highway to **minimize travel time** while keeping collision probability **below a defined safety threshold**.

---

## Architecture

```
┌───────────────────────────────────────────────────────┐
│             Centralized Training (MAPPO)               │
│  ┌─────────────────────────────────────────────────┐  │
│  │  Centralized Critic (global state → V(s))       │  │
│  └─────────────────────────────────────────────────┘  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────┐  │
│  │ Actor_0  │  │ Actor_1  │  │ Actor_2  │  │  ... │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────┘  │
│       ↑ local obs only (partial observability)        │
└───────────────────────────────────────────────────────┘
           ↕ parameter sharing across agents
┌───────────────────────────────────────────────────────┐
│            highway-env Simulator                       │
│   4 controlled agents + 8 background IDM vehicles     │
│   4 lanes × 1000m road | 150m sensor range            │
└───────────────────────────────────────────────────────┘
```

## Safety Mechanism

**Lagrangian Constrained RL:**
```
max_θ  E[Σ R_t]
s.t.   collision_rate_per_1000km ≤ 0.5
```
The dual variable λ automatically tightens/relaxes policy pressure based on constraint violation.

---

## Quick Start

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Train (5000 episodes, ~45 min CPU)
```bash
python train.py
```
Optional flags:
```bash
python train.py --episodes 1000    # quick trial
python train.py --device cuda      # GPU training
python train.py --agents 6         # 6 controlled vehicles
```

### 3. Evaluate
```bash
python evaluation/evaluate.py --checkpoint best.pt --episodes 20
```

### 4. Visualize Training Curves
```bash
python evaluation/visualize.py
```

### 5. TensorBoard
```bash
tensorboard --logdir logs/
```

---

## Reward Function
```
R_t = 1.0 × v_normalized   (speed reward)
    - 5.0 × crashed         (collision penalty)
    - 0.1 × lane_changed    (smoothness)
```

## Metric Targets
| Metric | Target |
|---|---|
| Collision rate | < 0.5 / 1,000 km |
| Mean speed | ≥ 25 m/s (90 km/h) |

## File Structure
```
Tesla/
├── environment/
│   ├── config.py                  # All hyperparameters
│   └── highway_env_wrapper.py     # Env wrapper (obs, reward, global state)
├── agents/
│   ├── actor.py                   # Actor (MLP + GRU)
│   ├── critic.py                  # Centralized critic
│   └── mappo_agent.py             # MAPPO + Lagrangian update
├── training/
│   ├── rollout_buffer.py          # GAE buffer
│   ├── safety_monitor.py          # Collision rate tracker
│   └── trainer.py                 # Main training loop
├── evaluation/
│   ├── evaluate.py                # Evaluation script
│   └── visualize.py               # Plots & rendering
├── utils/
│   └── logger.py                  # TensorBoard + CSV
├── train.py                       # Entry point
└── requirements.txt
```
