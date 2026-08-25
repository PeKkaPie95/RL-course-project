# EE675: Reinforcement Learning Course Projects

> **Course:** EE675: Introduction to Reinforcement Learning  
> **Instructor:** Prof. Abhishek Sinha / Prof. Mondal  
> **Institution:** Indian Institute of Technology Kanpur (IIT Kanpur)

This repository contains Python implementations of Markov Decision Process (MDP) Planning and Deep Policy Gradient Reinforcement Learning for a 2D stochastic predator-prey grid-world environment.

---

## Repository Structure

```text
EE675-RL-course-project/
├── assignment1-mdp-planning/          # Exact MDP Planning & Empirical Estimation
│   ├── algorithms/                    # Value Iteration & Policy Iteration implementations
│   ├── env/                           # Vectorized transition kernel, simulator, reward, state encoder
│   ├── evaluation/                    # State-value & state-action Q-value evaluators
│   ├── policy/                        # Induced kernel & policy evaluation logic
│   ├── outputs/figures/               # Evaluation plots (Values, Runtimes, L1 differences)
│   ├── reports/                       # Theoretical and empirical reports
│   ├── environment.yml / requirements.txt
│   ├── main.py                        # Central execution pipeline for Part 1, 2, and 3
│   └── README.md
│
├── assignment2-policy-gradient/       # Deep Policy Gradients (REINFORCE)
│   ├── algorithms.py                  # Trajectory rollout, REINFORCE gradient estimate, Simple SGA
│   ├── policy.py                      # Multi-Layer Perceptron (MLP) Policy Network
│   ├── simulator.py                   # Stochastic predator-prey environment step function
│   ├── state_utils.py                 # Coordinate-to-tensor state transformations
│   ├── environment.yml / requirements.txt
│   ├── learning_curve.png             # Training performance plot (SGA vs. Adam)
│   ├── learning_curve_comparison.png  # Detailed dual plot (Raw, Smoothed, Cumulative return)
│   ├── reports/                       # Report on policy gradient derivation and analysis
│   ├── main.py                        # Training & evaluation pipeline
│   └── README.md
│
├── .gitignore                         # Excludes large kernel arrays (>100 MB) and cache
└── README.md                          # Top-level overview and reproduction guide
```

---

## Projects Overview

### Assignment 1: MDP Planning and Model Estimation

Focuses on dynamic programming and empirical transition estimation on an $N \times N$ grid-world where the state space scales as $\mathcal{O}(N^4)$.

- **Sparse Transition Kernel:** Implemented using `scipy.sparse.csr_matrix` to handle memory scaling for grid sizes $N \in \{4, 6, 8, 10, 12\}$.
- **Policy Evaluation:** Computed closed-form value functions using sparse matrix inversion:
  
  $$V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$$

- **Dynamic Programming Algorithms:** Implemented Value Iteration (VI) via the Bellman Optimality Operator and Policy Iteration (PI) via alternating policy evaluation and greedy improvement steps.
- **Empirical Kernel Estimation:** Implemented a generative model Monte Carlo estimator $\hat{P}$ with $K$ samples per state-action pair, evaluating sample efficiency and $\ell_1$-error convergence $\|Q^* - \hat{Q}^*\|_1 \to 0$ as $K \to \infty$.

See [assignment1-mdp-planning/README.md](assignment1-mdp-planning/README.md) for further details.

---

### Assignment 2: Deep Policy Gradient (REINFORCE)

Implements model-free policy search to train a neural network agent playing as the predator against a stochastic prey.

- **Parameterized Stochastic Policy:** Multi-Layer Perceptron (MLP) mapping 4D state vectors $(x_{\text{pred}}, y_{\text{pred}}, x_{\text{prey}}, y_{\text{prey}})$ to Softmax categorical action distributions $\pi_\theta(a|s)$.
- **Policy Gradient Estimation:** Computed Monte Carlo policy gradient via the REINFORCE score function:

  $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$

  where $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} R_{k+1}$.

- **Optimizer Comparison:** Benchmarked Simple Stochastic Gradient Ascent (SGA) against the Adam Optimizer (adaptive moment estimation), evaluating sample efficiency, convergence stability, and cumulative reward.
- **Variance Reduction:** Analyzed return standardization techniques $(G_t - \mu) / (\sigma + \epsilon)$ to stabilize policy gradient updates.

See [assignment2-policy-gradient/README.md](assignment2-policy-gradient/README.md) for further details.

---

## Setup and Installation

### Option A: Conda

```bash
# For Assignment 1
conda env create -f assignment1-mdp-planning/environment.yml
conda activate ee675-assignment1

# For Assignment 2
conda env create -f assignment2-policy-gradient/environment.yml
conda activate ee675-assignment2
```

### Option B: Pip and Virtual Environment

```bash
# Assignment 1
cd assignment1-mdp-planning
python -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows: .\venv\Scripts\activate
pip install -r requirements.txt
python main.py

# Assignment 2
cd ../assignment2-policy-gradient
pip install -r requirements.txt
python main.py
```

---

## Reports and Findings

Written reports containing theoretical derivations, convergence proofs, and experimental discussions are located in the respective `reports/` directories:
- `assignment1-mdp-planning/reports/`: Breakdowns of Q1 (Policy Evaluation), Q2 (VI vs. PI), and Q3 (Empirical Kernel Estimation).
- `assignment2-policy-gradient/reports/`: Analytical derivation of REINFORCE, network architecture specifications, and optimizer empirical comparisons.