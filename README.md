# EE675: Reinforcement Learning — Course Projects

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243.svg)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Sparse%20CSR-8CAAE6.svg)](https://scipy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

> **Course:** EE675 — Introduction to Reinforcement Learning  
> **Instructor:** Prof. Abhishek Sinha / Prof. Mondal  
> **Institution:** Indian Institute of Technology Kanpur (IIT Kanpur)

This repository contains clean, modular, and high-performance Python implementations of **Markov Decision Process (MDP) Planning** and **Deep Policy Gradient Reinforcement Learning** for a 2D stochastic predator-prey grid-world environment.

---

## 📌 Repository Structure

```text
EE675-RL-course-project/
├── assignment1-mdp-planning/          # Exact MDP Planning & Empirical Estimation
│   ├── algorithms/                    # Value Iteration & Policy Iteration implementations
│   ├── env/                           # Vectorized transition kernel, simulator, reward, state encoder
│   ├── evaluation/                    # State-value & state-action Q-value evaluators
│   ├── policy/                        # Induced kernel & policy evaluation logic
│   ├── outputs/figures/               # Generated evaluation plots (Values, Runtimes, L1 diffs)
│   ├── reports/                       # Question-by-question theoretical & empirical reports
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
│   ├── reports/                       # Formal report on policy gradient derivation and analysis
│   ├── main.py                        # Training & evaluation pipeline
│   └── README.md
│
├── .gitignore                         # Excludes large kernel arrays (>100 MB) and cache
└── README.md                          # Top-level overview and reproduction guide
```

---

## 🚀 Projects Overview

### [Assignment 1: MDP Planning & Model Estimation](assignment1-mdp-planning/)

Focuses on exact dynamic programming and empirical transition estimation on an $N \times N$ grid-world where state dimension scales as $\mathcal{O}(N^4)$.

- **Sparse Transition Kernel ($P$):** Implemented using `scipy.sparse.csr_matrix` to mitigate the curse of dimensionality for grid sizes $N \in \{4, 6, 8, 10, 12\}$.
- **Policy Evaluation:** Computed closed-form value functions using exact sparse matrix inversion:
  $$V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$$
- **Dynamic Programming Algorithms:** Implemented **Value Iteration (VI)** via the Bellman Optimality Operator and **Policy Iteration (PI)** via alternating policy evaluation and greedy improvement steps.
- **Empirical Kernel Estimation:** Implemented a generative model Monte Carlo estimator $\hat{P}$ with $K$ samples per state-action pair, evaluating sample efficiency and $\ell_1$-error convergence $\|Q^* - \hat{Q}^*\|_1 \to 0$ as $K \to \infty$.

👉 *For detailed formulation and reproduction steps, see [`assignment1-mdp-planning/README.md`](assignment1-mdp-planning/README.md).*

---

### [Assignment 2: Deep Policy Gradient (REINFORCE)](assignment2-policy-gradient/)

Implements model-free policy search to train a neural network agent playing as the predator against a stochastic prey.

- **Parameterized Stochastic Policy:** Multi-Layer Perceptron (MLP) mapping 4D state vectors $(x_{pred}, y_{pred}, x_{prey}, y_{prey})$ to Softmax categorical action distributions $\pi_\theta(a|s)$.
- **Unbiased Policy Gradient Estimation:** Computed Monte Carlo policy gradient via the REINFORCE score function:
  $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right], \quad G_t = \sum_{k=t}^{T-1} \gamma^{k-t} R_{k+1}$$
- **Optimizer Comparison:** Benchmarked **Simple Stochastic Gradient Ascent (SGA)** against the **Adam Optimizer** (adaptive moment estimation), demonstrating superior sample efficiency, convergence stability, and cumulative reward.
- **Variance Reduction:** Explored return normalization techniques $(G_t - \mu) / (\sigma + \epsilon)$ to stabilize policy gradient updates.

👉 *For full analysis, plots, and reproduction steps, see [`assignment2-policy-gradient/README.md`](assignment2-policy-gradient/README.md).*

---

## 🛠️ Quick Start & Installation

### Option A: Conda Setup

```bash
# For Assignment 1
conda env create -f assignment1-mdp-planning/environment.yml
conda activate ee675-assignment1

# For Assignment 2
conda env create -f assignment2-policy-gradient/environment.yml
conda activate ee675-assignment2
```

### Option B: Pip / Virtual Environment

```bash
# Assignment 1
cd assignment1-mdp-planning
python -m venv venv
# On Linux/macOS: source venv/bin/activate
# On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
python main.py

# Assignment 2
cd ../assignment2-policy-gradient
pip install -r requirements.txt
python main.py
```

---

## 📄 Key Reports & Findings

All formal written reports containing theoretical derivations, convergence proofs, and experimental discussions are located in the respective `reports/` directories:
- `assignment1-mdp-planning/reports/`: Complete breakdowns of Q1 (Policy Evaluation), Q2 (VI vs. PI), and Q3 (Empirical Kernel Estimation).
- `assignment2-policy-gradient/reports/`: Full analytical derivation of REINFORCE, network architecture specifications, and optimizer empirical comparisons.

---

## 💼 Resume / Portfolio Highlight

> *"Implemented MDP planning (sparse matrix value/policy iteration, Monte Carlo transition estimation) and deep policy-gradient RL (REINFORCE with custom SGA vs. Adam) from scratch in Python/PyTorch for a stochastic predator-prey grid-world — EE675, IIT Kanpur."*

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.