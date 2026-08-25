# Assignment 2: Deep Policy Gradient RL (REINFORCE)

This module implements a model-free **Policy Gradient (REINFORCE)** reinforcement learning algorithm using PyTorch to solve a 2D stochastic predator-prey grid-world pursuit task.

---

## 🎯 Problem Setting & Objective

- **Agent:** Predator pursuing a stochastically roaming prey in an $N \times N$ grid ($N=4$).
- **State Representation:** 4-dimensional vector $s = [x_{\text{pred}}, y_{\text{pred}}, x_{\text{prey}}, y_{\text{prey}}]^T$.
- **Action Space:** 5 discrete actions: $\{\text{Stay}, \text{North}, \text{South}, \text{East}, \text{West}\}$.
- **Objective:** Learn optimal parameterized policy $\pi_\theta(a|s)$ that maximizes expected cumulative discounted return:
  $$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \gamma^t R(s_t, a_t) \right]$$

---

## 🧠 Policy Network Architecture

- **Type:** Multi-Layer Perceptron (MLP) parameterized by $\theta$.
- **Layers:**
  - Input Layer: 4 units (state coordinates)
  - Hidden Layer: 64 units with ReLU non-linear activation
  - Output Layer: 5 units with Softmax activation producing categorical action probability distribution $\pi_\theta(a|s)$

---

## 📐 Algorithmic Details & Gradient Estimation

### 1. REINFORCE Policy Gradient Theorem
The policy gradient is computed from trajectory rollouts $\tau = (s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T)$ using the score function trick:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$
where the return from step $t$ is:
$$G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}, \quad (\gamma = 0.99)$$

### 2. Loss Formulation
In PyTorch, maximizing $J(\theta)$ is equivalent to minimizing the surrogate loss:
$$\mathcal{L}(\theta) = - \sum_{t=0}^{T-1} \log \pi_\theta(a_t | s_t) \cdot G_t$$

### 3. Optimization Algorithms Benchmarked
- **Simple Stochastic Gradient Ascent (Simple SGA):**
  Direct custom first-order parameter update implemented from scratch without autograd optimizers:
  $$\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$$
- **Adam Optimizer:**
  Adaptive moment estimation utilizing running exponential averages of gradients and squared gradients with bias correction.

### 4. Variance Reduction (Optional Toggle)
To evaluate the trade-off between unbiasedness and variance:
$$\tilde{G}_t = \frac{G_t - \mu_G}{\sigma_G + 10^{-9}}$$
*(By default, `normalize=False` is set to ensure strictly unbiased gradient estimates as per theoretical requirements).*

---

## 📊 Experimental Results & Plots

| Learning Curve (Smoothed SGA vs. Adam) | Detailed Trajectory Comparison (Raw + Cumulative) |
| :---: | :---: |
| ![Learning Curve](learning_curve.png) | ![Comparison](learning_curve_comparison.png) |

### Key Observations:
- **Sample Efficiency:** The Adam optimizer achieves significantly faster reward convergence compared to vanilla SGA due to adaptive per-parameter learning rates and momentum.
- **Stability:** Momentum in Adam dampens high variance stochastic fluctuations inherent to Monte Carlo rollouts in REINFORCE.

---

## 📁 Directory Layout

```text
assignment2-policy-gradient/
├── algorithms.py                  # Trajectory collection, REINFORCE gradient estimate, custom Simple SGA
├── policy.py                      # PyTorch MLP Policy Network architecture
├── simulator.py                   # Stochastic predator-prey dynamics simulator
├── state_utils.py                 # Coordinate transformations
├── main.py                        # Training loops and plotting functions
├── learning_curve.png             # Smoothed learning curves
├── learning_curve_comparison.png  # Detailed dual plot (raw, smoothed, cumulative)
├── reports/
│   └── Assignment_2_Report.pdf    # Comprehensive theoretical & empirical report
├── requirements.txt               # PyTorch and Matplotlib requirements
├── environment.yml                # Conda environment definition
└── README.md
```

---

## 🏃 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(For Windows CPU-only PyTorch troubleshooting, run: `pip install torch --index-url https://download.pytorch.org/whl/cpu`)*

2. **Execute training & plot generation:**
   ```bash
   python main.py
   ```
   This will train both Simple SGA and Adam for 1,500 episodes, print progress logs, and automatically generate and save `learning_curve.png` and `learning_curve_comparison.png`.