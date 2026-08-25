# Assignment 1: MDP Planning & Transition Kernel Estimation

This module contains the complete implementation of a **Markov Decision Process (MDP)** framework for a 2D stochastic predator-prey grid-world pursuit game.

---

## 🎯 Problem Formulation & MDP Dynamics

- **Grid:** $N \times N$ discrete torus/grid.
- **State Space $\mathcal{S}$:** Defined by the joint positions of both agents:
  $$s = (x_{\text{pred}}, y_{\text{pred}}, x_{\text{prey}}, y_{\text{prey}}), \quad |\mathcal{S}| = N^4$$
- **Action Space $\mathcal{A}$:** 5 discrete actions for the predator: $\{\text{Stay}, \text{North}, \text{South}, \text{East}, \text{West}\}$.
- **Prey Motion:** Stochastic movement independent of predator actions.
- **Reward Function:** Positive reward on capture (predator position = prey position) and step penalty to encourage rapid pursuit.
- **Discount Factor:** $\gamma = 0.9$.

---

## ⚡ Computational Challenges & Engineering Optimizations

Due to the $\mathcal{O}(N^4)$ scaling of the state space, transition matrices grow rapidly:
- For $N=4$: $|\mathcal{S}| = 256$, matrix is $256 \times 256$
- For $N=8$: $|\mathcal{S}| = 4,096$, matrix is $4,096 \times 4,096$
- For $N=12$: $|\mathcal{S}| = 20,736$, matrix is $20,736 \times 20,736$ ($> 4.3 \times 10^8$ entries)

### Key Optimizations:
1. **CSR Sparse Representations:** Built transition probability matrices using `scipy.sparse.csr_matrix` to keep memory within megabytes instead of gigabytes.
2. **Vectorized NumPy Indexing:** State-to-index transformations and Bellman backups are fully vectorized, avoiding Python nested loops over state spaces.

---

## 🔬 Implemented Components & Experiments

### 1. Exact Policy Evaluation (Q1)
- Evaluates fixed policies via closed-form linear system solving:
  $$V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$$
- Evaluated across grid sizes $N \in \{4, 6, 8, 10, 12\}$.
- **Outputs:** State value vs. $N$ (`outputs/figures/q1_values.png`) and runtime scaling (`outputs/figures/q1_times.png`).

### 2. Value Iteration vs. Policy Iteration (Q2)
- **Value Iteration (VI):** Iterative Bellman optimality backups until tolerance $\epsilon = 10^{-6}$:
  $$V_{k+1}(s) = \max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \sum_{s'} P(s'|s, a) V_k(s') \right]$$
- **Policy Iteration (PI):** Alternating exact policy evaluation and greedy policy improvement.
- **Verification:** Verified convergence to the exact same optimal policy and computed $\ell_1$-norm differences $\|Q_{\text{VI}} - Q_{\text{PI}}\|_1 \approx 0$.
- **Outputs:** L1 difference (`outputs/figures/q2_l1.png`) and execution time comparison (`outputs/figures/q2_times.png`).

### 3. Empirical Transition Kernel Estimation (Q3)
- Simulated access to a generative transition model.
- Estimated empirical transition probabilities with $K$ samples per state-action pair:
  $$\hat{P}(s' | s, a) = \frac{\text{Count}(s, a \to s')}{K}$$
- Evaluated over multiple random seeds across $K \in \{5, 10, 15, 20, 25\}$.
- Analyzed variance and statistical convergence of $\|Q^* - \hat{Q}^*\|_1 \to 0$.
- **Outputs:** $\ell_1$ error with error bars (`outputs/figures/q3_l1.png`).

---

## 📁 Directory Layout

```text
assignment1-mdp-planning/
├── algorithms/
│   ├── value_iteration.py      # Vectorized Value Iteration
│   ├── policy_iteration.py     # Policy Iteration with sparse linear solves
│   └── induced_policy.py       # Policy induction helpers
├── env/
│   ├── kernel.py               # Sparse transition kernel construction
│   ├── estimate_kernel.py      # Empirical Monte Carlo transition estimator
│   ├── reward.py               # Vectorized reward matrices
│   ├── simulator.py            # Environment dynamics step simulator
│   └── state_utils.py          # State tuple <-> flattened index conversion
├── evaluation/
│   ├── state_value.py          # Matrix inversion based state value evaluation
│   └── q_value.py              # Action value evaluation
├── policy/
│   ├── sample_policy.py        # Benchmark stationary policies
│   ├── induced_kernel.py       # P^pi sparse matrix projection
│   └── induced_reward.py       # R^pi vector projection
├── outputs/
│   └── figures/                # Pre-generated output plots
├── reports/                    # Formal technical reports (PDFs)
├── main.py                     # Execution entrypoint
├── requirements.txt            # Python dependencies
└── environment.yml             # Conda environment definition
```

---

## 🏃 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute experiments:**
   In `main.py`, uncomment the target question function inside `if __name__ == "__main__":`:
   - `run_q1()` : Runs policy evaluation and plots value/runtime curves.
   - `run_q2()` : Runs VI vs. PI comparison and computes $\ell_1$ differences.
   - `run_q3()` : Runs empirical kernel estimation across multiple seeds and sample counts $K$.

3. **Run:**
   ```bash
   python main.py
   ```