# main.py
import time
import matplotlib.pyplot as plt
import numpy as np

from env.kernel import kernel
from env.reward import reward_function
from policy.sample_policy import sample_policy
from evaluation.state_value import state_value_eval
from env.state_utils import state_to_index

from algorithms.value_iteration import value_iteration
from algorithms.policy_iteration import policy_iteration

import random
from env.estimate_kernel import estimate_kernel

def run_q1():
    Ns = [4, 6, 8, 10, 12]

    values = []
    times = []

    for N in Ns:
        print(f"Q1 Running for N = {N}")

        start = time.time()

        P = kernel(N)
        R = reward_function(N)
        pi = sample_policy(N)
        
        # SAVE KERNEL (optional)
        from scipy import sparse
        # Note the change to .npz extension!
        sparse.save_npz(f"outputs/data/kernel_N{N}.npz", P)

        V = state_value_eval(pi, P, R)

        s0 = (1, 1, N, N)
        idx = state_to_index(s0, N)

        values.append(V[idx, 0])
        times.append(time.time() - start)

    # Plot values
    plt.figure()
    plt.plot(Ns, values, marker='o')
    plt.xlabel("N")
    plt.ylabel("State Value")
    plt.title("State Value vs N")
    plt.savefig("outputs/figures/q1_values.png")

    # Plot time
    plt.figure()
    plt.plot(Ns, times, marker='o')
    plt.xlabel("N")
    plt.ylabel("Time (seconds)")
    plt.title("Runtime vs N")
    plt.savefig("outputs/figures/q1_times.png")

    print("Done.Q1 Plots saved in outputs/figures/")
    
def run_q2():
    Ns = [4, 6, 8, 10, 12]

    l1_diffs = []
    times_vi = []
    times_pi = []

    for N in Ns:
        print(f"Q2 Running for N = {N}")

        P = kernel(N)
        R = reward_function(N)

        # Value Iteration
        start = time.time()
        Q_vi = value_iteration(P, R)
        times_vi.append(time.time() - start)

        # Policy Iteration
        start = time.time()
        Q_pi = policy_iteration(P, R)
        times_pi.append(time.time() - start)

        l1 = np.sum(np.abs(Q_vi - Q_pi))
        l1_diffs.append(l1)

    # ---- Plot L1 Difference ----
    plt.figure()
    plt.plot(Ns, l1_diffs, marker='o')
    plt.xlabel("N")
    plt.ylabel("L1 Difference")
    plt.title("L1 Difference between Value Iteration and Policy Iteration")
    plt.savefig("outputs/figures/q2_l1.png")

    # ---- Plot Runtime ----
    plt.figure()
    plt.plot(Ns, times_vi, marker='o', label="Value Iteration")
    plt.plot(Ns, times_pi, marker='o', label="Policy Iteration")
    plt.xlabel("N")
    plt.ylabel("Time (seconds)")
    plt.title("Runtime Comparison: VI vs PI")
    plt.legend()
    plt.savefig("outputs/figures/q2_times.png")

    print("Q2 plots saved.")
    
    
def run_q3():
    # As per the assignment parameters for part 3, restrict N to avoid memory issues
    N = 4 
    K_values = [5, 10, 15, 20, 25]
    seeds = [42, 100, 2024, 777, 999]

    print(f"Q3 Running for N = {N}")

    # 1. Get the exact Q-function for Ground Truth
    print("Calculating exact Q-function for baseline...")
    P_exact = kernel(N)
    R_exact = reward_function(N)
    Q_exact = value_iteration(P_exact, R_exact)

    results = {k: [] for k in K_values}

    # 2. Iterate through random seeds
    for seed in seeds:
        print(f"--- Running for Seed: {seed} ---")
        np.random.seed(seed)
        random.seed(seed)

        # 3. Iterate through K values
        for K in K_values:
            print(f"  Estimating kernel and running VI for K = {K}...")
            
            P_hat = estimate_kernel(N, K)
            Q_hat = value_iteration(P_hat, R_exact)

            # Calculate L1 Difference
            l1_diff = np.sum(np.abs(Q_exact - Q_hat))
            results[K].append(l1_diff)

    # 4. Calculate statistical metrics
    means = [np.mean(results[k]) for k in K_values]
    stds = [np.std(results[k]) for k in K_values]

    # Plot Mean and Std Deviation 
    plt.figure()
    
    # errorbar creates a line graph with vertical caps indicating the standard deviation
    plt.errorbar(K_values, means, yerr=stds, fmt='-o', capsize=5, ecolor='red', label="Mean L1 Diff ± Std Dev")
    plt.xlabel("K (Simulator Calls per State-Action)")
    plt.ylabel("L1 Difference")
    plt.title(f"L1 Difference vs K for Estimated Kernels (N={N})")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig("outputs/figures/q3_l1.png")

    print("Done. Q3 plot saved in outputs/figures/q3_l1.png")
    
    
## PLEASE UNCOMMENT HERE WHICH QUESTION TO RUN AND COMMENT THE REST 
if __name__ == "__main__":
    run_q1()
    # run_q2()
    # run_q3()