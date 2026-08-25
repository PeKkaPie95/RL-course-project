# evaluation/state_value.py

import numpy as np
from policy.induced_kernel import induced_kernel
from policy.induced_reward import induced_reward

def state_value_eval(policy, P, R, gamma=0.99, tol=1e-6):
    P_pi = induced_kernel(P, policy)
    R_pi = induced_reward(R, policy)

    S = policy.shape[0]
    V = np.zeros((S, 1))

    while True:
        V_new = R_pi + gamma * (P_pi @ V)

        if np.max(np.abs(V_new - V)) < tol:
            break

        V = V_new

    return V