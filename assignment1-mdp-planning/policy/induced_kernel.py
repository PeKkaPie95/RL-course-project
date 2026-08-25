# policy/induced_kernel.py

import numpy as np

def induced_kernel(P, policy):
    S, A = policy.shape
    P_pi = np.zeros((S, S))

    for s in range(S):
        for a in range(A):
            row = s * A + a
            P_pi[s] += policy[s, a] * P[row]

    return P_pi