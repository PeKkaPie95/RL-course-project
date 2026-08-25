# evaluation/q_value.py

import numpy as np
from evaluation.state_value import state_value_eval

def q_value_eval(policy, P, R, gamma=0.99, tol=1e-6):
    V = state_value_eval(policy, P, R, gamma, tol)

    S, A = R.shape
    Q = np.zeros((S, A))

    for s in range(S):
        for a in range(A):
            row = s * A + a
            Q[s, a] = R[s, a] + gamma * np.dot(P[row], V[:, 0])

    return Q