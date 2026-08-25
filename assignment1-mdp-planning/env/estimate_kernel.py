# env/estimate_kernel.py

from scipy.sparse import lil_matrix
from env.simulator import simulator
from env.state_utils import index_to_state, state_to_index, ACTIONS

def estimate_kernel(N, K):
    S = N**4
    A = len(ACTIONS)

    P_hat = lil_matrix((S * A, S), dtype=float)

    for s_idx in range(S):
        px, py, qx, qy = index_to_state(s_idx, N)
        predator_pos = (px, py)
        prey_pos = (qx, qy)

        for a in range(A):
            row = s_idx * A + a

            for _ in range(K):
                next_pred, next_prey, _ = simulator(N, predator_pos, prey_pos, a)
                ns_idx = state_to_index((*next_pred, *next_prey), N)
                P_hat[row, ns_idx] += (1.0 / K)

    return P_hat.tocsr()