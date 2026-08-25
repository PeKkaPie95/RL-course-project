import numpy as np
from scipy.sparse import lil_matrix
from env.state_utils import move, state_to_index, ACTIONS

def kernel(N):
    S = N**4
    A = len(ACTIONS)

    # Use a sparse matrix instead of a dense numpy array to save RAM and drastically speed up math
    P = lil_matrix((S * A, S), dtype=np.float32)

    for px in range(1, N+1):
        for py in range(1, N+1):
            for qx in range(1, N+1):
                for qy in range(1, N+1):

                    s = (px, py, qx, qy)
                    s_idx = state_to_index(s, N)

                    for a in range(A):
                        row = s_idx * A + a
                        predator_next = move((px, py), a, N)

                        # prey possible moves
                        prey_moves = []
                        for ap in ACTIONS:
                            prey_moves.append(move((qx, qy), ap, N))

                        prob = 1.0 / len(prey_moves)

                        for prey_next in prey_moves:
                            if predator_next == prey_next:
                                # capture → respawn
                                for i in range(1, N+1):
                                    for j in range(1, N+1):
                                        if (i, j) != predator_next:
                                            ns = (*predator_next, i, j)
                                            ns_idx = state_to_index(ns, N)
                                            P[row, ns_idx] += prob / (N*N - 1)
                            else:
                                ns = (*predator_next, *prey_next)
                                ns_idx = state_to_index(ns, N)
                                P[row, ns_idx] += prob

    # Convert to Compressed Sparse Row format for lightning-fast matrix multiplication
    return P.tocsr()