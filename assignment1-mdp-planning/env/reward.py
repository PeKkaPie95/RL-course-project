# env/reward.py

import numpy as np
from env.state_utils import move, state_to_index, ACTIONS

def reward_function(N):
    S = N**4
    A = len(ACTIONS)

    R = np.zeros((S, A))

    for px in range(1, N+1):
        for py in range(1, N+1):
            for qx in range(1, N+1):
                for qy in range(1, N+1):

                    s = (px, py, qx, qy)
                    s_idx = state_to_index(s, N)

                    for a in range(A):
                        predator_next = move((px, py), a, N)

                        if predator_next == (qx, qy):
                            R[s_idx, a] = 1

    return R