# policy/sample_policy.py

import numpy as np
from env.state_utils import state_to_index, move

A = 5

def manhattan(p1, p2):
    return abs(p1[0]-p2[0]) + abs(p1[1]-p2[1])

def sample_policy(N):
    S = N**4
    policy = np.zeros((S, A))

    for px in range(1, N+1):
        for py in range(1, N+1):
            for qx in range(1, N+1):
                for qy in range(1, N+1):

                    s = (px, py, qx, qy)
                    s_idx = state_to_index(s, N)

                    predator = (px, py)
                    prey = (qx, qy)

                    d0 = manhattan(predator, prey)

                    best_actions = []
                    other_actions = []

                    for a in range(A):
                        new_pos = move(predator, a, N)
                        d = manhattan(new_pos, prey)

                        if d < d0:
                            best_actions.append(a)
                        else:
                            other_actions.append(a)

                    if best_actions:
                        for a in best_actions:
                            policy[s_idx, a] = 0.5 / len(best_actions)

                        for a in other_actions:
                            if len(other_actions) > 0:
                                policy[s_idx, a] = 0.5 / len(other_actions)
                    else:
                        policy[s_idx, :] = 1.0 / A

    return policy