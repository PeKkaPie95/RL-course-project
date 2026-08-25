# env/simulator.py

import random
from env.state_utils import move, ACTIONS

def simulator(N, predator_pos, prey_pos, action):
    # predator move
    new_predator = move(predator_pos, action, N)

    # prey possible moves (including stay)
    prey_moves = []
    for a in ACTIONS:
        prey_moves.append(move(prey_pos, a, N))

    new_prey = random.choice(prey_moves)

    # reward
    if new_predator == new_prey:
        reward = 1

        # respawn prey uniformly in other cells
        all_cells = [(i, j) for i in range(1, N+1) for j in range(1, N+1)]
        all_cells.remove(new_predator)
        new_prey = random.choice(all_cells)
    else:
        reward = 0

    return new_predator, new_prey, reward