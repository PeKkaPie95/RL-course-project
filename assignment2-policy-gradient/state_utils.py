# env/state_utils.py

ACTIONS = {
    0: (0, 0),   # stay
    1: (-1, 0),  # up
    2: (1, 0),   # down
    3: (0, -1),  # left
    4: (0, 1)    # right
}

def move(pos, action, N):
    dx, dy = ACTIONS[action]
    x, y = pos
    nx, ny = x + dx, y + dy

    if nx < 1 or nx > N or ny < 1 or ny > N:
        return pos  # invalid move → stay

    return (nx, ny)


def state_to_index(state, N):
    px, py, qx, qy = state
    return ((px - 1) * N + (py - 1)) * (N * N) + ((qx - 1) * N + (qy - 1))


def index_to_state(index, N):
    prey_part = index % (N * N)
    predator_part = index // (N * N)

    px = predator_part // N + 1
    py = predator_part % N + 1

    qx = prey_part // N + 1
    qy = prey_part % N + 1

    return (px, py, qx, qy)