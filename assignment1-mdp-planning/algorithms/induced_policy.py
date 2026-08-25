import numpy as np

def induced_policy(Q):
    S, A = Q.shape
    policy = np.zeros((S, A))
    
    # Vectorized assignment: for every row, put a 1.0 at the column of the max value
    best_actions = np.argmax(Q, axis=1)
    policy[np.arange(S), best_actions] = 1.0
    
    return policy