import numpy as np

def value_iteration(P, R, gamma=0.99, tol=1e-6):
    S, A = R.shape
    V = np.zeros(S)
    
    while True:
        # P is shape (S*A, S) and V is shape (S,). 
        # P.dot(V) computes the expected value for all state-action pairs instantly.
        expected_V = P.dot(V).reshape(S, A)
        
        # Calculate Q for all state-action pairs
        Q_new = R + gamma * expected_V
        
        # Greedily update V
        V_new = np.max(Q_new, axis=1)
        
        # Check convergence
        if np.max(np.abs(V_new - V)) < tol:
            Q = Q_new
            break
            
        V = V_new

    return Q