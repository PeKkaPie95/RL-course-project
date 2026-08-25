import numpy as np

def policy_iteration(P, R, gamma=0.99, tol=1e-6):
    S, A = R.shape
    
    # Initialize a deterministic policy (default to action 0 for all states)
    policy_actions = np.zeros(S, dtype=int)
    V = np.zeros(S)
    
    # Pre-calculate row indices to avoid looping during matrix slicing
    row_indices = np.arange(S)

    while True:
        # --- 1. Policy Evaluation ---
        while True:
            # Map state rows to the specific rows in P based on current policy actions
            chosen_rows = row_indices * A + policy_actions
            
            # P[chosen_rows] creates an (S, S) transition matrix for the current policy
            expected_V = P[chosen_rows].dot(V)
            
            # Extract rewards for the chosen actions
            R_pi = R[row_indices, policy_actions]
            
            V_new = R_pi + gamma * expected_V
            
            if np.max(np.abs(V_new - V)) < tol:
                V = V_new
                break
                
            V = V_new

        # --- 2. Policy Improvement ---
        # Calculate Q values for all actions using the stabilized V
        expected_V_all = P.dot(V).reshape(S, A)
        Q = R + gamma * expected_V_all
        
        # Find the new best actions
        new_policy_actions = np.argmax(Q, axis=1)
        
        # If the policy hasn't changed, we have reached the optimal policy
        if np.array_equal(new_policy_actions, policy_actions):
            break
            
        policy_actions = new_policy_actions

    return Q