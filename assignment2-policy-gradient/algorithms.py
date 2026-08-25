# algorithms

import torch
from simulator import simulator

def run_episode(policy_net, N, max_steps=100):
    """Simulates one episode to collect log probabilities and rewards."""
    # Initial state: Predator at (1,1), Prey at (N,N)
    pred_pos = (1, 1)
    prey_pos = (N, N)
    
    log_probs = []
    rewards = []
    
    for _ in range(max_steps):
        state = (pred_pos[0], pred_pos[1], prey_pos[0], prey_pos[1])
        action, log_prob = policy_net.get_action(state)
        
        next_pred, next_prey, reward = simulator(N, pred_pos, prey_pos, action)
        
        log_probs.append(log_prob)
        rewards.append(reward)
        
        pred_pos = next_pred
        prey_pos = next_prey
        
    return log_probs, rewards


def gradient_estimate(log_probs, rewards, gamma=0.99, normalize=False):
    """Computes the policy gradient loss based on the REINFORCE algorithm."""
    discounted_rewards = []
    R = 0
    # Calculate discounted returns backwards
    for r in reversed(rewards):
        R = r + gamma * R
        discounted_rewards.insert(0, R)
        
    discounted_rewards = torch.tensor(discounted_rewards)
    
    # Optional Variance Reduction (Disabled by default to remain strictly unbiased)
    if normalize and len(discounted_rewards) > 1:
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-9)
    
    policy_loss = []
    for log_prob, G in zip(log_probs, discounted_rewards):
        # We want to maximize expected return, so we minimize negative log prob * G
        policy_loss.append(-log_prob * G)
        
    loss = torch.cat(policy_loss).sum()
    loss.backward()


def simple_SGA(policy_net, learning_rate):
    """Performs Simple Stochastic Gradient Ascent step."""
    with torch.no_grad():
        for param in policy_net.parameters():
            if param.grad is not None:
                # Ascent step: w = w + lr * grad
                param.add_(param.grad, alpha=learning_rate)
                # Clear gradients after update
                param.grad.zero_()