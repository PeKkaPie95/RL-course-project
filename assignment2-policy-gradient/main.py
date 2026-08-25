# main.py

import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from policy import PolicyNetwork
from algorithms import run_episode, gradient_estimate, simple_SGA

def train(N=4, episodes=1000, use_adam=False, lr=0.01):
    policy_net = PolicyNetwork(input_dim=4, hidden_dim=64, output_dim=5)
    
    optimizer = optim.Adam(policy_net.parameters(), lr=lr) if use_adam else None
    
    episode_rewards = []
    
    for ep in range(episodes):
        # 1. Run simulator to collect trajectory
        log_probs, rewards = run_episode(policy_net, N)
        total_reward = sum(rewards)
        episode_rewards.append(total_reward)
        
        # 2. Get Gradient Estimate
        # NOTE: Q1(b) explicitly asks for an unbiased estimate of the policy gradient, 
        # so `normalize` is set to False by default to strictly adhere to what is asked.
        # However, because REINFORCE is highly susceptible to variance, a normalization toggle 
        # was built into the function. Change to `normalize=True` to observe the effects of 
        # variance reduction on training stability.
        gradient_estimate(log_probs, rewards, normalize=False)
        
        # 3. Update Weights
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad()
        else:
            simple_SGA(policy_net, learning_rate=lr)
            
        if (ep + 1) % 100 == 0:
            print(f"Episode {ep+1}/{episodes} | Optimizer: {'Adam' if use_adam else 'SGA'} | Total Reward: {total_reward}")

    return episode_rewards


# OPTION 1: Simple Smoothed Plot
def plot_simple_learning_curve(sga_rewards, adam_rewards):
    # Apply moving average to smooth the plots
    def smooth(data, window=50):
        return [sum(data[i:i+window])/window for i in range(len(data)-window)]
    
    plt.figure(figsize=(10, 5))
    plt.plot(smooth(sga_rewards), label='Simple SGA', color='blue')
    plt.plot(smooth(adam_rewards), label='Adam Optimizer', color='orange')
    plt.xlabel('Episodes')
    plt.ylabel('Smoothed Total Reward')
    plt.title('Policy Gradient Learning Curve (N=4)')
    plt.legend()
    plt.grid(True)
    plt.savefig('learning_curve.png')
    plt.show()


# OPTION 2: Detailed Dual Plot (Raw, Smooth, and Cumulative)
def plot_detailed_learning_curves(sga_rewards, adam_rewards):
    # 1. Helper function for smoothing (Moving Average)
    window = 50
    def smooth(data):
        return [sum(data[i:i+window])/window for i in range(len(data)-window)]
    
    # 2. Helper function for cumulative sum
    def get_cumulative(data):
        cum = []
        curr = 0
        for x in data:
            curr += x
            cum.append(curr)
        return cum

    cum_sga = get_cumulative(sga_rewards)
    cum_adam = get_cumulative(adam_rewards)

    # Create a figure with two subplots side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Subplot 1: Total Reward per Episode (Smoothed + Raw) ---
    ax1.plot(sga_rewards, color='blue', alpha=0.2, label='SGA (Raw)')
    ax1.plot(adam_rewards, color='orange', alpha=0.2, label='Adam (Raw)')
    
    ax1.plot(range(window, len(sga_rewards)), smooth(sga_rewards), color='blue', linewidth=2, label='SGA (50-ep Moving Avg)')
    ax1.plot(range(window, len(adam_rewards)), smooth(adam_rewards), color='orange', linewidth=2, label='Adam (50-ep Moving Avg)')
    
    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Total Reward per Episode')
    ax1.set_title('Per-Episode Reward (N=4)')
    ax1.legend(loc='lower right')
    ax1.grid(True)

    # --- Subplot 2: Cumulative Reward ---
    ax2.plot(cum_sga, color='blue', linewidth=2, label='Simple SGA')
    ax2.plot(cum_adam, color='orange', linewidth=2, label='Adam Optimizer')
    
    ax2.set_xlabel('Episodes')
    ax2.set_ylabel('Cumulative Total Reward')
    ax2.set_title('Cumulative Reward Over Time (N=4)')
    ax2.legend(loc='lower right')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('learning_curve_comparison.png')
    plt.show()
    
if __name__ == "__main__":
    print("Starting Training with Simple SGA...")
    sga_rewards = train(N=4, episodes=1500, use_adam=False, lr=0.005)
    
    print("\nStarting Training with Adam Optimizer...")
    adam_rewards = train(N=4, episodes=1500, use_adam=True, lr=0.005)
    
    print("\nGenerating Plots...")
    # Call both functions to generate both image files
    plot_simple_learning_curve(sga_rewards, adam_rewards)
    plot_detailed_learning_curves(sga_rewards, adam_rewards)