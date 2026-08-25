# policy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64, output_dim=5):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits  # Return raw logits instead of F.softmax()

    def get_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0) 
        
        # Forward pass gets raw logits
        logits = self.forward(state_tensor)
        
        # Pass logits directly to Categorical for better numerical stability
        m = Categorical(logits=logits)
        action = m.sample()
        
        return action.item(), m.log_prob(action)