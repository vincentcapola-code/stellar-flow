import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=4):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class FlowMatchingModel(nn.Module):
    def __init__(self, data_dim, cond_dim, hidden_dim=256):
        super().__init__()
        # Input: x_t (data_dim), t (1), c (cond_dim)
        self.velocity_net = MLP(data_dim + 1 + cond_dim, hidden_dim, data_dim)

    def forward(self, x, t, c):
        # Concatenate x_t, t, and condition c
        input_vec = torch.cat([x, t.unsqueeze(-1), c], dim=-1)
        return self.velocity_net(input_vec)

    def loss(self, x1, c):
        # x1: target data (spectra)
        # c: condition (physical parameters)
        batch_size = x1.shape[0]
        t = torch.rand(batch_size, device=x1.device)
        x0 = torch.randn_like(x1) # Noise
        
        # Linear interpolation (Optimal Transport path)
        xt = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        ut = x1 - x0 # Target velocity
        
        vt = self.forward(xt, t, c)
        return F.mse_loss(vt, ut)

    @torch.no_grad()
    def sample(self, c, num_steps=50):
        batch_size = c.shape[0]
        x = torch.randn(batch_size, self.velocity_net.net[-1].out_features, device=c.device)
        dt = 1.0 / num_steps
        
        for i in range(num_steps):
            t = torch.ones(batch_size, device=c.device) * (i * dt)
            v = self.forward(x, t, c)
            x = x + v * dt
            
        return x
