import numpy as np
import torch
import torch.nn.functional as F
from .utils import mlp, weight_init

from torch import nn

class DoubleQCriticCNN(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, action_dim, **kwargs):
        super().__init__()
        
        self.grid_dim = obs_dim['occupancy_grid']
        self.input_for_FC_net_dim = obs_dim['input_for_FC_net']
        
        action_dim = action_dim[0]

        self.conv = nn.Sequential(
            nn.Conv2d(self.grid_dim[0], 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        
        conv_out_size = self._conv_out()
        # print(self._conv_out())
        
        self.intermediate_layer = nn.Sequential(
            nn.Linear(conv_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 28),
            nn.ReLU())
        
        inter_out_size = 28     
        inter_out_size += self.input_for_FC_net_dim[0]
        inter_out_size += action_dim
            
        
        self.Q1 = nn.Sequential(
            nn.Linear(inter_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.Q2 = nn.Sequential(
            nn.Linear(inter_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.outputs = dict()
        self.apply(weight_init)
    
    def _conv_out(self):
        ''' Compute the input flatten dimension of the FC net '''
        o = self.conv(torch.zeros((1, self.grid_dim[0], self.grid_dim[1], self.grid_dim[2])))
        return int(o.shape[1])        
    
    
    def forward(self, obs, action):
        ''' Realize the forward pass '''
        # assert obs['occupancy_grid'].size(0) == action.size(0)
        
        grid = obs['occupancy_grid']
        input_for_FC_net = obs['input_for_FC_net']
        
        # assert (np.shape(grid)[1], np.shape(grid)[2],np.shape(grid)[3]) == (self.grid_dim[0], self.grid_dim[1], self.grid_dim[2])
        
        conv_out = self.conv(grid)
        inter_out = self.intermediate_layer(conv_out)     
        hybrid_layer = torch.cat((inter_out, input_for_FC_net, action), 1)
        q1 = self.Q1(hybrid_layer)
        q2 = self.Q2(hybrid_layer)
        
        self.outputs['q1'] = q1
        self.outputs['q2'] = q2        
        
        return q1, q2
    
    def log(self, logger, step):
        # for k, v in self.outputs.items():
        #     logger.log_histogram(f'train_critic/{k}_hist', v, step)

        # assert len(self.Q1) == len(self.Q2)
        # for i, (m1, m2) in enumerate(zip(self.Q1, self.Q2)):
        #     assert type(m1) == type(m2)
        #     if type(m1) is nn.Linear:
        #         logger.log_param(f'train_critic/q1_fc{i}', m1, step)
        #         logger.log_param(f'train_critic/q2_fc{i}', m2, step)
        return None

    