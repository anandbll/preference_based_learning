import time
import pytest
import torch
from pbl.agent import DiagGaussianActorCNN
from pbl.agent.actor import SquashedNormal  # Replace 'my_actual_module' with the actual module name

def test_forward_assertion_error():
    obs_dim = {
        'occupancy_grid': (3, 64, 64),
        'input_for_FC_net': (10,)
    }
    action_dim = (2,)
    actor = DiagGaussianActorCNN(obs_dim, action_dim)

    # Create an observation with incorrect occupancy grid dimensions
    incorrect_obs = {
        'occupancy_grid': torch.randn(1, 4, 64, 64),  # Incorrect first dimension
        'input_for_FC_net': torch.randn(1, 10)
    }

    with pytest.raises(AssertionError):
        actor.forward(incorrect_obs)

def test_forward_large_occupancy_grid(self):
    obs_dim = {
        'occupancy_grid': (4, 100, 100),
        'input_for_FC_net': (10,)
    }
    action_dim = (2,)
    actor = DiagGaussianActorCNN(obs_dim, action_dim)
    
    # Create a large occupancy grid
    large_grid = torch.rand(1, 4, 100, 100)
    input_for_FC = torch.rand(1, 10)
    
    obs = {
        'occupancy_grid': large_grid,
        'input_for_FC_net': input_for_FC
    }
    
    # Measure the time taken to process the large grid
    start_time = time.time()
    dist = actor.forward(obs)
    end_time = time.time()
    
    # Check if the output is of the correct type
    self.assertIsInstance(dist, SquashedNormal)
    
    # Check if the processing time is within an acceptable range (e.g., less than 1 second)
    self.assertLess(end_time - start_time, 1.0, "Processing time for large grid is too long")

def test_forward_consistency(self):
    actor = DiagGaussianActorCNN(
        obs_dim={'occupancy_grid': (3, 32, 32), 'input_for_FC_net': (10,)},
        action_dim=(2,),
        log_std_bounds=[-5, 2]
    )
    
    # Create dummy input
    grid = torch.rand(1, 3, 32, 32)
    input_for_FC_net = torch.rand(1, 10)
    obs = {'occupancy_grid': grid, 'input_for_FC_net': input_for_FC_net}
    
    # First forward pass
    dist1 = actor.forward(obs)
    
    # Second forward pass with the same input
    dist2 = actor.forward(obs)
    
    # Check if the outputs are the same
    self.assertTrue(torch.allclose(dist1.loc, dist2.loc))
    self.assertTrue(torch.allclose(dist1.scale, dist2.scale))
