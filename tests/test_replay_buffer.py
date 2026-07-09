from pbl.replay_buffer import ReplayBuffer
import unittest

class TestReplayBuffer(unittest.TestCase):
    def setUp(self) -> None:
        self.capacity = 10
        self.window = 1
        self.obs_shape = (1, 2)
        self.action_shape = (1, 2)
        self.num_features = 1
        self.device = "cpu"
        self.replay_buffer = ReplayBuffer(self.obs_shape, self.action_shape, self.num_features, self.capacity, self.device, self.window)

