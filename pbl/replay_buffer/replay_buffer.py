import numpy as np
import torch

class ReplayBuffer(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, num_features, capacity, device, window=1):
        self.capacity = capacity
        self.device = device
        #print(isinstance(obs_shape, dict))
        #print(type(obs_shape))
        # the proprioceptive obs is stored as float32, pixels obs as uint8
        if isinstance(obs_shape, dict):
            self.obses = {}
            self.next_obses = {}
            for key in obs_shape:
                # obs_dtype = np.float32 if len(obs_shape[key]) == 1 else np.uint8
                self.obses[key] = np.empty((capacity, *obs_shape[key]), dtype=np.float32)
                self.next_obses[key] = np.empty((capacity, *obs_shape[key]), dtype=np.float32)
        else:
            obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8
            self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
            self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, 1), dtype=np.float32)
        self.features = np.empty((capacity, num_features), dtype=np.float32)
        self.window = window

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, done, done_no_max, features):
        if isinstance(obs, dict):
            for key in obs:
                np.copyto(self.obses[key][self.idx], obs[key])
                np.copyto(self.next_obses[key][self.idx], next_obs[key])        
        else:
            np.copyto(self.obses[self.idx], obs)
            np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)
        np.copyto(self.features[self.idx], features)
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
    
    def add_batch(self, obs, action, reward, next_obs, done, done_no_max):
        
        next_index = self.idx + self.window
        if next_index >= self.capacity:
            self.full = True
            maximum_index = self.capacity - self.idx
            if isinstance(obs, dict):
                for key in obs:
                    np.copyto(self.obses[key][self.idx:self.capacity], obs[key][:maximum_index])
                    np.copyto(self.next_obses[key][self.idx:self.capacity], next_obs[key][:maximum_index])                    
            else:
                np.copyto(self.obses[self.idx:self.capacity], obs[:maximum_index])
                np.copyto(self.next_obses[self.idx:self.capacity], next_obs[:maximum_index])
            np.copyto(self.actions[self.idx:self.capacity], action[:maximum_index])
            np.copyto(self.rewards[self.idx:self.capacity], reward[:maximum_index])
            np.copyto(self.not_dones[self.idx:self.capacity], done[:maximum_index] <= 0)
            np.copyto(self.not_dones_no_max[self.idx:self.capacity], done_no_max[:maximum_index] <= 0)
            remain = self.window - (maximum_index)
            if remain > 0:
                if isinstance(obs, dict):
                    for key in obs:      
                        np.copyto(self.obses[key][0:remain], obs[key][maximum_index:])
                        np.copyto(self.next_obses[key][0:remain], next_obs[key][maximum_index:])     
                else:          
                    np.copyto(self.obses[0:remain], obs[maximum_index:])
                    np.copyto(self.next_obses[0:remain], next_obs[maximum_index:])  
                np.copyto(self.actions[0:remain], action[maximum_index:])
                np.copyto(self.rewards[0:remain], reward[maximum_index:])
                np.copyto(self.not_dones[0:remain], done[maximum_index:] <= 0)
                np.copyto(self.not_dones_no_max[0:remain], done_no_max[maximum_index:] <= 0)
            self.idx = remain
        else:
            if isinstance(obs, dict):
                for key in obs:  
                    np.copyto(self.obses[key][self.idx:next_index], obs[key])
                    np.copyto(self.next_obses[key][self.idx:next_index], next_obs[key])
            else:
                np.copyto(self.obses[self.idx:next_index], obs)
                np.copyto(self.next_obses[self.idx:next_index], next_obs)                
            np.copyto(self.actions[self.idx:next_index], action)
            np.copyto(self.rewards[self.idx:next_index], reward)
            np.copyto(self.not_dones[self.idx:next_index], done <= 0)
            np.copyto(self.not_dones_no_max[self.idx:next_index], done_no_max <= 0)
            self.idx = next_index
        
    def relabel_with_predictor(self, predictor):
        batch_size = 200
        total_iter = int(self.idx/batch_size)
        
        if self.idx > batch_size*total_iter:
            total_iter += 1
            
        for index in range(total_iter):
            last_index = (index+1)*batch_size
            if (index+1)*batch_size > self.idx:
                last_index = self.idx
                
            inputs = self.features[index*batch_size:last_index]            
            pred_reward = predictor(inputs)
            self.rewards[index*batch_size:last_index] = pred_reward
            
    def sample(self, batch_size): 
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)
        if isinstance(self.obses, dict):
            obses = {}
            next_obses = {}
            for key in self.obses:
                obses[key] = torch.as_tensor(self.obses[key][idxs], device=self.device).float()
                next_obses[key] = torch.as_tensor(self.next_obses[key][idxs],
                                        device=self.device).float()                   
        else:
            obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
            next_obses = torch.as_tensor(self.next_obses[idxs],
                                        device=self.device).float()            
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_state_ent(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        if isinstance(self.obses, dict):
            obses = {}
            next_obses = {}
            for key in self.obses:
                obses[key] = torch.as_tensor(self.obses[key][idxs], device=self.device).float()
                next_obses[key] = torch.as_tensor(self.next_obses[key][idxs],
                                            device=self.device).float()                                
        else:
            obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
            next_obses = torch.as_tensor(self.next_obses[idxs],
                                        device=self.device).float()            
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        if self.full:
            full_obs = self.obses
        else:
            full_obs = {key:self.obses[key][: self.idx] for key in self.obses} if isinstance(self.obses, dict) \
                        else self.obses[: self.idx]
                        
        full_obs = {key:torch.as_tensor(full_obs[key], device=self.device) for key in full_obs} if isinstance(full_obs, dict) \
                        else torch.as_tensor(full_obs, device=self.device)
        
        return obses, full_obs, actions, rewards, next_obses, not_dones, not_dones_no_max