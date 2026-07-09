from typing import Callable, Dict, List, Tuple, Union

import exputils as eu
import exputils.data.logging as log
import numpy as np
import torch
import torch.nn as nn

from .reward_model import RewardModel


def uniform_logprior(point):
    """
    This is a log prior belief over the user. Specifically, it is a uniform distribution over ||weights|| <= 1.
    
    Args:
        params (Dict): parameters of the user for which the log prior is going to be calculated.
    Returns: 
        float: the (unnormalized) log probability of weights, which is 0 (as 0 = log 1) if ||weights|| <= 1, and negative infitiny otherwise.
    """
    if np.linalg.norm(point, 1) <= 1:
        return 0.
    return -np.inf


def gaussian_proposal(point):
    """
    For the Metropolis-Hastings sampling algorithm, this function generates the next step in the Markov chain,
    with a Gaussian distribution of standard deviation 0.05.
    
    Args:
        point (Dict): the current point in the Markov chain.
    
    Returns:
        Dict: the next point in the Markov chain.
    """
    next_point = {}
    if getattr(point, "shape", None) is not None:
        shape = list(point.shape)
    elif isinstance(point, list):
        shape = np.array(point).shape
    else:
        point = [1]
    next_point = point + np.random.randn(*shape) * 0.05
    next_point /= np.linalg.norm(next_point, 1)
    return next_point


def get_random_normalized_vector(dim):
    """
    Returns a random normalized vector with the given dimensions.
    
    Args:
        dim (int): The dimensionality of the output vector.
        
    Returns:
        numpy.array: A random normalized vector that lies on the surface of the :py:attr:`dim`-dimensional hypersphere.
    """
    vec = np.random.randn(dim)
    return vec / np.linalg.norm(vec, 1)


class BayesianModel(RewardModel):

    @staticmethod
    def default_config():
        parent_config = RewardModel.default_config()
        default_config = eu.AttrDict(
            logprior = uniform_logprior,
            num_samples = 100,
            burnin = 200,
            thin = 20,
            proposal_distribution = gaussian_proposal,
            reward_shape = np.dot,
            num_parameters = 0,
            initial_point_function = get_random_normalized_vector
        )
        default_config = eu.combine_dicts(default_config, parent_config)        
        return default_config 
    
    def __init__(self, num_features, max_episodes_steps,config=None,  **kwargs):
        super(BayesianModel, self).__init__(
            num_features, max_episodes_steps,config=config, **kwargs)
        self.dataset = []
        if self.config.num_parameters == 0:
            initial_point = self.config.initial_point_function(num_features)
        else:
            initial_point = self.config.initial_point_function(self.config.num_parameters)
        self.mean = initial_point
        self.reward_function = lambda r:self.config.reward_shape(self.mean, r)
        # self.train_reward(initial_point)
        
    def train_reward(self, initial_point = None):
        """
        Updates the belief distribution based on the new feedback (query-response pairs), by adding these to
        the current dataset and then re-sampling with Metropolis-Hastings.
        Args:
            data (QueryWithResponse or List[QueryWithResponse]): one or more QueryWithResponse, which
                contains multiple trajectory options and the index of the one the user selected as most optimal
            initial_point (Dict): the initial point to start Metropolis-Hastings from, will be set to the mean
                           from the previous distribution if None
        """
        if initial_point is None:
            initial_point = self.mean
        
        samples, logprobs = self.create_samples(initial_point)
        self.mean = self.compute_mean(samples)
        self.logprobs = self.compute_logprobs(logprobs)
        max_len = self.config.capacity if self.buffer_full else self.buffer_index
        for i in range(self.mean.shape[0]):
            log.add_scalar(f'reward/network_{0}_weights_{i}', self.mean[i], tb_global_step=max_len)
        log.add_scalar('reward/logprobs', self.logprobs, tb_global_step=max_len)
        model_accuracy = self.compute_accuracy()
        print(f'Accuracy: {model_accuracy}, Mean: {self.mean}, Logprobs: {self.logprobs}')        
        return model_accuracy #ToDo: compute accurracy of the model
        
        
    def create_samples(self, initial_point):
        """Samples num_samples many user parameters from the posterior using Metropolis-Hastings.
        
        Args:
            initial_point (Dict): initial point to start the chain for Metropolis-Hastings.
        
        Returns:
            2-tuple:
                - List[Dict]: dictionaries where each dictionary is a sample of user parameters.
                - List[float]: float values where each entry is the log-probability of the corresponding sample.
        """
        burnin = self.config.burnin
        thin = self.config.thin
        proposal_distribution = self.config.proposal_distribution
        
        samples = []
        logprobs = []
        curr_point = initial_point.copy()
        curr_logprob = self.config.logprior(curr_point) + self.loglikelihood_dataset(curr_point)
        samples.append(curr_point)
        logprobs.append(curr_logprob)
        for _ in range(burnin + thin * self.config.num_samples - 1):
            next_point = proposal_distribution(curr_point)
            next_logprob = self.config.logprior(next_point) + self.loglikelihood_dataset(next_point)
            if np.log(np.random.rand()) < next_logprob - curr_logprob:
                curr_point = next_point.copy()
                curr_logprob = next_logprob
            samples.append(curr_point)
            logprobs.append(curr_logprob)
        samples, logprobs = samples[burnin::thin], logprobs[burnin::thin]
        return samples, logprobs
        
    def compute_mean(self, samples):
        """Returns the mean of the belief distribution by taking 
        the mean over the samples generated by Metropolis-Hastings."""
        mean_params = np.mean(samples, axis=0)
        # mean_params /= np.linalg.norm(mean_params, 1)
        return mean_params
    
    def compute_logprobs(self, logprobs): #ToDO: change to compute correct likelihood
        return self.loglikelihood_dataset(self.mean)
    
    def __call__(self, *inputs, **kwargs):
        
        assert len(inputs) == 1
        if len(inputs[0].shape) == 2:
            rewards = np.apply_along_axis(lambda x:self.reward_function(x), 1, inputs[0])
            return rewards.reshape(-1, 1)
        return self.reward_function(inputs[0])
    
    def loglikelihood_dataset(self, weights):
        
        if self.buffer_full:
            return np.sum([self.loglikelihood(seg_1, seg_2, labels, weights) for seg_1, seg_2, labels in zip(self.buffer_seg1, self.buffer_seg2, self.buffer_label)])
        elif self.buffer_index != 0:
            return np.sum([self.loglikelihood(seg_1, seg_2, labels, weights) for seg_1, seg_2, labels in zip(self.buffer_seg1[:self.buffer_index], self.buffer_seg2[:self.buffer_index], self.buffer_label[:self.buffer_index])])
        else:
            return 0
    
    def loglikelihood(self, seg_1, seg_2, labels, weights):
        
        feature_1 = np.sum(seg_1, axis = 0)
        feature_2 = np.sum(seg_2, axis = 0)
        reward_1 = self.config.reward_shape(weights, feature_1).reshape(1, -1)
        reward_2 = self.config.reward_shape(weights, feature_2).reshape(1, -1)
        rewards = np.concatenate([reward_1, reward_2])
        rewards = self.config.teacher_beta * rewards
        
        return rewards[int(labels[0])] - np.log(np.sum(np.exp(rewards)))
    
    def compute_accuracy(self):
        max_len = self.config.capacity if self.buffer_full else self.buffer_index
        acc = 0
        for index in range(max_len):
            seg_1 = self.buffer_seg1[index]
            seg_2 = self.buffer_seg2[index]
            labels = self.buffer_label[index]
            feature_1 = np.sum(seg_1, axis = 0)
            feature_2 = np.sum(seg_2, axis = 0)
            reward_1 = self.reward_function(feature_1).reshape(1, -1)
            reward_2 = self.reward_function(feature_2).reshape(1, -1)
            rewards = np.concatenate([reward_1, reward_2])
            if np.argmax(rewards) == int(labels[0]):
                acc += 1
        if max_len != 0:
            return acc/max_len
        return 0        

    def save(self, directory, step):
        """
        It saves the state of the neural network to a file

        :param directory: the directory where the model will be saved
        :param step: the current step of training
        """
        pass #Todo