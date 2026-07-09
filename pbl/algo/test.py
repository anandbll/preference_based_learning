#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
import os
import sys
import time
import gymnasium as gym
import pickle as pkl
import exputils as eu
import exputils.data.logging as log
from pbl.agent.sac import SACAgent
from pbl.utils import eval_mode, make_env, set_seed_everywhere, make_test_env
from pbl.replay_buffer import ReplayBuffer
from pbl.agent import DiagGaussianActorCNN, DoubleQCriticCNN
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.cm import get_cmap
import mpi_sim.core.module_library as modlib
import uuid

def plot(trajectories, info, save_plots='', trajectory_grid_show=False):
    
    fig, ax = plt.subplots()
    
    for human in [key for key in trajectories if key != 'robot']:
        trajectories[human] = trajectories[human].reshape(-1, 2)
        x = trajectories[human][:, 0]
        y = trajectories[human][:, 1]
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = plt.Normalize(0, len(x))
        lc = LineCollection(segments, cmap='Greys', norm=norm, label = 'human_'+str(human))
        # Set the values used for colormapping
        lc.set_array(list(range(len(x))))
        lc.set_linewidth(3)
        line = ax.add_collection(lc)
        
    trajectories['robot'] = trajectories['robot'].reshape(-1, 2)
    x = trajectories['robot'][:, 0]
    y = trajectories['robot'][:, 1]
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    norm = plt.Normalize(0, len(x))
    lc = LineCollection(segments, cmap='viridis', norm=norm, label = 'robot')
    # Set the values used for colormapping
    lc.set_array(list(range(len(x))))
    lc.set_linewidth(4)
    line = ax.add_collection(lc)
            
    ax.set_yticks([])
    ax.set_xticks([])
    
    start = trajectories['robot'][0,:]
    ax.scatter(start[0], start[1], marker="^",color="black", label="start positions")
    for human in [key for key in trajectories if key != 'robot']:
        start = trajectories[human][0,:]
        ax.scatter(start[0], start[1], marker="^",color="black")

    # Plot the goal point
    goal = info['goal_position']
    ax.scatter(goal[0], goal[1], color="red", label="robot's goal position") 
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

    ax.legend(loc='upper right',bbox_to_anchor=(1, 0),fancybox=True, shadow=True, ncol=3)
    if save_plots :
        fig.savefig(save_plots)
    if trajectory_grid_show:
        plt.show()
    plt.close()

class TestWorkspace(object):
    
    @staticmethod
    def default_config():
        dc = eu.AttrDict(
            seed = 0,  
            agent=eu.AttrDict(
                cls = SACAgent
            ),
            model_dir = '.',
            step='50000',
            num_eval_episodes = 1,
            wrapper = None,
            feature_index = [],
            work_dir = os.getcwd(),
            plot_function=plot
        )    
        return dc
    
    def __init__(self, env, config = None, **kwargs):
        self.config = eu.combine_dicts(kwargs, config, self.default_config())
        self.work_dir = self.config.work_dir
        print(f'workspace: {self.work_dir}')
        
        set_seed_everywhere(self.config.seed)
        self.env = make_env(env, self.config.wrapper, self.config.feature_index)
        self.render_env = make_test_env(env, self.config.wrapper, self.config.feature_index)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if type(self.env.observation_space) is gym.spaces.Box:
            obs_dim = self.env.observation_space.shape
        else:
            obs_dim = {key: self.env.observation_space[key].shape for key in self.env.observation_space}
        action_dim = self.env.action_space.shape
        action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        print(obs_dim)
        self.agent = eu.misc.create_object_from_config(self.config.agent, obs_dim, action_dim, action_range, device = self.device)
        self.agent.load(self.config.model_dir, self.config.step)
        self.action_buffer = []
        
    def render(self):
        # self.render_env.step(self.render_env.action_space.sample())
        obs, info = self.render_env.reset()
        # plt.close()
        done = False
        step = 0
        while not done:
            action = self.agent.act(obs, info)
            self.action_buffer.append(action)
            obs, _, terminated, truncated, info = self.render_env.step(action)
            done = terminated or truncated
            # print(self.render_env.agent.position, self.render_env.goal_position)
            step += 1
        print(step)
        dict_lst = self.render_env.render()
        trajectories = {}

        for d in dict_lst:
            for key, value in d.items():
                if key in trajectories:
                    trajectories[key] = np.vstack((trajectories[key], np.array(d[key])))
                else:
                    trajectories[key] = np.array(d[key])
        
        self.config.plot_function(trajectories, info, 
                                  save_plots=self.config.work_dir+f'./video/trajectories_{self.config.seed}.png')
        
    def evaluate_action(self):
        foward_velocity = [action[0] + 1 for action in self.action_buffer]
        steering_angle = [action[1] for action in self.action_buffer]
        counts, bins = np.histogram(foward_velocity)
        plt.close()
        plt.stairs(counts, bins)
        plt.savefig(self.config.work_dir+f'./video/foward_velocity_{self.config.seed}.png')
        plt.close()
        counts, bins = np.histogram(steering_angle)
        plt.stairs(counts, bins)
        plt.savefig(self.config.work_dir+f'./video/steering_angle_{self.config.seed}.png')
        plt.close()
        
    