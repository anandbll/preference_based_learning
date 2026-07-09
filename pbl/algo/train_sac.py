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
from pbl.utils import eval_mode, make_env, set_seed_everywhere
from pbl.replay_buffer import ReplayBuffer

class Workspace(object):

    @staticmethod
    def default_config():
        dc = eu.AttrDict(
            seed = 0,  
            work_dir = os.getcwd(),
            replay_buffer_capacity=1e6,
            num_train_steps = 1e6,

            eval_frequency = 10,
            num_eval_episodes = 10,

            agent=eu.AttrDict(
                cls = SACAgent,
                config = eu.AttrDict() #use the default config in SACAgent class
            ),

            reward_model = eu.AttrDict(
                cls = None,
                config = eu.AttrDict() #use the default config in the reward_model class
            ),

            num_seed_steps = 1000,
            num_unsup_steps = 5000,
            reset_update = 100,
            topK = 5,
            wrapper = None,
            feature_index = [],
            
            reward_function = None
        )
        return dc


    def __init__(self, env, config = None, **kwargs):
        self.config = eu.combine_dicts(kwargs, config, self.default_config())

        print(f'workspace: {self.config.work_dir}')

        set_seed_everywhere(self.config.seed)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.log_success = False
        self.step = 0
        self.logger = None
        # make env
        self.env = make_env(env, self.config.seed, wrapper = self.config.wrapper, feature_index = self.config.feature_index)
        if "Test"+env in gym.envs.registry.keys():
            self.test_env = make_env("Test"+env, self.config.seed, wrapper = self.config.wrapper, feature_index = self.config.feature_index)
        
        else:
            self.test_env = make_env(env, self.config.seed, wrapper = self.config.wrapper, feature_index = self.config.feature_index)
        
        if self.config.reward_function:
            self.env.unwrapped.set_reward(config=self.config.reward_function)

        if type(self.env.observation_space) is gym.spaces.Box:
            obs_dim = self.env.observation_space.shape
        else:
            obs_dim = {key: self.env.observation_space[key].shape for key in self.env.observation_space}
        action_dim = self.env.action_space.shape
        action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        self.agent = eu.misc.create_object_from_config(self.config.agent, obs_dim, action_dim, action_range, device = self.device)
        
        # no relabel
        
        if hasattr(self.env, 'num_features'):
            self.replay_buffer = ReplayBuffer(
                obs_dim,
                action_dim,
                self.env.unwrapped.num_features,
                int(self.config.replay_buffer_capacity),
                self.device)
        else:
            self.replay_buffer = ReplayBuffer(
                obs_dim,
                action_dim,
                0,
                int(self.config.replay_buffer_capacity),
                self.device)            
        meta_file = os.path.join(self.config.work_dir, 'metadata.pkl')
        pkl.dump({'cfg': self.config, 'env': self.env.unwrapped.config}, open(meta_file, "wb"))
        log.activate_tensorboard()

    def evaluate(self):
        average_episode_reward = 0
        if self.log_success:
            success_rate = 0
            
        for episode in range(self.config.num_eval_episodes):
            obs, _ = self.test_env.reset()
            done = False
            episode_reward = 0
            
            if self.log_success:
                episode_success = 0

            while not done:
                with eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                obs, reward, terminated, truncated, extra = self.test_env.step(action)
                done = terminated or truncated

                episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])

            average_episode_reward += episode_reward
            if self.log_success:
                success_rate += episode_success
            
        average_episode_reward /= self.config.num_eval_episodes
        if self.log_success:
            success_rate /= self.config.num_eval_episodes
            success_rate *= 100.0

        log.add_value('eval_step', self.step, log_to_tb = False)
        log.add_scalar('eval/true_episode_reward', average_episode_reward, tb_global_step=self.step)
        print(f'step: {self.step}, eval/episode_reward: {average_episode_reward}')

        
    def run(self):
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        start_time = time.time()
        fixed_start_time = time.time()
        
        while self.step < self.config.num_train_steps:
            progress = self.step / self.config.num_train_steps * 100
            eu.update_status(f'{progress}%')
            # print(self.step)
            if done:
                # print(done)
                # if self.step > 0:
                #     self.logger.log('train/duration',
                #                     time.time() - start_time, self.step)
                #     self.logger.log('train/total_duration',
                #                     time.time() - fixed_start_time, self.step)
                #     start_time = time.time()
                #     self.logger.dump(
                #         self.step, save=(self.step > self.cfg.num_seed_steps))

                # evaluate agent periodically

                if self.step > 0 and episode % self.config.eval_frequency == 0:
                    log.add_value('train_step', self.step, log_to_tb = False)
                    self.evaluate()

                log.add_value('train_step', self.step)
                log.add_scalar('train/true_episode_reward', episode_reward,
                                tb_global_step=self.step)

                # if self.log_success:
                #     self.logger.log('train/episode_success', episode_success,
                #         self.step)
                print(f'step : {self.step} train/episode_reward: {episode_reward}')
                            
                obs, _ = self.env.reset()

                done = False
                episode_reward = 0
                if self.log_success:
                    episode_success = 0
                episode_step = 0
                episode += 1

                # self.logger.log('train/episode', episode, self.step)

            # sample action for data collection
            if self.step < self.config.num_seed_steps:
                action = self.env.action_space.sample()
            else:
                with eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            if self.step > self.config.num_seed_steps:
                self.agent.update(self.replay_buffer, self.logger, self.step)
            
            next_obs, reward, terminated, truncated, extra = self.env.step(action)     
            done = terminated or truncated  
            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if terminated else done
            episode_reward += reward
            
            if self.log_success:
                episode_success = max(episode_success, extra['success'])
            if hasattr(self.env, 'num_features'):    
                self.replay_buffer.add(
                    obs, action, 
                    reward, next_obs, done,
                    done_no_max,
                    np.array([*extra['features']]))
            else:
                self.replay_buffer.add(
                    obs, action, 
                    reward, next_obs, done,
                    done_no_max,
                    np.array([]))
            obs = next_obs
            episode_step += 1
            self.step += 1

        
        self.agent.save(self.config.work_dir, self.step)
        log.save()

        
# def main(cfg):
#     workspace = Workspace(cfg)
#     workspace.run()

# if __name__ == '__main__':
#     main()