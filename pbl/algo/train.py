#!/usr/bin/env python3

import copy
import math
import os
import pickle as pkl
import sys
import time
from collections import deque

import exputils as eu
import exputils.data.logging as log
import gymnasium as gym
import numpy as np
import torch
#import tqdm
# from logger import Logger
from pbl.agent.sac import SACAgent
from pbl.replay_buffer import ReplayBuffer
from pbl.reward_model import NeuralModel
from pbl.utils import eval_mode, make_env, set_seed_everywhere


class Workspace(object):
    """
    class docstring.
    """
    @staticmethod
    def default_config():
        dc = eu.AttrDict(
            seed = 0,
            work_dir = os.getcwd(),
            replay_buffer_capacity=1e6,
            num_train_steps = 2e5,

            eval_frequency = 10,
            num_eval_episodes = 10,

            agent=eu.AttrDict(
                cls = SACAgent,
                config = eu.AttrDict() #use the default config in SACAgent class
            ),

            reward_model = eu.AttrDict(
                cls = NeuralModel,
                config = eu.AttrDict() #use the default config in the reward_model class
            ),

            feed_type = 0,
            reward_update = 200,
            label_margin = 0,
            num_seed_steps = 1000,
            num_unsup_steps = 5000,
            reward_schedule = 0,
            reset_update = 100,
            max_feedback = 1400,
            num_interact = 5000,
            topK = 5,
            wrapper = None,
            feature_index = [],
            
            reward_function = None
        )
        return dc


    def __init__(self, env, config = None, **kwargs):
        self.config = eu.combine_dicts(kwargs, config, self.default_config())
        
        print(f'workspace: {self.config.work_dir}')

        self.logger = None
        set_seed_everywhere(self.config.seed)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.log_success = False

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
        if hasattr(self.env.unwrapped, 'num_features'):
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

        # for logging
        self.total_feedback = 0
        self.labeled_feedback = 0
        self.step = 0
        log.activate_tensorboard()

        self.reward_model = eu.misc.create_object_from_config(self.config.reward_model, 
                                                            self.env.unwrapped.num_features, 
                                                            self.env.spec.max_episode_steps)

    def evaluate(self):
        """
        The function evaluates the agent on the environment for a number of episodes and returns the
        average reward per episode
        """
        average_episode_reward = 0
        average_true_episode_reward = 0
        success_rate = 0

        for episode in range(self.config.num_eval_episodes):
            obs, _ = self.env.reset()
            self.agent.reset()
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            while not done:
                with eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                obs, reward, terminated, truncated, extra = self.env.step(action)
                done = terminated or truncated
                reward_hat = self.reward_model(np.array([*extra['features']]).reshape(1,-1))
                episode_reward += reward_hat
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])

            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success

        average_episode_reward /= self.config.num_eval_episodes
        average_true_episode_reward /= self.config.num_eval_episodes
        if self.log_success:
            success_rate /= self.config.num_eval_episodes
            success_rate *= 100.0

        log.add_value('eval_step', self.step, log_to_tb = False)
        log.add_scalar('eval/episode_reward', average_episode_reward, tb_global_step=self.step)
        log.add_scalar('eval/true_episode_reward', average_true_episode_reward, tb_global_step=self.step)
        print(f'step: {self.step}, eval/episode_reward: {average_episode_reward}, eval/true_episode_reward: {average_true_episode_reward}')
        # if self.log_success:
            # self.logger.log('eval/success_rate', success_rate,
            #         self.step)
            # self.logger.log('train/true_episode_success', success_rate,
            #             self.step)
        # self.logger.dump(self.step)

    def learn_reward(self, first_flag=0):
        """
        The function `learn_reward` is used to train the reward model

        :param first_flag: whether it is the first time to train, defaults to 0 (optional)
        """
        # get feedbacks
        labeled_queries, noisy_queries = 0, 0
        if first_flag == 1:
            # if it is first time to get feedback, need to use random sampling
            labeled_queries = self.reward_model.uniform_sampling()
        else:
            if self.config.feed_type == 0:
                labeled_queries = self.reward_model.uniform_sampling()
            elif self.config.feed_type == 1:
                labeled_queries = self.reward_model.disagreement_sampling()
            elif self.config.feed_type == 2:
                labeled_queries = self.reward_model.entropy_sampling()
            elif self.config.feed_type == 3:
                labeled_queries = self.reward_model.kcenter_sampling()
            elif self.config.feed_type == 4:
                labeled_queries = self.reward_model.kcenter_disagree_sampling()
            elif self.config.feed_type == 5:
                labeled_queries = self.reward_model.kcenter_entropy_sampling()
            else:
                raise NotImplementedError

        self.total_feedback += self.reward_model.mb_size
        self.labeled_feedback += labeled_queries

        train_acc = 0
        if self.labeled_feedback > 0:
            # update reward
            for epoch in range(self.config.reward_update):
                if self.config.label_margin > 0 or self.reward_model.teacher_eps_equal > 0:
                    train_acc = self.reward_model.train_soft_reward()
                else:
                    train_acc = self.reward_model.train_reward()
                total_acc = np.mean(train_acc)

                if total_acc > 0.97:
                    break;
        log.add_scalar('reward/ensemble_acc', total_acc, tb_global_step=self.total_feedback)
        print("Reward function is updated!! ACC: " + str(total_acc))

    def run(self):
        """
        The agent interacts with the environment, and the agent's experience is stored in the replay
        buffer. The agent is trained on the replay buffer, and the reward model is trained on the reward
        model's buffer
        """
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0

        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10)
        start_time = time.time()

        interact_count = 0
        while self.step < self.config.num_train_steps:
            progress = self.step / self.config.num_train_steps * 100
            eu.update_status(f'{progress}%')
            if done:
                if self.step > 0:
                #     self.logger.log('train/duration', time.time() - start_time, self.step)
                    start_time = time.time()
                #     self.logger.dump(
                #         self.step, save=(self.step > self.cfg.num_seed_steps))

                # evaluate agent periodically
                if self.step > 0 and episode % self.config.eval_frequency == 0:
                    log.add_value('eval/episode', episode, tb_global_step=self.step)
                    self.evaluate()

                log.add_value('train_step', self.step, log_to_tb=False)
                log.add_scalar('train/episode_reward', episode_reward, tb_global_step=self.step)
                log.add_scalar('train/true_episode_reward', true_episode_reward, tb_global_step=self.step)
                log.add_scalar('train/total_feedback', self.total_feedback, tb_global_step=self.step)
                log.add_scalar('train/labeled_feedback', self.labeled_feedback, tb_global_step=self.step)
                print(f'step : {self.step} train/episode_reward: {episode_reward}, train/true_episode_reward: {true_episode_reward}, train/total_feedback: {self.total_feedback}, train/labeled_feedback: {self.labeled_feedback}')
                # if self.log_success:
                #     self.logger.log('train/episode_success', episode_success,
                #         self.step)
                #     self.logger.log('train/true_episode_success', episode_success,
                #         self.step)

                obs, _ = self.env.reset()
                self.agent.reset()
                done = False
                episode_reward = 0
                avg_train_true_return.append(true_episode_reward)
                true_episode_reward = 0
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

            # run training update
            if self.step == (self.config.num_seed_steps + self.config.num_unsup_steps):
                # update schedule
                if self.config.reward_schedule == 1:
                    frac = (self.config.num_train_steps-self.step) / self.config.num_train_steps
                    if frac == 0:
                        frac = 0.01
                elif self.config.reward_schedule == 2:
                    frac = self.config.num_train_steps / (self.config.num_train_steps-self.step +1)
                else:
                    frac = 1
                self.reward_model.change_batch(frac)

                # update margin --> not necessary / will be updated soon
                new_margin = np.mean(avg_train_true_return) * (self.reward_model.size_segment / self.env.spec.max_episode_steps)
                self.reward_model.set_teacher_thres_skip(new_margin)
                self.reward_model.set_teacher_thres_equal(new_margin)

                # first learn reward
                self.learn_reward(first_flag=1)

                # relabel buffer
                self.replay_buffer.relabel_with_predictor(self.reward_model)

                # reset Q due to unsuperivsed exploration
                self.agent.reset_critic()

                # update agent
                self.agent.update_after_reset(
                    self.replay_buffer, self.logger, self.step,
                    gradient_update=self.config.reset_update,
                    policy_update=True)

                # reset interact_count
                interact_count = 0
            elif self.step > self.config.num_seed_steps + self.config.num_unsup_steps:
                # update reward function
                if self.total_feedback < self.config.max_feedback:
                    if interact_count == self.config.num_interact:
                        # update schedule
                        if self.config.reward_schedule == 1:
                            frac = (self.config.num_train_steps-self.step) / self.config.num_train_steps
                            if frac == 0:
                                frac = 0.01
                        elif self.config.reward_schedule == 2:
                            frac = self.config.num_train_steps / (self.config.num_train_steps-self.step +1)
                        else:
                            frac = 1
                        self.reward_model.change_batch(frac)

                        # update margin --> not necessary / will be updated soon
                        new_margin = np.mean(avg_train_true_return) * (self.reward_model.size_segment / self.env.spec.max_episode_steps)
                        self.reward_model.set_teacher_thres_skip(new_margin) #ToDo: verify this line (may be buggy)
                        self.reward_model.set_teacher_thres_equal(new_margin)

                        # corner case: new total feed > max feed
                        if self.reward_model.mb_size + self.total_feedback > self.config.max_feedback:
                            self.reward_model.set_batch(self.config.max_feedback - self.total_feedback)

                        self.learn_reward()
                        self.replay_buffer.relabel_with_predictor(self.reward_model)
                        interact_count = 0

                self.agent.update(self.replay_buffer, self.logger, self.step, 1)

            # unsupervised exploration
            elif self.step > self.config.num_seed_steps:
                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step,
                                            gradient_update=1, K=self.config.topK)

            next_obs, reward, terminated, truncated, extra = self.env.step(action)
            done = terminated or truncated
            reward_hat = self.reward_model(np.array([*extra['features']]).reshape(1,-1))

            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if truncated else done
            episode_reward += reward_hat
            true_episode_reward += reward

            if self.log_success:
                episode_success = max(episode_success, extra['success'])

            # adding data to the reward training data
            self.reward_model.add_data(reward, terminated, truncated, *extra['features'])
            
            self.replay_buffer.add(
                obs, action, reward_hat,
                next_obs, done, done_no_max, np.array([*extra['features']]))

            obs = next_obs
            episode_step += 1
            self.step += 1
            interact_count += 1

        self.agent.save(self.config.work_dir, self.step)
        self.reward_model.save(self.config.work_dir, self.step)
        log.save()

# #@hydra.main(config_path='config/train_PEBBLE.yaml', strict=True)
# def main(cfg):
#     """
#     main function
#     """
#     workspace = Workspace(cfg)
#     workspace.run()

# if __name__ == '__main__':
#     main()
