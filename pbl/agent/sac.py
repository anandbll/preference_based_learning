import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import exputils as eu
import exputils.data.logging as log
from pbl.agent import Agent
from pbl.agent.actor import DiagGaussianActor
from pbl.agent.critic import DoubleQCritic

from .utils import TorchRunningMeanStd, soft_update_params, to_np, should_log


def compute_state_entropy(obs, full_obs, k):
    batch_size = 500
    with torch.no_grad():
        dists = []
        for idx in range(len(full_obs) // batch_size + 1):
            start = idx * batch_size
            end = (idx + 1) * batch_size
            dist = torch.norm(
                obs[:, None, :] - full_obs[None, start:end, :], dim=-1, p=2
            )
            dists.append(dist)

        dists = torch.cat(dists, dim=1)
        knn_dists = torch.kthvalue(dists, k=k + 1, dim=1).values
        state_entropy = knn_dists
    return state_entropy.unsqueeze(1)

class SACAgent(Agent):
    """SAC algorithm."""

    @staticmethod
    def default_config():
        dc = eu.AttrDict( 

            s_ent_stats=eu.AttrDict(
                cls = TorchRunningMeanStd,
                shape = [1]
            ),

            normalize_state_entropy = True,
            init_temperature = 0.1,
            discount = 0.99,
            batch_size = 1024, # 1024 for Walker, 512 for Meta-world
            learnable_temperature = True,

            # alpha
            alpha_optim = eu.AttrDict(
                cls = torch.optim.Adam,
                lr = 0.0001,
                betas = (0.9, 0.999)
                ),

            # actor
            actor = eu.AttrDict(
                cls = DiagGaussianActor,
                hidden_dim = 1024,
                hidden_depth = 2,
                log_std_bounds = [-5, 2]
                ),
            actor_optim = eu.AttrDict(
                cls = torch.optim.Adam,
                lr = 0.0001,
                betas = (0.9, 0.999)
                ),
            actor_update_frequency = 1,
            
            # critic
            critic = eu.AttrDict(
                cls = DoubleQCritic,
                hidden_dim = 1024,
                hidden_depth = 2
                ),            
            critic_optim = eu.AttrDict(
                cls = torch.optim.Adam,
                lr = 0.0001,
                betas = (0.9, 0.999)
                ),
            critic_tau = 0.005,
            critic_target_update_frequency = 2
        )
        
        return dc

    def __init__(self, obs_dim, action_dim, action_range, config = None, **kwargs):
        super().__init__()

        self.config = eu.combine_dicts(kwargs, config, self.default_config())

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_range = action_range
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.s_ent_stats = eu.misc.create_object_from_config(self.config.s_ent_stats)
        self.s_ent_stats.to(self.device)
        
        # critic
        self.critic = eu.misc.create_object_from_config(self.config.critic, self.obs_dim, self.action_dim).to(self.device)
        self.critic_target = eu.misc.create_object_from_config(self.config.critic, self.obs_dim, self.action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = eu.misc.create_object_from_config(self.config.critic_optim, self.critic.parameters())

        # actor
        self.actor = eu.misc.create_object_from_config(self.config.actor, self.obs_dim, self.action_dim).to(self.device)
        self.actor_optimizer = eu.misc.create_object_from_config(self.config.actor_optim, self.actor.parameters())     

        # alpha
        self.log_alpha = torch.tensor(np.log(self.config.init_temperature)).to(self.device)
        self.log_alpha.requires_grad = True
        self.log_alpha_optimizer = eu.misc.create_object_from_config(self.config.alpha_optim, [self.log_alpha])
        
        # set target entropy to -|A|
        self.target_entropy = -action_dim[0]
        
        # change mode
        self.train()
        self.critic_target.train()
    
    def reset_critic(self):
        self.critic = eu.misc.create_object_from_config(self.config.critic, self.obs_dim, self.action_dim).to(self.device)
        self.critic_target = eu.misc.create_object_from_config(self.config.critic, self.obs_dim, self.action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = eu.misc.create_object_from_config(self.config.critic_optim, self.critic.parameters())

    
    def reset_actor(self):
        # reset log_alpha
        self.log_alpha = torch.tensor(np.log(self.config.init_temperature)).to(self.device)
        self.log_alpha.requires_grad = True
        self.log_alpha_optimizer = eu.misc.create_object_from_config(self.config.alpha_optim, [self.log_alpha])

        
        # reset actor
        self.actor = eu.misc.create_object_from_config(self.config.actor, self.obs_dim, self.action_dim).to(self.device)
        self.actor_optimizer = eu.misc.create_object_from_config(self.config.actor_optim, self.actor.parameters())     

        
    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, sample=False):
        obs = copy.deepcopy(obs)
        if isinstance(obs, dict):
            for key in obs:
                obs[key] = torch.FloatTensor(obs[key]).to(self.device)
                obs[key] = obs[key].unsqueeze(0)
        else:
            obs = torch.FloatTensor(obs).to(self.device)
            obs = obs.unsqueeze(0)
        dist = self.actor(obs)
        action = dist.sample() if sample else dist.mean
        action = action.clamp(*self.action_range)
        assert action.ndim == 2 and action.shape[0] == 1
        return to_np(action[0])

    def update_critic(self, obs, action, reward, next_obs, 
                      not_done, logger, step, print_flag=True):
        
        dist = self.actor(next_obs)
        next_action = dist.rsample()
        log_prob = dist.log_prob(next_action).sum(-1, keepdim=True)
        target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
        target_V = torch.min(target_Q1,
                             target_Q2) - self.alpha.detach() * log_prob
        target_Q = reward + (not_done * self.config.discount * target_V)
        target_Q = target_Q.detach()

        # get current Q estimates
        current_Q1, current_Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(
            current_Q2, target_Q)
        
        if print_flag:
            if should_log(step):
                log.add_scalar('sac_train_critic/loss', critic_loss.detach().cpu(), tb_global_step=step)
                print(f'critic loss: {critic_loss.detach().cpu()}')

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(logger, step)
        
    def update_critic_state_ent(
        self, obs, full_obs, action, next_obs, not_done, logger,
        step, K=5, print_flag=True):
        
        dist = self.actor(next_obs)
        next_action = dist.rsample()
        log_prob = dist.log_prob(next_action).sum(-1, keepdim=True)
        target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
        target_V = torch.min(target_Q1, target_Q2) - self.alpha.detach() * log_prob
        
        # compute state entropy
        state_entropy = compute_state_entropy(obs, full_obs, k=K)
        if print_flag:
            if should_log(step):
                log.add_scalar('sac_train_critic/entropy', state_entropy.mean(), tb_global_step=step)
                log.add_scalar('sac_train_critic/entropy_max', state_entropy.max(), tb_global_step=step)
                log.add_scalar('sac_train_critic/entropy_min', state_entropy.min(), tb_global_step=step)
        
        self.s_ent_stats.update(state_entropy)
        norm_state_entropy = state_entropy / self.s_ent_stats.std
        
        if print_flag:
            if should_log(step):
                log.add_scalar('sac_train_critic/norm_entropy', norm_state_entropy.mean(), tb_global_step=step)
                log.add_scalar('sac_train_critic/norm_entropy_max', norm_state_entropy.max(), tb_global_step=step)
                log.add_scalar('sac_train_critic/norm_entropy_min', norm_state_entropy.min(), tb_global_step=step)
        
        if self.config.normalize_state_entropy:
            state_entropy = norm_state_entropy
        
        target_Q = state_entropy + (not_done * self.config.discount * target_V)
        target_Q = target_Q.detach()

        # get current Q estimates
        current_Q1, current_Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(
            current_Q2, target_Q)
        
        if print_flag:
            if should_log(step):
                log.add_scalar('sac_train_critic/loss', critic_loss.detach().cpu(), tb_global_step=step)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.log(logger, step)
    
    def save(self, model_dir, step):
        torch.save(
            self.actor.state_dict(), '%s/actor_%s.pt' % (model_dir, step)
        )
        torch.save(
            self.critic.state_dict(), '%s/critic_%s.pt' % (model_dir, step)
        )
        torch.save(
            self.critic_target.state_dict(), '%s/critic_target_%s.pt' % (model_dir, step)
        )
        
    def load(self, model_dir, step):
        if not torch.cuda.is_available():
            self.actor.load_state_dict(
                torch.load('%s/actor_%s.pt' % (model_dir, step), map_location=torch.device('cpu'))
            )
            self.critic.load_state_dict(
                torch.load('%s/critic_%s.pt' % (model_dir, step), map_location=torch.device('cpu'))
            )
            self.critic_target.load_state_dict(
                torch.load('%s/critic_target_%s.pt' % (model_dir, step), map_location=torch.device('cpu'))
            )
            
        else:
            self.actor.load_state_dict(
                torch.load('%s/actor_%s.pt' % (model_dir, step))
            )
            self.critic.load_state_dict(
                torch.load('%s/critic_%s.pt' % (model_dir, step))
            )
            self.critic_target.load_state_dict(
                torch.load('%s/critic_target_%s.pt' % (model_dir, step))
            )
        
    def update_actor_and_alpha(self, obs, logger, step, print_flag=False):
        dist = self.actor(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        actor_Q1, actor_Q2 = self.critic(obs, action)

        actor_Q = torch.min(actor_Q1, actor_Q2)
        actor_loss = (self.alpha.detach() * log_prob - actor_Q).mean()
        if print_flag:
            if should_log(step):
                log.add_scalar('sac_train_actor/loss', actor_loss.detach().cpu(), tb_global_step=step)
                log.add_scalar('sac_train_actor/target_entropy', self.target_entropy, tb_global_step=step)
                log.add_scalar('sac_train_actor/entropy', -log_prob.mean().detach().cpu(), tb_global_step=step)

        # optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.actor.log(logger, step)

        if self.config.learnable_temperature:
            self.log_alpha_optimizer.zero_grad()
            alpha_loss = (self.alpha *
                          (-log_prob - self.target_entropy).detach()).mean()
            if print_flag:
                if should_log(step):
                    log.add_scalar('sac_train_alpha/loss', alpha_loss.detach().cpu(), tb_global_step=step)
                    log.add_scalar('sac_train_alpha/value', self.alpha.detach().cpu(), tb_global_step=step)
            alpha_loss.backward()
            self.log_alpha_optimizer.step()
            
    def update(self, replay_buffer, logger, step, gradient_update=1):
        for index in range(gradient_update):
            obs, action, reward, next_obs, not_done, not_done_no_max = replay_buffer.sample(
                self.config.batch_size)

            print_flag = False
            if index == gradient_update -1:
                if should_log(step):
                    log.add_scalar('sac_train/batch_reward', reward.mean().cpu(), tb_global_step=step)
                print_flag = True
                
            self.update_critic(obs, action, reward, next_obs, not_done_no_max,
                               logger, step, print_flag)

            if step % self.config.actor_update_frequency == 0:
                self.update_actor_and_alpha(obs, logger, step, print_flag)

        if step % self.config.critic_target_update_frequency == 0:
            soft_update_params(self.critic, self.critic_target,
                                     self.config.critic_tau)
            
    def update_after_reset(self, replay_buffer, logger, step, gradient_update=1, policy_update=True):
        for index in range(gradient_update):
            obs, action, reward, next_obs, not_done, not_done_no_max = replay_buffer.sample(
                self.config.batch_size)

            print_flag = False
            if index == gradient_update -1:
                if should_log(step):
                    log.add_scalar('sac_train/batch_reward', reward.mean().cpu(), tb_global_step=step)
                print_flag = True
                
            self.update_critic(obs, action, reward, next_obs, not_done_no_max,
                               logger, step, print_flag)

            if index % self.config.actor_update_frequency == 0 and policy_update:
                self.update_actor_and_alpha(obs, logger, step, print_flag)

            if index % self.config.critic_target_update_frequency == 0:
                soft_update_params(self.critic, self.critic_target,
                                         self.config.critic_tau)
            
    def update_state_ent(self, replay_buffer, logger, step, gradient_update=1, K=5):
        for index in range(gradient_update):
            obs, full_obs, action, reward, next_obs, not_done, not_done_no_max = replay_buffer.sample_state_ent(
                self.config.batch_size)

            print_flag = False
            if index == gradient_update -1:
                if should_log(step):
                    log.add_value('sac_train', step)
                    log.add_scalar('sac_train/batch_reward', reward.mean().cpu(), tb_global_step=step)
                print_flag = True
                
            self.update_critic_state_ent(
                obs, full_obs, action, next_obs, not_done_no_max,
                logger, step, K=K, print_flag=print_flag)

            if step % self.config.actor_update_frequency == 0:
                self.update_actor_and_alpha(obs, logger, step, print_flag)

        if step % self.config.critic_target_update_frequency == 0:
            soft_update_params(self.critic, self.critic_target,
                                     self.config.critic_tau)
