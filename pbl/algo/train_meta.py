import numpy as np
import pandas as pd
import torch
import exputils as eu
import exputils.data.logging as log
from GPro.acquisitions import UCB
from GPro.kernels import Matern
from GPro.posterior import Laplace
from GPro.preference import ProbitPreferenceGP
from rlkit.torch.networks import MlpEncoder
from rlkit.torch.sac.agent import PEARLAgent
from rlkit.torch.sac.policies import TanhGaussianPolicy

from pbl.default import default_config
from pbl.utils import make_env


class Workspace(object):
    def __init__(self, env, config = None, **kwargs):
        self.config = config
        self.env = make_env(env, self.config.seed)
        if self.config.reward_function:
            self.env.unwrapped.set_reward(config=self.config.reward_function)
        self.obs_dim = int(np.prod(self.env.observation_space.shape))
        self.action_dim = int(np.prod(self.env.action_space.shape))
        self.latent_dim = 3
        self.context_encoder = 6
        self.reward_dim = 1
        self.net_size = 300
        self.encoder_model = MlpEncoder
        self.context_encoder = self.encoder_model(
            hidden_sizes=[200, 200, 200],
            input_size=self.obs_dim*2 + self.action_dim + self.reward_dim,
            output_size=self.context_encoder,
)
        self.policy = TanhGaussianPolicy(
            hidden_sizes=[self.net_size, self.net_size, self.net_size],
            obs_dim=self.obs_dim + self.latent_dim,
            latent_dim=self.latent_dim,
            action_dim=self.action_dim,
)       
        self.agent = PEARLAgent(
            self.latent_dim,
            self.context_encoder,
            self.policy,
            **default_config['algo_params']
)
        self.context_encoder.load_state_dict(torch.load(config.context_encoder))
        self.policy.load_state_dict(torch.load(config.policy))
        log.activate_tensorboard()

        
    def rollout(self, max_path_length=50):
        """
        The following value for the following keys will be a 2D array, with the
        first dimension corresponding to the time dimension.
        - observations
        - actions
        - rewards
        - next_observations
        - terminals
        The next two elements will be lists of dictionaries, with the index into
        the list being the index into the time
        - agent_infos
        - env_infos
        :param env:
        :param agent:
        :param max_path_length:
        :param accum_context: if True, accumulate the collected context
        :param animated:
        :param save_frames: if True, save video of rollout
        :return:
        """
        rewards = []
        o, info = self.env.reset()
        next_o = None
        path_length = 0

        while path_length < max_path_length:
            a, agent_info = self.agent.get_action(o)
            next_o, r, terminated, truncated, env_info = self.env.step(a)
            d = terminated or truncated
            rewards.append(r)
            path_length += 1
            o = next_o

        return dict(
            rewards=np.array(rewards).reshape(-1, 1),
        )
        
    def evaluate_agent(self, num_trajs, max_path_length = 50):
        paths = []
        for n in range(num_trajs):
            path = self.rollout(max_path_length = max_path_length)
            paths.append(path)
        return [sum(p['rewards']) for p in paths]
    
    def compare_z(self, z1, z2, num_trajs):
    
        self.agent.z = torch.Tensor(z1.reshape(1, -1))
        rewards_z1 = self.evaluate_agent(num_trajs)
        self.agent.z = torch.Tensor(z2.reshape(1, -1))
        rewards_z2 = self.evaluate_agent(num_trajs)
    
        a = np.concatenate(rewards_z1) > np.concatenate(rewards_z2)
    
        if a.sum() > num_trajs/2:
            return True
        else:
            return False
        
    def random_sample(self, n, d, bounds, random_state=None):
        if random_state is None:
            random_state = np.random.randint(1e6)
        random_state = np.random.RandomState(random_state)
        sample = random_state.uniform(bounds[:, 0], bounds[:, 1],
                                  size=(n, d))
        return sample
    
    def learn(self):
        d = 3
        bounds = {'x' + str(i): (-3.5, 3.5) for i in range(0, d)}
        X = self.random_sample(n=2, d=d, bounds=np.array(list(bounds.values())))
        #X = np.array([[2.5, 1, -1], [2.3, 0, -.5]])        
        X = np.asarray(X, dtype='float64')
        M = []
        for i in range(len(X)):
            for j in range(i+1, len(X)):
                if self.compare_z(X[i], X[j], 5):
                    M.append([i, j])
                    self.agent.z = torch.Tensor(X[i].reshape(1, -1))
                    perf = self.evaluate_agent(10, max_path_length=200)
                    perf = np.concatenate(perf)
                    log.add_value('train_step', 0, log_to_tb=False)
                    log.add_value('train/true_episode_reward', np.mean(perf), tb_global_step=0)
                    log.add_value('train/true_episode_reward_std', np.std(perf), tb_global_step=0)
                    
                else:
                    M.append([j, i])
                    self.agent.z = torch.Tensor(X[j].reshape(1, -1))
                    perf = self.evaluate_agent(10, max_path_length=200)
                    perf = np.concatenate(perf)
                    log.add_value('train_step', 0, log_to_tb=False)
                    log.add_value('train/true_episode_reward', np.mean(perf), tb_global_step=0)
                    log.add_value('train/true_episode_reward_std', np.std(perf), tb_global_step=0)
                    
        M = np.asarray(M, dtype='int8')        
        max_iter = self.config.max_iter
        GP_params = {'kernel': Matern(length_scale=1, nu=2.5),
                    'post_approx': Laplace(s_eval=1e-5, max_iter=1000,
                                            eta=0.01, tol=1e-3),
                    'acquisition': UCB(kappa=2.576),
                    'alpha': 1e-5,
                    'random_state': None}
        gpr = ProbitPreferenceGP(**GP_params)
        f_prior = None
        method="L-BFGS-B"
        n_init=100
        n_solve = 10
        #X, M = check_x_m(self.X, self.M)

        features = list(bounds.keys())
        M_ind_cpt = M.shape[0] - 1

        iteration = 0
        L = []

        while iteration < max_iter:
            progress = iteration / max_iter
            eu.update_status(f'{progress}%')
            gpr.fit(X, M, f_prior)
            x_optim = gpr.bayesopt(bounds, method, n_init, n_solve)
            f_optim = gpr.predict(x_optim)
            f_prior = np.concatenate((gpr.posterior, f_optim))
            X = np.concatenate((X, x_optim))
            # current preference index in X.
            M_ind_current = M[M.shape[0] - 1][0]
            # suggestion index in X.
            M_ind_proposal = M_ind_cpt + 2
            # current preference vs suggestion.
            df = pd.DataFrame(data=np.concatenate((X[[M_ind_current]],
                                                X[[M_ind_proposal]])),
                            columns=features,
                            index=['preference', 'suggestion'])

            if self.compare_z(X[[M_ind_current]], X[[M_ind_proposal]], self.config.num_feedback):
                new_pair = np.array([M_ind_current, M_ind_proposal])
                #L.append(f(X[[M_ind_current]].reshape(1,)))
                print(X[[M_ind_current]])
                self.agent.z = torch.Tensor(X[[M_ind_current]].reshape(1, -1))
                perf = self.evaluate_agent(10, max_path_length=200)
                perf = np.concatenate(perf)
                print(np.mean(perf))
                log.add_value('train_step', iteration+1, log_to_tb=False)
                log.add_value('train/true_episode_reward', np.mean(perf), tb_global_step=iteration)
                log.add_value('train/true_episode_reward_std', np.std(perf), tb_global_step=iteration)

            else:
                new_pair = np.array([M_ind_proposal, M_ind_current])
                #L.append(f(X[[M_ind_proposal]].reshape(1,)))
                print(X[[M_ind_proposal]])
                self.agent.z = torch.Tensor(X[[M_ind_proposal]].reshape(1, -1))
                perf = self.evaluate_agent(10, max_path_length=200)
                perf = np.concatenate(perf)
                print(np.mean(perf))
                log.add_value('train_step', iteration+1, log_to_tb=False)
                log.add_value('train/true_episode_reward', np.mean(perf), tb_global_step=iteration)
                log.add_value('train/true_episode_reward_std', np.std(perf), tb_global_step=iteration)

                
            M = np.vstack((M, new_pair))
            M_ind_cpt += 1
            iteration += 1
            print(iteration)
        pd.set_option('display.max_columns', 0)
        optimal_values = df.loc['preference'].values
        suggestion = df.loc['suggestion'].values
        f_posterior = f_prior
        print(optimal_values, suggestion, X, M, f_posterior)        
                
            