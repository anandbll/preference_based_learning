import exputils as eu
import social_gym
import os
from pbl.agent import DiagGaussianActorCNN, DoubleQCriticCNN
from pbl.reward_model import BayesianModel, NeuralModel, GaussianModel
from pbl.agent.sac import SACAgent
from pbl import SacWorkspace, Workspace
from pbl.reward_model.nn_model import MlpNetwork
from pbl.utils import get_dir_name

from social_gym.wrappers import HideFeatureWrapper
# print(social_gym.__dict__)

reward_model_config = eu.AttrDict(
    cls = NeuralModel,
    config = eu.AttrDict(
        mb_size = 100,
        network=eu.AttrDict(
                cls=MlpNetwork,
                n_layers=1,
                bias = False),
        n_ensemble=3
    )
)

config = eu.AttrDict(
            num_train_steps = 1e5,
            device = "cuda",
            seed = 0,
            num_seed_steps = 10e3,
            num_unsup_steps = 0,
            eval_frequency = 50,
            max_feedback = 2800,
            replay_buffer_capacity=1e5,
            agent = eu.AttrDict(
                cls = SACAgent,
                config = eu.AttrDict(
                        actor = eu.AttrDict(
                            cls = DiagGaussianActorCNN,
                            log_std_bounds = [-5, 2]
                            ),
                        critic =  eu.AttrDict(
                            cls = DoubleQCriticCNN)                            
                    ),
            ),
            num_eval_episodes = 5,
            reward_model = reward_model_config,
            wrapper = None,
            reward_function = eu.AttrDict(
                weight_goal = .5,
                weight_collision = .5,
                weight_social = 0,
                weight_approaching = 0,
                weight_velocity = 0                
            ),
)
config.work_dir = os.getcwd() + '/output/' + get_dir_name(reward_function=config.reward_function)
if not os.path.exists(config.work_dir):
    os.makedirs(config.work_dir)
if reward_model_config is None:
    sac_algo = SacWorkspace("SocialNavigation-v0", config = config)
else:
    sac_algo = Workspace("SocialNavigation-v0", config = config)
sac_algo.run()
