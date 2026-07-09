import exputils as eu
import numpy as np
import torch
import torch.nn as nn
import exputils.data.logging as log

from .reward_model import RewardModel


# It's a class that creates a neural network with a given number of layers, each with a given
# activation function and hidden size
class MlpNetwork(nn.Module):
    def __init__(self, in_size, out_size=1, n_layers=3, hidden_size=128, hidden_activation=nn.LeakyReLU, output_activation=None, bias = True):
        super(MlpNetwork, self).__init__()
        self.fcs = nn.ModuleList()
        if not isinstance(hidden_size, list):
            hidden_size = [hidden_size] * n_layers
        if not isinstance(hidden_activation, list):
            hidden_activation = [hidden_activation()] * n_layers
        for i in range(n_layers):
            self.fcs.append(nn.Linear(in_size, hidden_size[i]))
            self.fcs.append(hidden_activation[i])
            in_size = hidden_size[i]
        self.fcs.append(nn.Linear(in_size, out_size, bias = bias))
        if output_activation:
            self.fcs.append(output_activation())

    def forward(self, inputs):
        output = inputs
        for element in self.fcs:
            output = element(output)
        return output


# It implements a neural network that takes in a state and outputs a reward
class NeuralModel(RewardModel):

    @staticmethod
    def default_config():
        parent_config = RewardModel.default_config()
        default_config = eu.AttrDict(
            n_ensemble=1,
            network=eu.AttrDict(
                cls=MlpNetwork,
                n_layers=0,
                bias = False),

            optimizer=eu.AttrDict(
                cls=torch.optim.Adam,
                lr=3e-4
            ),

            loss=eu.AttrDict(
                cls=torch.nn.CrossEntropyLoss
            ),
            train_batch_size=128,
        )
        default_config = eu.combine_dicts(default_config, parent_config)
        return default_config

    def __init__(self, num_features, max_episodes_steps, config=None, **kwargs):
        super(NeuralModel, self).__init__(
            num_features, max_episodes_steps, config=config, **kwargs)
        self.loss = eu.misc.create_object_from_config(self.config.loss)
        self.ensemble_network = []
        self.paramlst = []
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        for _ in range(self.config.n_ensemble):
            model = eu.misc.create_object_from_config(
                self.config.network, num_features).to(self.device)
            self.ensemble_network.append(model)
            self.paramlst.extend(model.parameters())
        self.optimizer = eu.misc.create_object_from_config(
            self.config.optimizer, self.paramlst)

    def train_reward(self):
        """
        It trains the ensemble of models on the data in the replay buffer
        :return: The accuracy of the ensemble.
        """
        ensemble_losses = [[] for _ in range(self.config.n_ensemble)]
        ensemble_acc = np.array([0 for _ in range(self.config.n_ensemble)])

        max_len = self.config.capacity if self.buffer_full else self.buffer_index
        total_batch_index = []
        for _ in range(self.config.n_ensemble):
            total_batch_index.append(np.random.permutation(max_len))

        num_epochs = int(np.ceil(max_len/self.config.train_batch_size))
        total = 0

        for epoch in range(num_epochs):
            self.optimizer.zero_grad()
            loss = 0.0

            last_index = (epoch+1)*self.config.train_batch_size
            if last_index > max_len:
                last_index = max_len

            for member in range(self.config.n_ensemble):

                # get random batch
                idxs = total_batch_index[member][epoch *
                                                self.config.train_batch_size:last_index]
                sa_t_1 = self.buffer_seg1[idxs]
                sa_t_2 = self.buffer_seg2[idxs]
                labels = self.buffer_label[idxs]
                labels = torch.from_numpy(
                    labels.flatten()).long().to(self.device)

                if member == 0:
                    total += labels.size(0)

                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

                # compute loss
                curr_loss = self.loss(r_hat, labels)
                loss += curr_loss
                ensemble_losses[member].append(curr_loss.item())

                # compute acc
                _, predicted = torch.max(r_hat.data, 1)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct

            loss.backward()
            self.optimizer.step()

        ensemble_acc = ensemble_acc / total
        # log.add_scalar('reward/ensemble_acc', np.mean(ensemble_acc), tb_global_step=total)
        # if self.config.network.n_layers == 0:
        #     for j in range(self.config.n_ensemble):
        #         weights = next(self.ensemble_network[j].parameters())
        #         weights = weights.detach().cpu().numpy()
        #         for i in range((weights.shape[1])):
        #             log.add_scalar(f'reward/network_{j}_weights_{i}', weights[0][i], tb_global_step=total)
        return ensemble_acc

    def __call__(self, *inputs, **kwargs):
        """
        For each member of the ensemble, we compute the reward from this members, and then we average the reward
        across all the members of the ensemble
        :return: The mean of the r_hats for each member of the ensemble.
        """
        assert len(inputs) == 1
        args  = inputs[0]
        r_hats = []
        for member in range(self.config.n_ensemble):
            r_hats.append(self.r_hat_member(
                args, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)
        return np.mean(r_hats)

    def r_hat_member(self, features, member=0):
        """
        The function takes in a set of features and a member number and returns the output of the ensemble
        network for that member

        :param features: the features of the state
        :param member: the index of the ensemble member to use, defaults to 0 (optional)
        :return: The output of the network.
        """
        # the network parameterizes r hat in eqn 1 from the paper
        
        return self.ensemble_network[member](torch.from_numpy(features).float().to(self.device))

    def save(self, directory, step):
        """
        It saves the state of the neural network to a file

        :param directory: the directory where the model will be saved
        :param step: the current step of training
        """
        for member in range(self.config.n_ensemble):
            torch.save(
                self.ensemble_network[member].state_dict(
                ), f'{directory}/reward_model_{step}_{member}.pt'
            )