import unittest

import exputils as eu
from pbl.reward_model import NeuralModel


class TestNeuralModelDefaultConfig(unittest.TestCase):
    def setUp(self) -> None:
        config = eu.AttrDict(teacher_gamma = 1, train_batch_size = 64)
        self.reward_model = NeuralModel(1, mb_size = 20, config = config)

    def test_config_mb_size(self):
        """
        This function tests that the minibatch size is set to 20
        """
        self.assertEqual(self.reward_model.config.mb_size, 20)

    def test_config_size_segment(self):
        """
        This function tests that the size_segment attribute of the config object is equal to 50
        """
        self.assertEqual(self.reward_model.config.size_segment, 50)

    def test_config_teacher_gamma(self):
        """
        `test_config_teacher_gamma` checks that the `teacher_gamma` parameter of the `config` object of
        the `reward_model` object is equal to 1
        """
        self.assertEqual(self.reward_model.config.teacher_gamma, 1)

    def test_config_n_ensemble(self):
        """
        `test_config_n_ensemble` checks that the `n_ensemble` attribute of the `config` attribute of the
        `reward_model` attribute of the `self` object is equal to 1
        """
        self.assertEqual(self.reward_model.config.n_ensemble, 1)

    def test_train_batch_size(self):
        """
        `test_train_batch_size` checks that the `train_batch_size` parameter of the `reward_model`
        object is equal to 64
        """
        self.assertEqual(self.reward_model.config.train_batch_size, 64)
