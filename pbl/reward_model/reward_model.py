import exputils as eu
import numpy as np
import torch
import torch.nn.functional as F

def extract_segment(numpy_array, len_traj, size_segment):
    segmented_array = []
    for el in numpy_array:
        len_traj = len(el)
        if len_traj < size_segment:
            segmented_array.append(el)
        else:
            time_index = np.random.choice(len_traj-size_segment, size=1, replace=True)
            seg_el = np.take(el, list(range(time_index, time_index+size_segment)))
            segmented_array.append(seg_el)
    return np.array(segmented_array)


class RewardModel:

    @staticmethod
    def default_config():
        dc = eu.AttrDict(
                mb_size = 200, #ToDo: change
                size_segment = 50,
                capacity = 1e5,
                max_size = 1e5,
                teacher_gamma = 0.99,
                teacher_beta = 1,
                teacher_eps_skip = 0,
                teacher_eps_equal = 0
        )
        return dc

    def __init__(self, num_features, max_episodes_steps, config = None, **kwargs):
        self.config = eu.combine_dicts(kwargs, config, self.default_config())
        self.num_features = num_features
        self.max_episodes_steps = max_episodes_steps
        self.buffer_index = 0
        self.buffer_seg1 = np.empty((int(self.config.capacity), self.config.size_segment, self.num_features), dtype=np.float32)
        self.buffer_seg2 = np.empty((int(self.config.capacity), self.config.size_segment, self.num_features), dtype=np.float32)
        self.buffer_label = np.empty((int(self.config.capacity), 1), dtype=np.float32)
        self.buffer_full = False
        self.traj_buffer = []
        self.targets = []


    def get_queries(self):
        """
        returns a batch of segments of from the trajectory buffer
        :return: sa_t_1, sa_t_2, r_t_1, r_t_2
        """
        len_traj, max_len = max(len(el) for el in self.traj_buffer), len(self.traj_buffer)

        if len(self.traj_buffer[-1]) < len_traj: #if last episode is not finished, remove it from the trajectory buffer
            max_len = max_len - 1

        # get train traj
        for i in self.traj_buffer:
            print(len(i), len(i[0]))
        #print(len(self.traj_buffer[:max_len]))
        
        train_inputs = np.array(self.traj_buffer[:max_len])
        train_targets = np.array(self.targets[:max_len])
        #print(train_inputs.shape)
        batch_index_2 = np.random.choice(max_len, size=self.config.mb_size, replace=True)
        sa_t_2 = train_inputs[batch_index_2] # Batch x T x dim of s&a
        r_t_2 = train_targets[batch_index_2] # Batch x T x 1

        batch_index_1 = np.random.choice(max_len, size=self.config.mb_size, replace=True)
        sa_t_1 = train_inputs[batch_index_1] # Batch x T x dim of s&a
        r_t_1 = train_targets[batch_index_1] # Batch x T x 1
        #print(sa_t_1.shape)
        sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1]) # (Batch x T) x dim of s&a
        r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1]) # (Batch x T) x 1
        sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1]) # (Batch x T) x dim of s&a
        r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1]) # (Batch x T) x 1

        if sa_t_1.dtype is object or sa_t_2.dtype is object:
            sa_t_1 = extract_segment(sa_t_1, len_traj, self.config.size_segment)   
            sa_t_2 = extract_segment(sa_t_2, len_traj, self.config.size_segment)                                           
        else:
        # Generate time index
            time_index = np.array([list(range(i*len_traj,
                                            i*len_traj+self.config.size_segment)) for i in range(self.config.mb_size)])
            time_index_2 = time_index + np.random.choice(len_traj-self.config.size_segment, size=self.config.mb_size, replace=True).reshape(-1,1)
            time_index_1 = time_index + np.random.choice(len_traj-self.config.size_segment, size=self.config.mb_size, replace=True).reshape(-1,1)
            sa_t_1 = np.take(sa_t_1, time_index_1, axis=0) # Batch x size_seg x dim of s&a
            r_t_1 = np.take(r_t_1, time_index_1, axis=0) # Batch x size_seg x 1
            sa_t_2 = np.take(sa_t_2, time_index_2, axis=0) # Batch x size_seg x dim of s&a
            r_t_2 = np.take(r_t_2, time_index_2, axis=0) # Batch x size_seg x 1
        
        #print(sa_t_1)
        #print(sa_t_2)
        # print(sa_t_1.shape)
        # print(time_index_1.shape)
        # print(type(sa_t_1))
        # print(sa_t_1.dtype)
        # print(type(time_index_1))

        return sa_t_1, sa_t_2, r_t_1, r_t_2

    def put_queries(self, sa_t_1, sa_t_2, labels):
        """
        If the buffer is not full, then copy the new data into the buffer. If the buffer is full, then
        copy the new data into the buffer, overwriting the oldest data
        
        :param sa_t_1: the first batch of segments
        :param sa_t_2: the second batch of segments
        :param labels: the labels of the samples
        """
        total_sample = sa_t_1.shape[0]
        next_index = self.buffer_index + total_sample
        if next_index >= self.config.capacity:
            self.buffer_full = True
            maximum_index = self.config.capacity - self.buffer_index
            np.copyto(self.buffer_seg1[self.buffer_index:self.config.capacity], sa_t_1[:maximum_index])
            np.copyto(self.buffer_seg2[self.buffer_index:self.config.capacity], sa_t_2[:maximum_index])
            np.copyto(self.buffer_label[self.buffer_index:self.config.capacity], labels[:maximum_index])

            remain = total_sample - (maximum_index)
            if remain > 0:
                np.copyto(self.buffer_seg1[0:remain], sa_t_1[maximum_index:])
                np.copyto(self.buffer_seg2[0:remain], sa_t_2[maximum_index:])
                np.copyto(self.buffer_label[0:remain], labels[maximum_index:])

            self.buffer_index = remain
        else:
            np.copyto(self.buffer_seg1[self.buffer_index:next_index], sa_t_1)
            np.copyto(self.buffer_seg2[self.buffer_index:next_index], sa_t_2)
            np.copyto(self.buffer_label[self.buffer_index:next_index], labels)
            self.buffer_index = next_index

    def get_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2):
        """
        > The function takes in the state-action pairs and rewards from the two agents, and returns the
        state-action pairs and rewards from the two agents that are not skipped, and the labels for the
        state-action pairs
        
        :param sa_t_1: the state-action pairs of the first trajectory
        :param sa_t_2: the second action sequence
        :param r_t_1: the reward of the first action
        :param r_t_2: the reward of the second action
        """

        sum_r_t_1 = np.sum(r_t_1, axis=1)
        sum_r_t_2 = np.sum(r_t_2, axis=1)

        # skip the query
        if self.config.teacher_thres_skip > 0:
            max_r_t = np.maximum(sum_r_t_1, sum_r_t_2)
            max_index = (max_r_t > self.config.teacher_thres_skip).reshape(-1)
            if sum(max_index) == 0:
                return None, None, None, None, []

            sa_t_1 = sa_t_1[max_index]
            sa_t_2 = sa_t_2[max_index]
            r_t_1 = r_t_1[max_index]
            r_t_2 = r_t_2[max_index]
            sum_r_t_1 = np.sum(r_t_1, axis=1)
            sum_r_t_2 = np.sum(r_t_2, axis=1)
            

        # equally preferable ToDo: add support for removeing segment with same reward value
        margin_index = (np.abs(sum_r_t_1 - sum_r_t_2) < self.config.teacher_thres_equal).reshape(-1)

        # perfectly rational
        seg_size = r_t_1.shape[1]
        temp_r_t_1 = r_t_1.copy()
        temp_r_t_2 = r_t_2.copy()
        for index in range(seg_size-1):
            temp_r_t_1[:,:index+1] *= self.config.teacher_gamma
            temp_r_t_2[:,:index+1] *= self.config.teacher_gamma
        sum_r_t_1 = np.sum(temp_r_t_1, axis=1)
        sum_r_t_2 = np.sum(temp_r_t_2, axis=1)

        rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
        if self.config.teacher_beta > 0: # Bradley-Terry rational model
            r_hat = torch.cat([torch.Tensor(sum_r_t_1),
                            torch.Tensor(sum_r_t_2)], axis=-1)
            r_hat = r_hat*self.config.teacher_beta
            ent = F.softmax(r_hat, dim=-1)[:, 1]
            labels = torch.bernoulli(ent).int().numpy().reshape(-1, 1)
        else:
            labels = rational_labels

        # # equally preferable
        # labels[margin_index] = -1

        return sa_t_1, sa_t_2, r_t_1, r_t_2, labels

    def uniform_sampling(self):
        """
        The function `uniform_sampling` gets queries from the trajectory buffer, gets labels for those
        queries, and then puts the queries and labels back into the buffer
        :return: The number of labels that were added to the query set.
        """
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2 =  self.get_queries()

        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)

        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)

        return len(labels)

    def train_reward(self):
        pass

    def change_batch(self, frac):
        pass

    def set_teacher_thres_skip(self, margin):
        self.config.teacher_thres_skip = margin * self.config.teacher_eps_skip

    def set_teacher_thres_equal(self, margin):
        self.config.teacher_thres_equal = margin * self.config.teacher_eps_equal

    def set_batch(self, batch_size):
        self.config.mb_size = int(batch_size)

    @property
    def mb_size(self):
        return self.config.mb_size

    @property
    def teacher_eps_equal(self):
        return self.config.teacher_eps_equal

    @property
    def size_segment(self):
        return self.config.size_segment

    def __call__(self, *inputs, **kwargs):
        pass

    def add_data(self, reward, terminated, truncated, *inputs):
        """
        If the trajectory buffer is empty, add the current state and reward to the buffer. If the
        episode is over, add the current state and reward to the buffer, and if the buffer is full,
        remove the oldest trajectory. If the episode is not over, add the current state and reward to
        the buffer
        
        :param reward: the reward for the current state
        :param done: whether the episode is done
        """
        #print(np.array([*inputs]))
        sa_t = np.array([*inputs])
        # print(sa_t.shape)
        sa_t = sa_t.flatten()
        # print(sa_t.shape)
        r_t = reward

        flat_input = sa_t.reshape(1, len(inputs))
        r_t = np.array(r_t)
        flat_target = r_t.reshape(1, 1)

        init_data = len(self.traj_buffer) == 0
        if init_data:
            self.traj_buffer.append(flat_input)
            self.targets.append(flat_target)
        elif truncated:
            self.traj_buffer[-1] = np.concatenate([self.traj_buffer[-1], flat_input])
            self.targets[-1] = np.concatenate([self.targets[-1], flat_target])
            # FIFO
            if len(self.traj_buffer) > self.config.max_size:
                self.traj_buffer = self.traj_buffer[1:]
                self.targets = self.targets[1:]
            self.traj_buffer.append([])
            self.targets.append([])
        elif terminated:
            self.traj_buffer[-1] = np.concatenate([self.traj_buffer[-1], flat_input])
            self.targets[-1] = np.concatenate([self.targets[-1], flat_target])
            self.traj_buffer[-1] = np.concatenate((self.traj_buffer[-1], 
                                np.zeros((self.max_episodes_steps-len(self.traj_buffer[-1]), self.num_features))
                                ))
            self.targets[-1] =  np.concatenate((self.targets[-1], 
                            np.zeros((self.max_episodes_steps-len(self.targets[-1]),1))
                            ))
            if len(self.traj_buffer) > self.config.max_size:
                self.traj_buffer = self.traj_buffer[1:]
                self.targets = self.targets[1:]
            self.traj_buffer.append([])
            self.targets.append([])                  
        else:
            if len(self.traj_buffer[-1]) == 0:
                self.traj_buffer[-1] = flat_input
                self.targets[-1] = flat_target
            else:
                self.traj_buffer[-1] = np.concatenate([self.traj_buffer[-1], flat_input])
                self.targets[-1] = np.concatenate([self.targets[-1], flat_target])


    def save(self, directory, step):
        pass
