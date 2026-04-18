"""
Dueling DQN & Natural DQN comparison

View more on my tutorial page: https://morvanzhou.github.io/tutorials/

Using:
Tensorflow: 1.0
gymnasium: 0.26.3
"""

import os
import matplotlib
matplotlib.use('Agg')  # 使用无图形界面的后端，避免 Qt
import gymnasium as gym
from RL_brain import DuelingDQN
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


env = gym.make('Pendulum-v1')
env = env.unwrapped
MEMORY_SIZE = 3000
ACTION_SPACE = 25

sess = tf.Session()
with tf.variable_scope('natural'):
    natural_DQN = DuelingDQN(
        n_actions=ACTION_SPACE, n_features=3, memory_size=MEMORY_SIZE,
        e_greedy_increment=0.001, sess=sess, dueling=False)

with tf.variable_scope('dueling'):
    dueling_DQN = DuelingDQN(
        n_actions=ACTION_SPACE, n_features=3, memory_size=MEMORY_SIZE,
        e_greedy_increment=0.001, sess=sess, dueling=True, output_graph=True)

sess.run(tf.global_variables_initializer())


def train(RL):
    acc_r = [0]
    total_steps = 0
    observation, info = env.reset(seed=1)
    while True:
        # if total_steps-MEMORY_SIZE > 9000: env.render()

        action = RL.choose_action(observation)

        f_action = (action-(ACTION_SPACE-1)/2)/((ACTION_SPACE-1)/4)   # [-2 ~ 2] float actions
        observation_, reward, terminated, truncated, info = env.step(np.array([f_action]))
        done = terminated or truncated

        reward /= 10      # normalize to a range of (-1, 0)
        acc_r.append(reward + acc_r[-1])  # accumulated reward

        RL.store_transition(observation, action, reward, observation_)

        if total_steps > MEMORY_SIZE:
            RL.learn()

        if total_steps-MEMORY_SIZE > 15000:
            break

        observation = observation_
        total_steps += 1
    return RL.cost_his, acc_r

c_natural, r_natural = train(natural_DQN)
c_dueling, r_dueling = train(dueling_DQN)

script_dir = os.path.dirname(os.path.abspath(__file__))
fig, axes = plt.subplots(2, 1, figsize=(8, 10))

axes[0].plot(np.array(c_natural), c='r', label='natural')
axes[0].plot(np.array(c_dueling), c='b', label='dueling')
axes[0].legend(loc='best')
axes[0].set_ylabel('cost')
axes[0].set_xlabel('training steps')
axes[0].grid()

axes[1].plot(np.array(r_natural), c='r', label='natural')
axes[1].plot(np.array(r_dueling), c='b', label='dueling')
axes[1].legend(loc='best')
axes[1].set_ylabel('accumulated reward')
axes[1].set_xlabel('training steps')
axes[1].grid()

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'Pendulum_Dueling_DQN.png'))
plt.close()

