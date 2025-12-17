# -*- coding: utf-8 -*-
"""
Created on Wed Sep 11 10:06:31 2024

@author: why
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import gym
import torch
import torch.nn as nn
import torch.optim as optim
from gym import spaces
import numpy as np
import torch.nn.functional as F
from scipy import io
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter1d


def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)


# ===================== DDPG Actor / Critic =====================

class DDPGActor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DDPGActor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.mu_head = nn.Linear(300, action_dim)

        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.mu_head, gain=0.01)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        mu = torch.tanh(self.mu_head(x))  # 输出在 [-1, 1]
        return mu


class DDPGCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DDPGCritic, self).__init__()
        # 输入是 [s, a]
        self.fc1 = nn.Linear(state_dim + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.q_head = nn.Linear(256, 1)

        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.q_head)

    def forward(self, s, a):
        # s: (B, state_dim), a: (B, action_dim)
        x = torch.cat([s, a], dim=-1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        q = self.q_head(x)
        return q


# ===================== DDPG Agent =====================

class DDPGAgent:
    def __init__(self, state_dim, action_dim,
                 lr_actor=1e-4, lr_critic=1e-3,
                 gamma=0.99, tau=0.005):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.actor = DDPGActor(state_dim, action_dim)
        self.critic = DDPGCritic(state_dim, action_dim)
        self.actor_target = DDPGActor(state_dim, action_dim)
        self.critic_target = DDPGCritic(state_dim, action_dim)

        # 初始化 target 参数
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.gamma = gamma
        self.tau = tau

        # 记录损失和梯度范数，方便 plot_training_details 画图
        self.actor_losses = []
        self.critic_losses = []
        self.actor_grad_norms = []
        self.critic_grad_norms = []

    def select_action(self, obs, noise_scale=0.1):
        """
        obs: numpy, shape = (state_dim,)
        返回带噪声的动作（用于与环境交互），以及无噪声 mu（用于画图）
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # (1, state_dim)
        with torch.no_grad():
            mu = self.actor(obs_tensor).cpu().numpy().flatten()
        # 加高斯噪声做探索
        action = mu + noise_scale * np.random.randn(self.action_dim)
        return np.clip(action, -1, 1), mu

    def update(self, replay_buffer, batch_size=256):
        # 样本不足，先不更新
        if replay_buffer.size < batch_size:
            return

        s, a, r, s_, done = replay_buffer.sample(batch_size)

        # --------------- Critic 更新 ---------------
        with torch.no_dgrad():
            pass
        # (上面这句会报错，换成 no_grad)
        # 重新写：

        with torch.no_grad():
            a_next = self.actor_target(s_)
            q_next = self.critic_target(s_, a_next)
            y = r + self.gamma * (1 - done) * q_next

        q = self.critic(s, a)
        critic_loss = F.mse_loss(q, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = self.calculate_grad_norm(self.critic)
        self.critic_grad_norms.append(critic_grad_norm)
        self.critic_losses.append(critic_loss.item())
        self.critic_optimizer.step()

        # --------------- Actor 更新 ---------------
        # Actor 的目标：最大化 Q(s, π(s))，等价于最小化 -Q
        a_pi = self.actor(s)
        actor_loss = -self.critic(s, a_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad_norm = self.calculate_grad_norm(self.actor)
        self.actor_grad_norms.append(actor_grad_norm)
        self.actor_losses.append(actor_loss.item())
        self.actor_optimizer.step()

        # --------------- 软更新 target 网络 ---------------
        self.soft_update(self.actor, self.actor_target)
        self.soft_update(self.critic, self.critic_target)

    def soft_update(self, net, target_net):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(self.tau * param.data +
                                    (1.0 - self.tau) * target_param.data)

    def calculate_grad_norm(self, model):
        grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += param.grad.norm(2).item()
        return grad_norm


# ===================== Replay Buffer for DDPG =====================

class ReplayBufferDDPG:
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = capacity
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((capacity, action_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.s_ = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def store(self, s, a, r, s_, done):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.s_[self.ptr] = s_
        self.done[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        s = torch.tensor(self.s[idx], dtype=torch.float32)
        a = torch.tensor(self.a[idx], dtype=torch.float32)
        r = torch.tensor(self.r[idx], dtype=torch.float32)
        s_ = torch.tensor(self.s_[idx], dtype=torch.float32)
        done = torch.tensor(self.done[idx], dtype=torch.float32)
        return s, a, r, s_, done


# ===================== ABCD 环境 =====================

class ABCDContinuousEnv(gym.Env):
    def __init__(self):
        super(ABCDContinuousEnv, self).__init__()

        model = io.loadmat('ssmodel_vv_discont.mat')
        self.A = model['amat_vv']
        self.B = model['bmat_vv']
        self.C = model['cmat_vv']
        self.D = model['dmat_vv']
        self.delta_t = model['delta_t'][0][0]

        # 定义状态空间和动作空间的维度
        state_dim = 8
        action_dim = 8

        # 定义状态空间为连续空间
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(state_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1,
                                       shape=(action_dim,), dtype=np.float32)

        self.x0 = np.zeros((171, 1))

    def reset(self):
        temp = np.dot(self.A, self.x0)
        output = np.dot(self.C, self.x0)
        output = np.reshape(output, (1, 12))
        return temp, output

    def step(self, temp, action):
        times = 0
        while times < 200:
            next_temp = np.dot(self.A, temp) + np.dot(self.B, action)
            output = np.dot(self.C, temp)
            temp = next_temp
            times += 1
        return temp, output


# ===================== 可视化 / 工具函数 =====================

def plot_training_details(agent, episodes, save_dir=None):
    # Actor和Critic的损失值
    plt.figure(figsize=(10, 5), dpi=200)
    plt.subplot(1, 2, 1)
    plt.plot(agent.actor_losses, label='Actor Loss')
    plt.plot(agent.critic_losses, label='Critic Loss')
    plt.title('Losses over updates')
    plt.xlabel('Updates')
    plt.ylabel('Loss')
    plt.legend()

    # Actor和Critic的梯度范数
    plt.subplot(1, 2, 2)
    plt.plot(agent.actor_grad_norms, label='Actor Gradient Norm')
    plt.plot(agent.critic_grad_norms, label='Critic Gradient Norm')
    plt.title('Gradient Norm over updates')
    plt.xlabel('Updates')
    plt.ylabel('Gradient Norm')
    plt.legend()

    plt.tight_layout()
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'ddpg_loss_grad_episode_{episodes}.png'))
        plt.close()
    else:
        plt.show()


def smooth_data(data, smooth_factor):
    return np.convolve(data, np.ones(smooth_factor) / smooth_factor, mode='same')


def generate_sin_cos_wave(max_steps, transition=100, max_val=300, min_val=-300):
    m = np.random.uniform(0.5, 4)
    n = np.random.uniform(0.5, 4)
    x = np.linspace(0, 2 * np.pi, max_steps - transition)
    sin_wave = np.sin(m * x)
    cos_wave = np.cos(n * x)
    combined_wave = sin_wave + cos_wave
    normalized_wave = (combined_wave - np.min(combined_wave)) / (np.max(combined_wave) - np.min(combined_wave))
    scaled_wave = normalized_wave * (max_val - min_val) + min_val
    full_wave = np.concatenate((np.zeros(transition), scaled_wave))
    return full_wave


def compute_reward(step, output, random_groups):
    # 用输出与目标之间的误差定义奖励
    reward = 0.0
    for index in range(action_dim):
        reward += -abs(output[index][0] - random_groups[index][step])
    if reward > -10 * action_dim:
        reward = reward + 1000
    return reward / 1000.0


# ===================== 训练主程序 =====================

env = ABCDContinuousEnv()
env_evaluate = ABCDContinuousEnv()
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

# DDPG Agent
agent = DDPGAgent(state_dim, action_dim,
                  lr_actor=1e-4, lr_critic=1e-3,
                  gamma=0.99, tau=0.005)

max_episodes = 30000
max_steps = 1000
donegoal = 1000

Target_update = 20       # 生成新目标轨迹的周期
PPO_update = 50          # 这里沿用名字，只是用来控制画 loss 的频率
treward = []

buffer_capacity = 200000
replay_buffer = ReplayBufferDDPG(buffer_capacity, state_dim, action_dim)

episode_data = []

# 保存图像的根目录 —— 已改为 DDPG Shape Control
BASE_DIR = r'/Users/dearlexie/Documents/code/等离子体/RL/DDPG Shape Control/MIMO12'
os.makedirs(BASE_DIR, exist_ok=True)

if action_dim > 6:
    K_gain = [350, 350, 350, 350, 350, 350, 800, 800, 400, 400, 330, 330]
else:
    t = 400
    K_gain = [t, t, t, t, t, t, t, t, t, t, t, t]

for episode in range(max_episodes):

    temp, obs = env.reset()     # temp(171,1) obs(1,12)
    episode_reward = 0.0
    done = False
    step = 0

    plot_output = []
    plot_target = []
    plot_actionNONOISE = []
    for _ in range(action_dim):
        plot_output.append([])
        plot_target.append([])
        plot_actionNONOISE.append([])

    obs = obs[:, :action_dim]   # 取前 action_dim 维

    # 每隔 Target_update 个 episode 重新生成一组目标轨迹
    if episode % Target_update == 0:
        random_groups = [generate_sin_cos_wave(max_steps) for _ in range(action_dim)]

    while step < max_steps:

        # 构造当前 state（归一化）
        state = obs / donegoal   # shape: (1, action_dim) 或 (action_dim,)
        state = np.reshape(state, (action_dim,))

        # DDPG 选择动作：带噪声 action，用于控制；mu 用于画图
        noise_scale = 0.2  # 可以根据 episode 衰减
        action, action_mu = agent.select_action(state, noise_scale=noise_scale)
        act = action.copy()  # 8 维

        # 扩展到 12 维，再加一个 0 变成 13x1
        for k in range(12 - action_dim):
            action = np.append(action, 0.0)
            action_mu = np.append(action_mu, 0.0)

        gain = np.reshape(np.append(action, 0.0), (13, 1))
        gain_withNONOISE = np.reshape(np.append(action_mu, 0.0), (13, 1))

        for xx in range(12):
            gain[xx] = gain[xx] * K_gain[xx]
            gain_withNONOISE[xx] = gain_withNONOISE[xx] * K_gain[xx]

        # 与环境交互
        next_temp, next_obs = env.step(temp, gain)
        next_obs = next_obs[:action_dim]  # 只取前 action_dim 维输出

        # 计算奖励
        reward = compute_reward(step, next_obs, random_groups)
        episode_reward += reward

        # 记录输出和动作用于画图
        load = next_obs.tolist()
        for xx in range(len(load)):
            plot_output[xx].append(temp[xx][0])  # 这里你原来就是用 temp 的前几维画的

        load = gain_withNONOISE.tolist()
        for xx in range(action_dim):
            plot_actionNONOISE[xx].append(load[xx][0])

        # 判断 done 条件
        for j in range(len(next_obs)):
            if abs(next_obs[j][0]) > donegoal:
                done = True
        # 构造 next_state：输出 - 目标，再归一化
        next_obs_error = np.reshape(next_obs.copy(), (action_dim,))
        for index in range(action_dim):
            next_obs_error[index] = next_obs_error[index] - random_groups[index][step]

        next_state = next_obs_error / donegoal

        # 存入 replay buffer
        replay_buffer.store(state, act, reward, next_state, float(done))
        # 每步都尝试更新一次
        agent.update(replay_buffer, batch_size=256)

        # 更新 obs / temp / step
        obs = next_obs_error
        temp = next_temp
        step += 1

        if done:
            break

    treward.append(episode_reward)
    print(f'Episode {episode}, Steps: {step}, Reward: {episode_reward}')
    episode_data.append({'Steps': step, 'Reward': episode_reward})

    # 每隔 PPO_update 个 episode 画一次 loss / 梯度曲线
    if episode % PPO_update == 0:
        plot_training_details(agent, episode,
                              save_dir=os.path.join(BASE_DIR, 'loss_grad'))

    # ===================== 输出轨迹画图 =====================
    color_list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                  '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                  '#bcbd22', '#17becf', 'black', 'red']
    factor = 1
    if episode > 30000:
        factor = 50

    dirs = ''  # 你原来的代码里有这个变量，这里保留

    if episode % 1 == 0:
        Output_smoothed = [smooth_data(xx, factor) for xx in plot_output]
        key = 'MIMOPLOT'
        # key = 'SISOPLOT'
        # option = 'show'
        option = 'save'

        if key == 'MIMOPLOT':
            # 总体 MIMO 图
            plt.figure(dpi=500)
            for xx in range(len(plot_output)):
                plt.plot(Output_smoothed[xx], label='$I_{PF' + str(xx + 1) + '}$ ',
                         color=color_list[xx])
            for xx in range(len(plot_target)):
                plt.plot(random_groups[xx], label='$I_{PF' + str(xx + 1) + '_{Target}}$',
                         color=color_list[xx], alpha=0.8, linewidth=3, linestyle='--')
            plt.legend(fontsize=5)
            plt.xlabel('$Steps$')
            plt.ylabel('$PF coil current [A]$')
            plt.title(f'Episode {episode} Output')
            save_dir = BASE_DIR + dirs
            os.makedirs(save_dir, exist_ok=True)
            if option == 'show':
                plt.show()
            else:
                plt.savefig(os.path.join(save_dir, f'Episode_{episode}.png'))
                plt.close()

            if action_dim > 6:
                # 前半组 PF
                plt.figure(dpi=500)
                for xx in range(0, int(len(plot_output) / 2)):
                    plt.plot(Output_smoothed[xx], label='$I_{PF' + str(xx + 1) + '}$ ',
                             color=color_list[xx])
                for xx in range(0, int(len(plot_target) / 2)):
                    plt.plot(random_groups[xx], label='$I_{PF' + str(xx + 1) + '_{Target}}$',
                             color=color_list[xx], alpha=0.8, linewidth=3, linestyle='--')
                plt.legend(fontsize=5)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title(f'Episode {episode} Output')
                save_dir = BASE_DIR + dirs
                os.makedirs(save_dir, exist_ok=True)
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(os.path.join(
                        save_dir,
                        f'Episode_{episode}_PF_1-{int(len(plot_output)/2)}.png'))
                    plt.close()

                # 后半组 PF
                plt.figure(dpi=500)
                for xx in range(int(len(plot_output) / 2), len(plot_output)):
                    plt.plot(Output_smoothed[xx], label='$I_{PF' + str(xx + 1) + '}$ ',
                             color=color_list[xx])
                for xx in range(int(len(plot_target) / 2), len(plot_target)):
                    plt.plot(random_groups[xx], label='$I_{PF' + str(xx + 1) + '_{Target}}$',
                             color=color_list[xx], alpha=0.8, linewidth=3, linestyle='--')
                plt.legend(fontsize=5)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title(f'Episode {episode} Output')
                save_dir = BASE_DIR + dirs
                os.makedirs(save_dir, exist_ok=True)
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(os.path.join(
                        save_dir,
                        f'Episode_{episode}_PF_{int(len(plot_output)/2)}-{int(len(plot_output))}.png'))
                    plt.close()
        else:
            # SISO / 每个 PF 分开画的逻辑（保持原样）
            plt.figure(dpi=500)
            for xx in range(len(plot_output)):
                plt.plot(Output_smoothed[xx], label='$I_{PF' + str(xx + 1) + '}$ ',
                         color=color_list[xx])
            for xx in range(len(plot_target)):
                plt.plot(random_groups[xx], label='$I_{PF' + str(xx + 1) + '_{Target}}$',
                         color=color_list[xx], alpha=0.8, linewidth=3, linestyle='--')
            plt.legend(fontsize=5)
            plt.xlabel('$Steps$')
            plt.ylabel('$PF coil current [A]$')
            plt.title(f'Episode {episode} Output')
            save_dir = BASE_DIR + dirs
            os.makedirs(save_dir, exist_ok=True)
            if option == 'show':
                plt.show()
            else:
                plt.savefig(os.path.join(save_dir, f'Episode_{episode}.png'))
                plt.close()

            for xx in range(len(plot_output)):
                plt.figure(dpi=500)
                plt.plot(plot_actionNONOISE[xx],
                         label='$Action_{PF' + str(xx + 1) + '}$',
                         color=color_list[xx], alpha=0.4, linewidth=1)
                plt.plot(Output_smoothed[xx], label='$I_{PF' + str(xx + 1) + '}$ ',
                         color=color_list[xx])
                plt.plot(random_groups[xx],
                         label='$I_{PF' + str(xx + 1) + '_{Target}}$',
                         color=color_list[xx], alpha=0.8, linewidth=3, linestyle='--')
                plt.legend(fontsize=8)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title('Episode ' + str(episode) + ' Output $PF_{' + str(xx + 1) + '}$')
                save_dir = BASE_DIR + dirs
                os.makedirs(save_dir, exist_ok=True)
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(os.path.join(
                        save_dir,
                        f'Episode_{episode}_PF_{xx+1}.png'))
                    plt.close()

    if episode == 30000:
        break

# ===================== Reward 曲线 =====================

plt.figure(dpi=300)
treward_smooth = gaussian_filter1d(np.array(treward), sigma=1)
plt.plot(treward_smooth)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
# plt.savefig(os.path.join(BASE_DIR, 'DDPG_reward.jpg'))
plt.show()
