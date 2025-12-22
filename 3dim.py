# -*- coding: utf-8 -*-
"""
Created on Wed Sep 11 10:06:31 2024

@author: why
"""

import random
import gym
import torch
import torch.nn as nn
import torch.optim as optim
from gym import spaces
import numpy as np
import torch.nn.functional as F
from scipy import io
import matplotlib.pyplot as plt
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'


save_dir = r'./PPO_FIGS3'
os.makedirs(save_dir, exist_ok=True)


ACT_SCALE = 200   # 原来是 400，先降下来避免100% done
OBS_SCALE = 1000  # 先不动，你的 log 显示这个尺度是合理的


STD_MIN = 0.05
STD_MAX = 0.3


def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)
 
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.mu_head = nn.Linear(128, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * np.log(0.3))  # std≈0.3，比std=1温和很多
        #self.log_std = nn.Parameter(torch.ones(action_dim) * -0.9163)


        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.mu_head, gain=0.01)
 
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        mu = torch.tanh(self.mu_head(x))  # 输出均值在[-1, 1]之间

        # 限制 std，避免 std 爆炸导致动作被 clamp 到 ±1，从而 sat_frac 越来越大
        log_std = torch.clamp(self.log_std, min=np.log(STD_MIN), max=np.log(STD_MAX))
        std = torch.exp(log_std)

        return mu, std
 
    def get_dist(self, s):
        mean,std = self.forward(s)
        # log_std = self.log_std.expand_as(mean)  # To make 'log_std' have the same dimension as 'mean'
        # std = torch.exp(log_std)  # The reason we train the 'log_std' is to ensure std=exp(log_std)>0
        dist = torch.distributions.Normal(mean, std)  # Get the Gaussian distribution
        return dist
 
# 定义Critic网络
class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)
        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.fc3)
 
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        value = self.fc3(x)
        return value
 
class RunningMeanStd:
    # Dynamically calculate mean and std
    def __init__(self, shape):  # shape:the dimension of input data
        self.n = 0
        self.mean = np.zeros(shape)
        self.S = np.zeros(shape)
        self.std = np.sqrt(self.S)
 
    def update(self, x):#动态更新平均值和标准差可以用到在线算法（online algorithm），其中最常见的方法是Welford的算法
        x = np.array(x)
        self.n += 1
        if self.n == 1:
            self.mean = x
            self.std = x
        else:
            old_mean = self.mean.copy()
            self.mean = old_mean + (x - old_mean) / self.n
            self.S = self.S + (x - old_mean) * (x - self.mean)
            self.std = np.sqrt(self.S / self.n)
 
 
class Normalization:
    def __init__(self, shape):
        self.running_ms = RunningMeanStd(shape=shape)
 
    def __call__(self, x, update=True):
        # Whether to update the mean and std,during the evaluating,update=False
        if update:
            self.running_ms.update(x)
        x = (x - self.running_ms.mean) / (self.running_ms.std + 1e-8)
        return x
 
# PPO Agent
class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=5e-4, gamma=0.98, clip_epsilon=0.2):
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        
        l2_lambda = 1e-4 
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr, weight_decay=l2_lambda)  # L2正则化
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr, weight_decay=l2_lambda)  # L2正则化
        self.lr= lr
        
        self.gamma = gamma
        self.K_epochs = 10
        self.clip_epsilon = clip_epsilon
        self.epsilon = clip_epsilon

        # 先关掉熵项，防止 std 被不断推大（你之前 std_mean 同步上升就是这里的典型结果）
        self.entropy_coef = 0.0
        
        # 用于存储梯度和损失信息
        self.actor_losses = []
        self.critic_losses = []
        self.actor_grad_norms = []
        self.critic_grad_norms = []
        
    def decay_noise(self, episode, total_episodes=1000, min_std_factor=0.01):
        # 计算衰减系数，指数衰减
        decay_rate = (min_std_factor) ** (episode / total_episodes)
        with torch.no_grad():
            self.actor.log_std *= decay_rate

    def select_action(self, obs, deterministic=False):
        obs = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            mu, std = self.actor(obs)
        dist = torch.distributions.Normal(mu, std)
        if deterministic:
            action = mu
        else:
            action = dist.sample()
        action = torch.clamp(action, -1, 1)  # 限制动作在[-1, 1]之间
        #action = torch.clamp(mu, -1, 1)  # 直接使用均值而非采样  
        return action.cpu().numpy().flatten(), dist.log_prob(action).sum(axis=-1).item()
    
    def update(self, replay_buffer, ep):
        s, a, a_logprob, r, s_, done = replay_buffer.numpy_to_tensor()
        adv = []
        gae = 0
        with torch.no_grad():
            vs = self.critic(s)
            vs_ = self.critic(s_)
            deltas = r + self.gamma * (1.0 - done) * vs_ - vs
            for delta, d in zip(reversed(deltas.flatten().numpy()), reversed(done.flatten().numpy())):
                gae = delta + self.gamma * 0.95 * gae * (1.0 - d)
                adv.insert(0, gae)
            adv = torch.tensor(adv, dtype=torch.float).view(-1, 1)
            v_target = adv + vs
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 注意这里的修改
    
        for _ in range(self.K_epochs):
            mu, std = self.actor(s)
            dist = torch.distributions.Normal(mu, std)
            new_log_probs = dist.log_prob(a).sum(dim=-1, keepdim=True)
            
            ratio = torch.exp(new_log_probs - a_logprob)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * adv
            
            dist_entropy = dist.entropy().sum(1, keepdim=True)
            actor_loss = -torch.min(surr1, surr2) - self.entropy_coef * dist_entropy
            
            # Actor梯度更新并记录梯度范数
            self.actor_optimizer.zero_grad()
            actor_loss.mean().backward()
     
            actor_grad_norm = self.calculate_grad_norm(self.actor)
            self.actor_grad_norms.append(actor_grad_norm)
            self.actor_losses.append(actor_loss.mean().item())
            self.actor_optimizer.step()

            # 再保险一次：把参数本身 clamp 回去（防止参数漂移）
            with torch.no_grad():
                self.actor.log_std.clamp_(min=np.log(STD_MIN), max=np.log(STD_MAX))
    
            # Critic损失
            critic_loss = F.mse_loss(v_target, self.critic(s)).mean()
    
            # Critic梯度更新并记录梯度范数
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm = self.calculate_grad_norm(self.critic)
            self.critic_grad_norms.append(critic_grad_norm)
            self.critic_losses.append(critic_loss.item())
            self.critic_optimizer.step()
        
        #self.decay_noise(ep)  # 先关掉噪声衰减，避免探索被过早关死

    
    def calculate_grad_norm(self, model):
        grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += param.grad.norm(2).item()
        return grad_norm
 
 
class ReplayBuffer:
    def __init__(self, batch_size,state_dim,action_dim):
        self.s = np.zeros((batch_size, state_dim))
        self.a = np.zeros((batch_size, action_dim))
        self.a_logprob = np.zeros((batch_size, 1))
        self.r = np.zeros((batch_size, 1))
        self.s_ = np.zeros((batch_size, state_dim))
        self.done = np.zeros((batch_size, 1))
        self.count = 0
 
    def store(self, s, a, a_logprob, r, s_, done):
        self.s[self.count] = s
        self.a[self.count] = a
        self.a_logprob[self.count][0] = a_logprob
        self.r[self.count] = r
        self.s_[self.count] = s_
        self.done[self.count] = done
        self.count += 1
 
    def numpy_to_tensor(self):
        s = torch.tensor(self.s, dtype=torch.float)
        a = torch.tensor(self.a, dtype=torch.float)
        a_logprob = torch.tensor(self.a_logprob, dtype=torch.float)
        r = torch.tensor(self.r, dtype=torch.float)
        s_ = torch.tensor(self.s_, dtype=torch.float)
        done = torch.tensor(self.done, dtype=torch.float)
        return s, a, a_logprob, r, s_, done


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
        state_dim = 3
        action_dim = 3
        
        # 定义状态空间为连续空间
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(action_dim,), dtype=np.float32)

        # 初始状态
        #self.state = np.zeros(state_dim)
        self.x0 = np.zeros((171,1))
    
    def reset(self):
        # 重置状态
        #self.state = np.random.randn(self.observation_space.shape[0])
        temp = np.dot(self.A, self.x0)
        output = np.dot(self.C, self.x0)
        output = np.reshape(output,(1,12))
        return temp,output
    
    def step(self,temp, action):
        # 动作与ABCD矩阵进行运算，更新状态
        times = 0
        while times < 200:
        # 更新状态
            next_temp = np.dot(self.A, temp) + np.dot(self.B, action)
            output = np.dot(self.C, temp)
            temp = next_temp
            times += 1

        return temp,output
    
    
def plot_training_details(agent, episodes):
    # 绘制Actor和Critic的损失值
    plt.figure(figsize=(10, 5),dpi = 400)
    plt.subplot(1, 2, 1)
    plt.plot(agent.actor_losses, label='Actor Loss')
    plt.plot(agent.critic_losses, label='Critic Loss')
    plt.title('Losses over episodes')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    # 绘制Actor和Critic的梯度范数
    plt.subplot(1, 2, 2)
    plt.plot(agent.actor_grad_norms, label='Actor Gradient Norm')
    plt.plot(agent.critic_grad_norms, label='Critic Gradient Norm')
    plt.title('Gradient Norm over episodes')
    plt.xlabel('Steps')
    plt.ylabel('Gradient Norm')
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f'training_details_episode_{episodes}.png'))
    plt.close()      



def compute_reward(k,output,random_groups):  
    reward = 0
    for index in range(3):
        if k < random_groups[index][0] * 100:
            reward += -abs(output[index][0])
        else:
            reward += -abs(output[index][0] - random_groups[index][1]*100)
    if reward > -10:
        reward = reward + 1000
    return reward/1000


def plot_compare(sampled_out, det_out, target, episode):
    # 两张图放同一个 figure：左边 sampled，右边 deterministic
    plt.figure(figsize=(12, 4), dpi=300)

    # sampled subplot
    plt.subplot(1, 2, 1)
    plt.plot(sampled_out[0],label = '$I_{PF0}$',color = '#1f77b4')
    plt.plot(sampled_out[1],label = '$I_{PF1}$',color = '#ff7f0e')
    plt.plot(sampled_out[2],label = '$I_{PF2}$',color = '#2ca02c')
    plt.plot(target[0],label = '$I_{PF0_{Taregt}}$',color = '#1f77b4',alpha = 0.7,linewidth=2,linestyle='--')
    plt.plot(target[1],label = '$I_{PF1_{Taregt}}$',color = '#ff7f0e',alpha = 0.7,linewidth=2,linestyle='--')
    plt.plot(target[2],label = '$I_{PF2_{Taregt}}$',color = '#2ca02c',alpha = 0.7,linewidth=2,linestyle='--')
    plt.xlabel('$Steps$')
    plt.ylabel('$PF coil current [A]$')
    plt.title(f'Episode {episode} Output (sampled)')
    plt.legend(fontsize=7)

    # deterministic subplot
    plt.subplot(1, 2, 2)
    plt.plot(det_out[0],label = '$I_{PF0}$',color = '#1f77b4')
    plt.plot(det_out[1],label = '$I_{PF1}$',color = '#ff7f0e')
    plt.plot(det_out[2],label = '$I_{PF2}$',color = '#2ca02c')
    plt.plot(target[0],label = '$I_{PF0_{Taregt}}$',color = '#1f77b4',alpha = 0.7,linewidth=2,linestyle='--')
    plt.plot(target[1],label = '$I_{PF1_{Taregt}}$',color = '#ff7f0e',alpha = 0.7,linewidth=2,linestyle='--')
    plt.plot(target[2],label = '$I_{PF2_{Taregt}}$',color = '#2ca02c',alpha = 0.7,linewidth=2,linestyle='--')
    plt.xlabel('$Steps$')
    plt.ylabel('$PF coil current [A]$')
    plt.title(f'Episode {episode} Output (deterministic)')
    plt.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'episode_{episode}_compare.png'))
    plt.close()


# 创建环境实例
env = ABCDContinuousEnv()
env_evaluate = ABCDContinuousEnv()


state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
 
agent = PPOAgent(state_dim, action_dim)
 
max_episodes = 3000
#max_steps = 999
batch_size = 1000  
buffer = 1000
#buffer = 10000

state_norm = Normalization(shape=state_dim)  # Trick 2:state normalization
replay_buffer = ReplayBuffer(buffer,state_dim,action_dim)


treward = []
done_history = []
for episode in range(max_episodes):
    temp,obs = env.reset()     #temp(171,1) obs(1,12)
    episode_reward = 0
    done = False
    step = 0
    plot_output = [[],[],[]]
    plot_target = [[],[],[]]
    obs = obs[:, :3] 
    obs = np.reshape(obs, (3,))
    update_freq = 20
    if episode % update_freq == 0:
        random_groups = []
        for _ in range(3):
            first_part = random.choice([1, 2, 3, 4, 5, 6, 7, 8])
            second_part = random.choice([0.5, 1, 1.5, 2, 2.5, 3, 3.5])
            random_groups.append((first_part, second_part))
        #steps_num = random.randint(1, 8) 
        #goal = random.randint(1, 3) 

    err_abs_norm_sum = 0.0
    err_abs_norm_max = 0.0
    sat_sum = 0.0
    sat_count = 0
        
    while step < 1000:
         
        step += 1
        #obs = state_norm(obs)

        obs = obs / OBS_SCALE
        
        err_abs_norm_sum += float(np.mean(np.abs(obs)))
        err_abs_norm_max = max(err_abs_norm_max, float(np.max(np.abs(obs))))
        
        action, log_prob = agent.select_action(obs)   # 训练：仍然采样（deterministic=False）

        sat_sum += float(np.mean(np.abs(action) > 0.95))
        sat_count += 1
        
        #if step ==  1:
        #    prev_action = 0
        #alpha = 0.9
        #action = alpha * action + (1 - alpha) * prev_action
        #prev_action = action 
        
        act = action
        for k in range(9):
            action  =  np.append(action,0)
        gain = np.reshape(np.append(action,0),(13,1))*ACT_SCALE
        next_temp, next_obs = env.step(temp,gain)
        #next_obs_norm = state_norm(next_obs)
        
        next_obs = next_obs[:3]
        reward = 0
        reward = compute_reward(step,next_obs,random_groups)
        episode_reward += reward
        
        load = next_obs.tolist()
        for xx in range(len(load)):
            plot_output[xx].append(next_obs[xx][0])
        
        for j in range(len(next_obs)):
            if abs(next_obs[j][0]) > 1000:
                done =True
        
        #此前obs做过分段归一化，目标为0则÷1000，非0则÷goal*100(废弃！)
        #此前obs做过归一化，直接÷1000
        #next_obs为输出值，没有归一化
        BUFFER_obs = np.reshape(obs.copy(), (3,))
        BUFFER_action = np.reshape(act.copy(), (3,))
        BUFFER_next_obs = np.reshape(next_obs.copy(), (3,))
        
        for index in range(3):
            if step > random_groups[index][0] * 100:
                BUFFER_next_obs[index] = (BUFFER_next_obs[index] - random_groups[index][1]*100)/OBS_SCALE
            if step < random_groups[index][0] * 100:
                BUFFER_next_obs[index] = (BUFFER_next_obs[index])/OBS_SCALE
        
        replay_buffer.store(BUFFER_obs, BUFFER_action, log_prob, reward, BUFFER_next_obs, done)
        if replay_buffer.count == buffer:
            agent.update(replay_buffer,episode)
            replay_buffer.count = 0

        if done:
            break
 
        obs = np.reshape(next_obs, (3,))
        #if k > steps_num * 100:
        #    obs = obs - goal*100

        for index in range(3):
            if step > random_groups[index][0] * 100:
                obs[index] = obs[index] - random_groups[index][1]*100
                
        temp = next_temp
        
    treward.append(episode_reward)
    done_history.append(1 if done else 0)
    recent = done_history[-100:]
    done_rate = sum(recent) / max(1, len(recent))

    mean_abs_err_norm = err_abs_norm_sum / max(1, sat_count)
    sat_frac = sat_sum / max(1, sat_count)
    with torch.no_grad():
        # 用 clamp 后的范围打印，保证和实际 forward 一致
        log_std_now = torch.clamp(agent.actor.log_std, min=np.log(STD_MIN), max=np.log(STD_MAX))
        std_mean = float(torch.exp(log_std_now).mean().item())

    if episode % 1 == 0:
        print(f'Episode {episode}, {step},Reward: {episode_reward}, mean_abs_err_norm={mean_abs_err_norm:.3f}, max_abs_err_norm={err_abs_norm_max:.3f}, sat_frac={sat_frac:.3f}, std_mean={std_mean:.3f}, done_rate(100)={done_rate:.2f}')
    if episode % update_freq == 0:
        #print(f'Episode {episode}, Reward: {episode_reward}')
        plot_training_details(agent, episode)   


    # ----------------------- 评估/画图：deterministic rollout（不训练、不存buffer） -----------------------
    temp_eval, obs_eval = env_evaluate.reset()     #temp(171,1) obs(1,12)
    done_eval = False
    step_eval = 0
    plot_output_eval = [[],[],[]]
    obs_eval = obs_eval[:, :3]
    obs_eval = np.reshape(obs_eval, (3,))

    while step_eval < 1000:

        step_eval += 1

        obs_eval = obs_eval / OBS_SCALE

        action_eval, _ = agent.select_action(obs_eval, deterministic=True)   # 画图：用mu（无采样）

        for k in range(9):
            action_eval  =  np.append(action_eval,0)
        gain_eval = np.reshape(np.append(action_eval,0),(13,1))*ACT_SCALE

        next_temp_eval, next_obs_eval = env_evaluate.step(temp_eval,gain_eval)

        next_obs_eval = next_obs_eval[:3]

        load_eval = next_obs_eval.tolist()
        for xx in range(len(load_eval)):
            plot_output_eval[xx].append(next_obs_eval[xx][0])

        for j in range(len(next_obs_eval)):
            if abs(next_obs_eval[j][0]) > 1000:
                done_eval = True

        if done_eval:
            break

        obs_eval = np.reshape(next_obs_eval, (3,))

        for index in range(3):
            if step_eval > random_groups[index][0] * 100:
                obs_eval[index] = obs_eval[index] - random_groups[index][1]*100

        temp_eval = next_temp_eval
    # ----------------------- 评估/画图：deterministic rollout（结束） -----------------------


    plot_target = [[],[],[]]
    for index in range(3):
        zeros = [0] * random_groups[index][0] * 100
        goal = [random_groups[index][1]*100] * (10 - random_groups[index][0]) * 100
        plot_target[index].extend(zeros+goal)

    # 两张图放一张里对比（sampled vs deterministic）
    plot_compare(plot_output, plot_output_eval, plot_target, episode)
    
    if episode == 5000:
        break

 
plt.figure(dpi = 300)
plt.plot(treward)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.savefig(os.path.join(save_dir, 'PPO.jpg'))
plt.close()
