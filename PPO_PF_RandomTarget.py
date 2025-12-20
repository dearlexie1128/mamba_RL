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

# ===================== 新增：全局归一化配置（核心修改点1） =====================
NORM_CONFIG = {
    "action": {
        "orig_min": -1,       # 动作空间原始范围（gym定义的[-1,1]）
        "orig_max": 1,
        "target_min": -300,   # 动作映射到PF线圈电流的目标范围（和random_groups一致）
        "target_max": 300
    },
    "error": {
        "scale": 1000,        # 误差归一化的缩放系数（替代原donegoal）
        "clip": 10            # 误差裁剪阈值（避免极端值）
    },
    "state": {
        "scale": 1000         # 状态（obs）归一化系数
    }
}

# ===================== 新增：归一化/反归一化工具函数（核心修改点2） =====================
def normalize(x, orig_min, orig_max, target_min=-1, target_max=1):
    """将x从[orig_min, orig_max]归一化到[target_min, target_max]"""
    x = np.clip(x, orig_min, orig_max)  # 防止越界
    return (x - orig_min) / (orig_max - orig_min) * (target_max - target_min) + target_min

def denormalize(x, orig_min=-1, orig_max=1, target_min=None, target_max=None):
    """将归一化的x（[-1,1]）反归一化到[target_min, target_max]"""
    target_min = target_min or NORM_CONFIG["action"]["target_min"]
    target_max = target_max or NORM_CONFIG["action"]["target_max"]
    x = np.clip(x, orig_min, orig_max)
    return (x - orig_min) / (orig_max - orig_min) * (target_max - target_min) + target_min

#对线性层做 正交初始化，有利于训练稳定性。
def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)
 
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 400)
        self.fc2 = nn.Linear(400,300)
        self.mu_head = nn.Linear(300, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # 使用nn.Parameter定义log_std
        #self.log_std = nn.Parameter(torch.ones(action_dim) * -0.9163)


        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.mu_head, gain=0.01)
 
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        mu = torch.tanh(self.mu_head(x))  # 输出均值在[-1, 1]之间
        std = torch.exp(self.log_std)
        return mu, std
    #采样分布
    def get_dist(self, s):
        mean,std = self.forward(s)
        # log_std = self.log_std.expand_as(mean)  # To make 'log_std' have the same dimension as 'mean'
        # std = torch.exp(log_std)  # The reason we train the 'log_std' is to ensure std=exp(log_std)>0
        dist = torch.distributions.Normal(mean, std)  # Get the Gaussian distribution
        return dist
 
# 定义Critic网络，输入：状态 s 输出：状态价值 V(s)（标量）
class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)
        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.fc3)
    
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        value = self.fc3(x)
        return value
 
# PPO Agent
class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=1e-4, gamma=0.99, clip_epsilon=0.2): ##clip_epsilon，新旧策略之间允许的“偏离程度”
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        
        l2_lambda = 1e-4 
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr, weight_decay=l2_lambda)  # L2正则化
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr, weight_decay=l2_lambda)  # L2正则化
        self.lr= lr
        
        self.gamma = gamma
        self.K_epochs = 20
        self.clip_epsilon = clip_epsilon
        self.epsilon = clip_epsilon
        self.entropy_coef = 0.02
        
        # 用于存储梯度和损失信息
        self.actor_losses = []
        self.critic_losses = []
        self.actor_grad_norms = []
        self.critic_grad_norms = []
        
    def decay_noise(self, episode, total_episodes=5000, min_std_factor=0):
        # 计算衰减系数，指数衰减
        decay_rate = (min_std_factor) ** (episode / total_episodes)
        with torch.no_grad():
            self.actor.log_std *= decay_rate

    def select_action(self, obs,episode):
        obs = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            mu, std = self.actor(obs)
        dist = torch.distributions.Normal(mu, std)
        action = dist.sample()
        action = torch.clamp(action, -1, 1)  # 限制动作在[-1, 1]之间
        action_withNONOISE = torch.clamp(mu, -1, 1)  # 直接使用均值而非采样 
        
        if episode > 2000:
            action = action_withNONOISE
              
        return action.cpu().numpy().flatten(), dist.log_prob(action).sum(axis=-1).item(),action_withNONOISE.cpu().numpy().flatten()
    
    def update(self, replay_buffer, ep):
        s, a, a_logprob, r, s_, done = replay_buffer.numpy_to_tensor()
        adv = []
        gae = 0
        with torch.no_grad():
            vs = self.critic(s)
            vs_ = self.critic(s_)
            deltas = r + self.gamma * (1.0) * vs_ - vs
            for delta, d in zip(reversed(deltas.flatten().numpy()), reversed(done.flatten().numpy())):
                gae = delta + self.gamma * 0.95 * gae * (1.0 - d)
                adv.insert(0, gae)
            adv = torch.tensor(adv, dtype=torch.float).view(-1, 1)
            v_target = adv + vs
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 注意这里的修改
    
        for _ in range(self.K_epochs):
            mu, std = self.actor(s)
            dist = torch.distributions.Normal(mu, std)
            new_log_probs = dist.log_prob(a).sum(axis=-1, keepdim=True)
            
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
    
            # Critic损失
            critic_loss = F.mse_loss(v_target, self.critic(s)).mean()
    
            # Critic梯度更新并记录梯度范数
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm = self.calculate_grad_norm(self.critic)
            self.critic_grad_norms.append(critic_grad_norm)
            self.critic_losses.append(critic_loss.item())
            self.critic_optimizer.step()
        
        #self.decay_noise(ep)  # 在更新时衰减噪声

    
    def calculate_grad_norm(self, model):
        grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += param.grad.norm(2).item()
        return grad_norm
 
class ReplayBuffer: #存储轨迹？？
    def __init__(self, batch_size,state_dim,action_dim):
        self.s = np.zeros((batch_size, state_dim))
        self.a = np.zeros((batch_size, action_dim))
        #self.a_logprob = np.zeros((batch_size, action_dim))
        self.a_logprob = np.zeros((batch_size, 1))
        self.r = np.zeros((batch_size, 1))
        self.s_ = np.zeros((batch_size, state_dim))
        self.done = np.zeros((batch_size, 1))
        self.count = 0
 
    def store(self, s, a, a_logprob, r, s_, done):
        self.s[self.count] = s
        self.a[self.count] = a
        self.a_logprob[self.count] = a_logprob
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
        state_dim = 8
        action_dim = 8
        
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
    
    
def plot_training_details(agent, episode, save_dir=r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/LOSS_PLOT'):
    # Actor和Critic的损失值
    plt.figure(figsize=(10, 5), dpi=200)
    plt.subplot(1, 2, 1)
    plt.plot(agent.actor_losses, label='Actor Loss')
    plt.plot(agent.critic_losses, label='Critic Loss')
    plt.title('Losses over episodes')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()

    # Actor和Critic的梯度范数
    plt.subplot(1, 2, 2)
    plt.plot(agent.actor_grad_norms, label='Actor Gradient Norm')
    plt.plot(agent.critic_grad_norms, label='Critic Gradient Norm')
    plt.title('Gradient Norm over episodes')
    plt.xlabel('Steps')
    plt.ylabel('Gradient Norm')
    plt.legend()

    plt.tight_layout()

    # ——关键部分：保存图片——
    os.makedirs(save_dir, exist_ok=True)  # 没有这个文件夹就自动创建
    save_path = os.path.join(save_dir, f'training_details_episode_{episode}.png')
    plt.savefig(save_path)
    plt.close()   # 关掉图，防止内存/句柄越堆越多

def smooth_data(data, smooth_factor):
    return np.convolve(data, np.ones(smooth_factor) / smooth_factor, mode='same')

#生成目标轨迹，为每个 PF 线圈生成一条“前 transition 步为 0，后面为随机频率的 sin+cos”目标曲线。幅值缩放到 [min_val, max_val]，这里是 [-300, 300]。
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

# ===================== 修改：统一误差归一化的奖励计算（核心修改点3） =====================
def compute_reward(step, output, random_groups):  
    """
    统一误差归一化的奖励计算
    :param step: 当前步数
    :param output: 实际输出（PF电流）
    :param random_groups: 目标轨迹
    """
    action_dim = len(random_groups)
    reward = 0.0
    
    # 1. 遍历每个维度，计算归一化后的误差
    for index in range(action_dim):
        # 取出当前维度的实际值和目标值
        actual = output[index][0] if isinstance(output[index], (list, np.ndarray)) else output[index]
        target = random_groups[index][step]
        
        # 2. 计算原始误差 → 归一化（和全局配置对齐）→ 裁剪极端值
        raw_error = actual - target
        norm_error = raw_error / NORM_CONFIG["error"]["scale"]
        norm_error = np.clip(norm_error, -NORM_CONFIG["error"]["clip"], NORM_CONFIG["error"]["clip"])
        
        # 3. 累加负的绝对误差（误差越小，奖励越高）
        reward += -np.abs(norm_error)
    
    # 4. 达标奖励（归一化后的条件，避免原硬编码的-10*action_dim）
    norm_threshold = -10 * action_dim / NORM_CONFIG["error"]["scale"]  # 对齐归一化尺度
    if reward > norm_threshold:
        reward += 1000 / NORM_CONFIG["error"]["scale"]  # 达标奖励也归一化
    
    return reward  # 无需再÷1000，因为误差已归一化

env = ABCDContinuousEnv()
env_evaluate = ABCDContinuousEnv()
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
agent = PPOAgent(state_dim, action_dim)
 
max_episodes = 30000
batch_size = 4096   
donegoal = 1000  # 保留原变量，避免影响其他逻辑

max_steps = 1000  
Target_update = 20
PPO_update = 50
buffer = max_steps*PPO_update #走50000步才更新一次buffer
treward = []
replay_buffer = ReplayBuffer(buffer,state_dim,action_dim)

episode_data = []

if action_dim > 6:
    K_gain = [350,350,350,350,350,350,800,800,400,400,330,330]
else:
    t = 400
    K_gain = [t,t,t,t,t,t,t,t,t,t,t,t]
S_err = np.ones(action_dim, dtype=np.float32) * donegoal        # 误差归一化尺度
A_act = np.array(K_gain[:action_dim], dtype=np.float32)         # 动作物理尺度（每路不同）

for episode in range(max_episodes):
    
    temp,obs = env.reset()     #temp(171,1) obs(1,12)
    episode_reward = 0
    done = False
    step = 0
    plot_output = []
    plot_target = []
    plot_actionNONOISE = []
    for _ in range(action_dim):
        plot_output.append([])
        plot_target.append([])
        plot_actionNONOISE.append([])
    obs = obs[:, :action_dim] 
    if episode % Target_update == 0:
        random_groups = []
        for _ in range(action_dim):
           random_groups = [generate_sin_cos_wave(max_steps) for _ in range(action_dim)]
    
    while step < max_steps:
         
        # ===================== 修改：状态归一化（核心修改点4） =====================
        obs = obs / NORM_CONFIG["state"]["scale"]  # 统一用全局配置的scale
        obs = np.clip(obs, -NORM_CONFIG["error"]["clip"], NORM_CONFIG["error"]["clip"])  # 裁剪极端值
        
        action, log_prob, action_withNONOISE = agent.select_action(obs,episode)
        
        # ===================== 修改：动作反归一化（核心修改点5） =====================
        # 反归一化动作到PF电流范围
        action_denorm = denormalize(action)
        action_withNONOISE_denorm = denormalize(action_withNONOISE)
        
        act = action  # 保留原始归一化动作用于buffer存储
        for k in range(12-action_dim):
            action_denorm  =  np.append(action_denorm, 0)
            action_withNONOISE_denorm  =  np.append(action_withNONOISE_denorm, 0)
        gain = np.reshape(action_denorm,(13,1))
        gain_withNONOISE = np.reshape(action_withNONOISE_denorm,(13,1))
        for xx in range(12):
            gain[xx] = gain[xx] * K_gain[xx]
            gain_withNONOISE[xx] = gain_withNONOISE[xx] * K_gain[xx]
            
        #next_temp, next_obs = env.step(temp,gain_withNONOISE)
        next_temp, next_obs = env.step(temp,gain)
        
        next_obs = next_obs[:action_dim]
        reward = 0
        reward = compute_reward(step,next_obs,random_groups)
        episode_reward += reward
        
        load = next_obs.tolist()
        for xx in range(len(load)):
            plot_output[xx].append(temp[xx][0])
        load = gain_withNONOISE.tolist()
        for xx in range(action_dim):
            plot_actionNONOISE[xx].append(load[xx][0])
        
        for j in range(len(next_obs)):
            # ===================== 修改：终止条件归一化（核心修改点6） =====================
            if abs(next_obs[j][0]) > NORM_CONFIG["error"]["scale"]:
                done =True
        if done:
            break
        
        #此前obs做过分段归一化，目标为0则÷1000，非0则÷goal*100(废弃！)
        #此前obs做过归一化，直接÷1000
        #next_obs为输出值，没有归一化
        BUFFER_obs = np.reshape(obs.copy(), (action_dim,))
        BUFFER_action = np.reshape(act.copy(), (action_dim,))
        BUFFER_next_obs = np.reshape(next_obs.copy(), (action_dim,))
        
        # ===================== 修改：Buffer存储误差归一化（核心修改点7） =====================
        for index in range(action_dim):
            error = BUFFER_next_obs[index] - random_groups[index][step]
            BUFFER_next_obs[index] = error / NORM_CONFIG["error"]["scale"]
            BUFFER_next_obs[index] = np.clip(BUFFER_next_obs[index], -NORM_CONFIG["error"]["clip"], NORM_CONFIG["error"]["clip"])
            
        replay_buffer.store(BUFFER_obs, BUFFER_action, log_prob, reward, BUFFER_next_obs, done)
        if replay_buffer.count == buffer:
            agent.update(replay_buffer,episode)
            replay_buffer.count = 0
 
        obs = np.reshape(next_obs, (action_dim,))

        for index in range(action_dim):
            obs[index] = obs[index] - random_groups[index][step]
                
        temp = next_temp
        step += 1
        
    treward.append(episode_reward)
    if episode % 1 == 0:
        print(f'Episode {episode}, {step},Reward: {episode_reward}')
        episode_data.append({'Steps': step, 'Reward': episode_reward})
    if episode % PPO_update == 0:
        plot_training_details(agent, episode)   
        
    color_list =['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf','black','red']
    factor = 1
    if episode > 30000:
        factor = 50
    
    if episode % 1 == 0:
        Output_smoothed = [smooth_data(xx,factor) for xx in plot_output]
        dirs = ''
        key = 'MIMOPLOT'
        #key = 'SISOPLOT'
        #option = 'show'
        option = 'save'
        
        if key == 'MIMOPLOT':
            plt.figure(dpi = 500)
            for xx in range(len(plot_output)):
                plt.plot(Output_smoothed[xx],label = '$I_{PF'+str(xx+1) + '}$ ',color = color_list[xx])
            for xx in range(len(plot_target)):
                plt.plot(random_groups[xx],label = '$I_{PF' + str(xx+1) + '_{Target}}$',color = color_list[xx],alpha = 0.8,linewidth=3,linestyle='--')
            plt.legend(fontsize = 5)
            plt.xlabel('$Steps$')
            plt.ylabel('$PF coil current [A]$')
            plt.title(f'Episode {episode} Output')
            if option == 'show':
                plt.show()
            else:   
                plt.savefig(r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/MIMO12' + dirs + '/Episode_' + str(episode) + '.png')   
                plt.close()
            
            if action_dim > 6:
            
                plt.figure(dpi = 500)
                for xx in range(0,int(len(plot_output)/2)):
                    plt.plot(Output_smoothed[xx],label = '$I_{PF'+str(xx+1) + '}$ ',color = color_list[xx])
                for xx in range(0,int(len(plot_target)/2)):
                    plt.plot(random_groups[xx],label = '$I_{PF' + str(xx+1) + '_{Target}}$',color = color_list[xx],alpha = 0.8,linewidth=3,linestyle='--')
                plt.legend(fontsize = 5)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title(f'Episode {episode} Output')
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/MIMO12' + dirs + '/Episode_' + str(episode) + '_PF_1-' + str(int(len(plot_output)/2)) + '.png')   
                    plt.close()
                
                plt.figure(dpi = 500)
                for xx in range(int(len(plot_output)/2),len(plot_output)):
                    plt.plot(Output_smoothed[xx],label = '$I_{PF'+str(xx+1) + '}$ ',color = color_list[xx])
                for xx in range(int(len(plot_target)/2),len(plot_target)):
                    plt.plot(random_groups[xx],label = '$I_{PF' + str(xx+1) + '_{Target}}$',color = color_list[xx],alpha = 0.8,linewidth=3,linestyle='--')
                plt.legend(fontsize = 5)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title(f'Episode {episode} Output')
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/MIMO12' + dirs + '/Episode_' + str(episode) + '_PF_' + str(int(len(plot_output)/2)) + '-' + str(int(len(plot_output))) +'.png')   
                    plt.close()
        else:
                
            plt.figure(dpi = 500)
            for xx in range(len(plot_output)):
                plt.plot(Output_smoothed[xx],label = '$I_{PF'+str(xx+1) + '}$ ',color = color_list[xx])
            for xx in range(len(plot_target)):
                plt.plot(random_groups[xx],label = '$I_{PF' + str(xx+1) + '_{Target}}$',color = color_list[xx],alpha = 0.8,linewidth=3,linestyle='--')
            plt.legend(fontsize = 5)
            plt.xlabel('$Steps$')
            plt.ylabel('$PF coil current [A]$')
            plt.title(f'Episode {episode} Output')
            if option == 'show':
                plt.show()
            else:
                plt.savefig(r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/MIMO12' + dirs + '/Episode_' + str(episode) + '.png')   
                plt.close()
            
            for xx in range(len(plot_output)):
                plt.figure(dpi = 500)
                plt.plot(plot_actionNONOISE[xx],label = '$Action_{PF' + str(xx+1) + '}$',color = color_list[xx],alpha = 0.4,linewidth=1)
                plt.plot(Output_smoothed[xx],label = '$I_{PF'+str(xx+1) + '}$ ',color = color_list[xx])
                plt.plot(random_groups[xx],label = '$I_{PF' + str(xx+1) + '_{Target}}$',color = color_list[xx],alpha = 0.8,linewidth=3,linestyle='--')
                plt.legend(fontsize = 8)
                plt.xlabel('$Steps$')
                plt.ylabel('$PF coil current [A]$')
                plt.title('Episode ' + str(episode) + ' Output $PF_{' + str(xx+1) + '}$')
                if option == 'show':
                    plt.show()
                else:
                    plt.savefig(r'/Users/dearlexie/Documents/code/等离子体/RL/Shape Control/MIMO12' + dirs + '/Episode_' + str(episode) + '_PF_' + str(xx+1) +'.png')   
                    plt.close()
    if episode == 30000:
        break

from scipy.ndimage import gaussian_filter1d
plt.figure(dpi = 300)
treward_smooth = gaussian_filter1d( np.array(treward), sigma=1)
plt.plot(treward_smooth)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.savefig('PPO.jpg')
plt.show()