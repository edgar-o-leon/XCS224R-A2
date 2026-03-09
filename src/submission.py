import hydra
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils


class Actor(nn.Module):
    def __init__(self, obs_shape, action_shape, hidden_dim, std=0.1):
        super().__init__()

        self.std = std
        self.policy = nn.Sequential(
            nn.Linear(obs_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_shape[0]),
        )

        self.apply(utils.weight_init)

    def forward(self, obs):
        mu = self.policy(obs)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * self.std

        dist = utils.TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, obs_shape, action_shape, num_critics, hidden_dim):
        super().__init__()

        self.critics = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(obs_shape[0] + action_shape[0], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_critics)
            ]
        )

        self.apply(utils.weight_init)

    def forward(self, obs, action):
        h_action = torch.cat([obs, action], dim=-1)
        return [critic(h_action) for critic in self.critics]


class ACAgent:
    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        lr,
        hidden_dim,
        num_critics,
        critic_target_tau,
        stddev_clip,
        use_tb,
    ):
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.use_tb = use_tb
        self.stddev_clip = stddev_clip

        # models
        self.actor = Actor(obs_shape, action_shape, hidden_dim).to(device)

        self.critic = Critic(obs_shape, action_shape, num_critics, hidden_dim).to(
            device
        )
        self.critic_target = Critic(
            obs_shape, action_shape, num_critics, hidden_dim
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

    def act(self, obs, eval_mode):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.actor(obs.unsqueeze(0))
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
        return action.cpu().numpy()[0]

    def update_critic(self, batch):
        """
        This function updates the critic and target critic parameters.

        Args:

        batch:
            A batch of tuples
            (observation, action, reward, discount, next_observation),
            where:
            observation: array of shape [batch, D] of states
            action: array of shape [batch, action_dim]
            reward: array of shape [batch,]
            discount: array of shape [batch,]
            next_observation: array of shape [batch, D] of states

        Returns:

        metrics: dictionary of relevant metrics to be logged. Add any metrics
                 that you find helpful to log for debugging, such as the critic
                 loss, or the mean Bellman targets.
        """

        metrics = dict()

        obs, action, reward, discount, next_obs = utils.to_torch(batch, self.device)

        # *** START CODE HERE ***
        #sample next actions from current policy
        with torch.no_grad():
            next_dist = self.actor(next_obs)
            next_action = next_dist.sample(clip=None)

            #compute target Q-values from target critics
            target_qs = self.critic_target(next_obs, next_action)
            target_qs = torch.cat(target_qs, dim=1)  # [batch, num_critics]

            #rand sample two critics for min reduction
            idx = torch.randperm(target_qs.shape[1])[:2]
            min_target_q = torch.min(target_qs[:, idx[0]], target_qs[:, idx[1]])

            #Bellman target
            y = reward + discount * min_target_q.unsqueeze(1)

        #critic predictions
        current_qs = self.critic(obs, action)  # list of [batch,1]

        critic_loss = 0
        for q in current_qs:
            critic_loss += F.mse_loss(q, y.detach())

        #optimize critic
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        #update target critics
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(),
                                           self.critic_target.parameters()):
                target_param.data.mul_(1 - self.critic_target_tau)
                target_param.data.add_(self.critic_target_tau * param.data)

        metrics["critic_loss"] = critic_loss.item()
        metrics["target_q_mean"] = y.mean().item()

        # *** END CODE HERE ***

        #####################
        return metrics

    def update_actor(self, batch):
        """
        This function updates the policy parameters.

        Args:

        batch:
            A batch of tuples
            (observation, action, reward, discount, next_observation),
            where:
            observation: array of shape [batch, D] of states
            action: array of shape [batch, action_dim]
            reward: array of shape [batch,]
            discount: array of shape [batch,]
            next_observation: array of shape [batch, D] of states

        Returns:

        metrics: dictionary of relevant metrics to be logged. Add any metrics
                 that you find helpful to log for debugging, such as the actor
                 loss.
        """
        metrics = dict()

        obs, _, _, _, _ = utils.to_torch(batch, self.device)

        # *** START CODE HERE ***

        #sampling actions from actor
        dist = self.actor(obs)
        action = dist.sample(clip=None)

        #Q-values for these actions
        q_values = self.critic(obs, action)
        q_values = torch.cat(q_values, dim=1)  # [batch, num_critics]

        #objective: maximize Q → minimize negative Q
        actor_loss = -(q_values.mean())

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        metrics["actor_loss"] = actor_loss.item()

       
        # *** END CODE HERE ***

        return metrics

    def bc(self, batch):
        """
        This function updates the policy with end-to-end
        behavior cloning

        Args:

        batch:
            A batch of tuples
            (observation, action, reward, discount, next_observation),
            where:
            observation: array of shape [batch, D] of states
            action: array of shape [batch, action_dim]
            reward: array of shape [batch,]
            discount: array of shape [batch,]
            next_observation: array of shape [batch, D] of states

        Returns:

        metrics: dictionary of relevant metrics to be logged. Add any metrics
                 that you find helpful to log for debugging, such as the loss.
        """

        metrics = dict()

        obs, action, _, _, _ = utils.to_torch(batch, self.device)

        # *** START CODE HERE ***

        dist = self.actor(obs)
        log_prob = dist.log_prob(action)

        #bc cloning loss: maximize log π(a|o)
        bc_loss = -log_prob.mean()

        self.actor_opt.zero_grad()
        bc_loss.backward()
        self.actor_opt.step()

        metrics["bc_loss"] = bc_loss.item()

        
        # *** END CODE HERE ***

        return metrics
