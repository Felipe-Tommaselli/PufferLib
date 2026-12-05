## puffer [train | eval | sweep] [env_name] [optional args] -- See https://puffer.ai for full detail0
# This is the same as python -m pufferlib.pufferl [train | eval | sweep] [env_name] [optional args]
# Distributed example: torchrun --standalone --nnodes=1 --nproc-per-node=6 -m pufferlib.pufferl train puffer_nmmo3

import os
import glob
import time
import ctypes
from collections import defaultdict

import numpy as np

import torch
import torch.distributed
from torch.distributions.utils import logits_to_probs

import pufferlib
import pufferlib.pufferl
import pufferlib.models
from pufferlib.muon import Muon
from pufferlib import _C
if _C.precision_bytes != 4:
    raise RuntimeError(
        f'_C was compiled with bf16 precision (precision_bytes={_C.precision_bytes}). '
        'The PyTorch backend requires float32. Rerun build.sh with --float'
    )

_OBS_DTYPE_MAP = {
    'ByteTensor':   torch.uint8,
    'FloatTensor':  torch.float32,
}

_TORCH_TO_TYPESTR = {
    torch.uint8:   '|u1',
    torch.float32: '<f4',
}

def _log_prob(logits, value):
    value = value.long().unsqueeze(-1)
    value, log_pmf = torch.broadcast_tensors(value, logits)
    value = value[..., :1]
    return log_pmf.gather(-1, value).squeeze(-1)

def _entropy(logits):
    min_real = torch.finfo(logits.dtype).min
    logits = torch.clamp(logits, min=min_real)
    p_log_p = logits * logits_to_probs(logits)
    return -p_log_p.sum(-1)

def sample_logits(logits, action=None):
    is_discrete = isinstance(logits, torch.Tensor)
    if isinstance(logits, torch.distributions.Normal):
        batch = logits.loc.shape[0]
        if action is None:
            action = logits.sample().view(batch, -1)
        log_probs = logits.log_prob(action.view(batch, -1)).sum(1)
        logits_entropy = logits.entropy().view(batch, -1).sum(1)
        return action, log_probs, logits_entropy
    elif is_discrete:
        logits = logits.unsqueeze(0)
    else: # multi-discrete
        logits = torch.nn.utils.rnn.pad_sequence(
            [l.transpose(0,1) for l in logits],
            batch_first=False,
            padding_value=-torch.inf
        ).permute(1,2,0)

    normalized_logits = logits - logits.logsumexp(dim=-1, keepdim=True)
    probs = logits_to_probs(logits)

    if action is None:
        probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
        action = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, replacement=True).int()
        action = action.reshape(probs.shape[:-1])
    else:
        batch = logits[0].shape[0]
        action = action.view(batch, -1).T

    logprob = _log_prob(normalized_logits, action)
    logits_entropy = _entropy(normalized_logits).sum(0)

    if is_discrete:
        return action.T, logprob.squeeze(0), logits_entropy.squeeze(0)

    return action.T, logprob.sum(0), logits_entropy

def stow_hold_metrics(logits, obs, config):
    """Zero-output prior for arm dimensions overridden by a hard stow controller.

    PPO remains deliberately unchanged: this auxiliary only makes the latent command safe and
    continuous when policy ownership resumes.
    """
    coef = float(config.get('stow_hold_coef', 0.0))
    obs_index = config.get('stow_mode_obs_index')
    action_start = config.get('stow_arm_action_start')
    if coef <= 0.0 or obs_index is None or action_start is None:
        zero = logits.mean.sum() * 0.0
        return zero, zero.detach(), zero.detach()
    stowed = (obs[..., int(obs_index)] > 0.5).to(logits.mean.dtype)
    arm_mean = logits.mean.reshape(*obs.shape[:-1], -1)[..., int(action_start):]
    mask = stowed.unsqueeze(-1)
    denom = (stowed.sum() * arm_mean.shape[-1]).clamp_min(1.0)
    loss = (arm_mean.square() * mask).sum() / denom
    mean_abs = (arm_mean.abs() * mask).sum().detach() / denom
    return loss, mean_abs, stowed.mean()

class _CudaPtr:
    '''Wraps a raw CUDA pointer so torch.as_tensor can consume it via
    __cuda_array_interface__ without any copy or C++ torch dependency.'''
    def __init__(self, ptr, shape, dtype):
        self.__cuda_array_interface__ = {
            'data':    (ptr, False),
            'shape':   shape,
            'typestr': _TORCH_TO_TYPESTR[dtype],
            'version': 2,
        }

_TORCH_TO_CTYPE = {
    torch.uint8:   ctypes.c_uint8,
    torch.float32: ctypes.c_float,
}

def _actions_for_vec_step(action):
    if action.dim() == 1:
        action = action.unsqueeze(-1)
    return action.to(dtype=torch.float32).contiguous()

def _reset_state(state, dones):
    if not state:
        return ()
    mask = dones.bool().view(1, -1, 1)
    return tuple(s.masked_fill(mask, 0.0) for s in state)

def _bootstrap_timeouts(rewards, values, timeouts, gamma):
    rewards[:, 1:] += gamma * values[:, :-1] * timeouts[:, 1:].unsqueeze(-1)
    return rewards

def _cpu_tensor(ptr, shape, dtype):
    '''Zero-copy CPU tensor from a raw pointer via ctypes.'''
    ctype = _TORCH_TO_CTYPE[dtype]
    n = 1
    for s in shape:
        n *= s
    arr = (ctype * n).from_address(ptr)
    return torch.frombuffer(arr, dtype=dtype).reshape(shape)

class PuffeRL:
    def __init__(self, args, vec, policy, verbose=True):
        config = args['train']
        device = 'cuda' if _C.gpu else 'cpu'
        self.device = device

        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

        self._vec = vec
        self.gpu = vec.gpu
        total_agents = vec.total_agents
        self.total_agents = total_agents
        obs_dtype = _OBS_DTYPE_MAP.get(vec.obs_dtype, torch.uint8)

        # Multi-critic: the vec supplies a [total_agents, G] reward buffer (G reward groups).
        # G=1 (default) views the stock 1-D reward buffer as [total_agents, 1] -- byte-identical path.
        self.num_critics = getattr(vec, 'num_critics', 1)

        if self.gpu:
            self.vec_obs = torch.as_tensor(_CudaPtr(vec.gpu_obs_ptr,
                (total_agents, vec.obs_size), obs_dtype))
            self.vec_rewards = torch.as_tensor(_CudaPtr(vec.gpu_rewards_ptr,
                (total_agents, self.num_critics), torch.float32))
            self.vec_terminals = torch.as_tensor(_CudaPtr(vec.gpu_terminals_ptr,
                (total_agents,), torch.float32))
            self.vec_timeouts = torch.as_tensor(_CudaPtr(vec.gpu_timeouts_ptr,
                (total_agents,), torch.float32)) if hasattr(vec, 'gpu_timeouts_ptr') else None
            self.vec_critic_obs = torch.as_tensor(_CudaPtr(vec.gpu_critic_obs_ptr,
                (total_agents, vec.critic_obs_size), torch.float32)) if hasattr(vec, 'gpu_critic_obs_ptr') else None
        else:
            self.vec_obs = _cpu_tensor(vec.obs_ptr,
                (total_agents, vec.obs_size), obs_dtype)
            self.vec_rewards = _cpu_tensor(vec.rewards_ptr,
                (total_agents, self.num_critics), torch.float32)
            self.vec_terminals = _cpu_tensor(vec.terminals_ptr,
                (total_agents,), torch.float32)
            self.vec_timeouts = _cpu_tensor(vec.timeouts_ptr,
                (total_agents,), torch.float32) if hasattr(vec, 'timeouts_ptr') else None
            self.vec_critic_obs = _cpu_tensor(vec.critic_obs_ptr,
                (total_agents, vec.critic_obs_size), torch.float32) if hasattr(vec, 'critic_obs_ptr') else None

        vec.reset()
        horizon = config['horizon']
        num_atns = vec.num_atns

        self.observations = torch.zeros(horizon, total_agents, vec.obs_size,
            dtype=obs_dtype, device=device)
        self.critic_observations = torch.zeros(
            horizon, total_agents, vec.critic_obs_size, device=device
        ) if self.vec_critic_obs is not None else None
        self.actions = torch.zeros(horizon, total_agents, num_atns, device=device)
        self.values = torch.zeros(horizon, total_agents, self.num_critics, device=device)
        self.logprobs = torch.zeros(horizon, total_agents, device=device)
        self.rewards = torch.zeros(horizon, total_agents, self.num_critics, device=device)
        self.terminals = torch.zeros(horizon, total_agents, device=device)
        self.timeouts = torch.zeros(horizon, total_agents, device=device)
        self.ratio = torch.ones(total_agents, horizon, device=device)
        self.state = policy.initial_state(total_agents, device=device)
        self.symmetry_state = ()
        self.rollout_state = ()
        self.symmetry_rollout_state = ()
        self.symmetry_logprobs = torch.zeros(horizon, total_agents, device=device)
        self.symmetry_action_error = torch.zeros(horizon, total_agents, device=device)
        self.last_done = torch.zeros(total_agents, device=device)

        self.batch_size = total_agents * horizon
        self.minibatch_segments = config['minibatch_size'] // horizon
        self.total_epochs = max(1, config['total_timesteps'] // self.batch_size)

        self.policy = policy
        self.optimizer = Muon(
            self.policy.parameters(),
            lr=config['learning_rate'],
            momentum=config['beta1'],
            eps=config['eps'],
        )

        self.args = args
        self.config = config
        self.world_size = args['world_size']
        self.epoch = 0
        self.global_step = 0
        self.last_log_step = 0
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.profile = Profile(gpu=self.gpu)
        self.verbose = verbose
        # An all-ones tilt is the stock equal-sum path: skip the broadcast multiply entirely.
        rgw = config.get('reward_group_weights')
        if (rgw is not None and self.num_critics > 1
                and any(float(w) != 1.0 for w in rgw)):
            self._reward_group_weights = torch.tensor(rgw, dtype=torch.float32, device=device)
        else:
            self._reward_group_weights = None

        self.model_size = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        if verbose:
            pufferlib.pufferl.print_dashboard(args, self.model_size, {}, clear=True)


    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0

        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    def num_params(self):
        return self.model_size

    def rollouts(self):
        prof = self.profile
        config = self.config
        device = self.device
        horizon = config['horizon']

        o = self.vec_obs
        r = torch.zeros(self.total_agents, self.num_critics, device=device)
        d = self.last_done
        timeout = torch.zeros(self.total_agents, device=device)

        P = Profile
        prof.mark(0)
        self.rollout_state = tuple(s.clone() for s in self.state)
        sym_obs_fn = getattr(self, 'symmetry_obs_fn', None)
        if sym_obs_fn is not None:
            self.symmetry_rollout_state = tuple(s.clone() for s in self.symmetry_state)
        for t in range(horizon):
            o_device = torch.as_tensor(o, device=device)

            if self.state:
                self.state = _reset_state(self.state, torch.as_tensor(d, device=device))
            if sym_obs_fn is not None:
                self.symmetry_state = _reset_state(
                    self.symmetry_state, torch.as_tensor(d, device=device))

            prof.mark(1)
            with torch.no_grad():
                if self.vec_critic_obs is None:
                    logits, value, state = self.policy.forward_eval(o_device, self.state)
                    if sym_obs_fn is not None:
                        was_training = self.policy.training
                        self.policy.eval()
                        sym_logits, _, sym_state = self.policy.forward_eval(
                            sym_obs_fn(o_device), self.symmetry_state)
                        self.policy.train(was_training)
                else:
                    critic_o = torch.as_tensor(self.vec_critic_obs, device=device)
                    logits, value, state = self.policy.forward_eval(o_device, critic_o, self.state)
                    if sym_obs_fn is not None:
                        if hasattr(self.policy, 'forward_eval_actor'):
                            sym_logits, sym_state = self.policy.forward_eval_actor(
                                sym_obs_fn(o_device), self.symmetry_state)
                        else:
                            was_training = self.policy.training
                            self.policy.eval()
                            mirror_critic = self.symmetry_critic_obs_fn(critic_o)
                            sym_logits, _, sym_state = self.policy.forward_eval(
                                sym_obs_fn(o_device), mirror_critic, self.symmetry_state)
                            self.policy.train(was_training)
                action, logprob, _ = sample_logits(logits)
                if sym_obs_fn is not None:
                    mirrored_action = self.symmetry_act_fn(action)
                    _, symmetry_logprob, _ = sample_logits(sym_logits, action=mirrored_action)
            prof.mark(2)

            with torch.no_grad():
                self.state = state
                if sym_obs_fn is not None:
                    self.symmetry_state = sym_state
                    self.symmetry_logprobs[t] = symmetry_logprob
                    mirrored_mean = self.symmetry_act_fn(logits.mean)
                    self.symmetry_action_error[t] = (
                        sym_logits.mean - mirrored_mean).square().mean(-1).sqrt()
                self.observations[t] = o_device
                if self.critic_observations is not None:
                    self.critic_observations[t] = critic_o
                self.actions[t] = action
                self.logprobs[t] = logprob
                self.rewards[t] = torch.as_tensor(r, device=device)
                self.terminals[t] = torch.as_tensor(d, device=device).float()
                self.timeouts[t] = torch.as_tensor(timeout, device=device).float()
                self.values[t] = value.view(self.total_agents, self.num_critics)

            prof.mark(2)
            actions_flat = _actions_for_vec_step(action)
            if self.gpu:
                actions_flat = actions_flat.cuda()
                self._vec.gpu_step(actions_flat.data_ptr())
                torch.cuda.synchronize()
            else:
                self._vec.cpu_step(actions_flat.data_ptr())

            o, r, d = self.vec_obs, self.vec_rewards, self.vec_terminals
            timeout = self.vec_timeouts if self.vec_timeouts is not None else timeout.zero_()
            prof.mark(3)
            prof.elapsed(P.EVAL_GPU, 1, 2)
            prof.elapsed(P.EVAL_ENV, 2, 3)

        prof.mark(1)
        prof.elapsed(P.ROLLOUT, 0, 1)
        self.last_done = torch.as_tensor(d, device=device).clone()
        self.global_step += self.total_agents * horizon
        self.env_logs = self._vec.log()

    def train(self):
        prof = self.profile
        losses = defaultdict(float)
        config = self.config
        device = self.device

        b0 = config['prio_beta0']
        a = config['prio_alpha']
        clip_coef = config['clip_coef']
        vf_clip = config['vf_clip_coef']
        anneal_beta = b0 + (1 - b0)*a*self.epoch/self.total_epochs
        self.ratio[:] = 1

        learning_rate = config['learning_rate']
        if config['anneal_lr'] and self.epoch > 0:
            lr_ratio = self.epoch / self.total_epochs
            lr_min = config['learning_rate'] * config['min_lr_ratio']
            learning_rate = lr_min + 0.5*(learning_rate - lr_min) * (1 + np.cos(np.pi * lr_ratio))
            self.optimizer.param_groups[0]['lr'] = learning_rate

        # Transpose from [horizon, agents(, G)] (contiguous writes) to [agents, horizon(, G)]
        # (minibatch indexing). val/rew carry the reward-group axis; ter/lp stay scalar-per-agent.
        obs = self.observations.transpose(0, 1).contiguous()
        critic_obs = self.critic_observations.transpose(0, 1).contiguous() \
            if self.critic_observations is not None else None
        act = self.actions.transpose(0, 1).contiguous()
        val = self.values.transpose(0, 1).contiguous()
        lp = self.logprobs.T.contiguous()
        # reward_clip=1.0 (default) reproduces the stock [-1,1] clamp; set null to disable (ethz needs
        # the is_terminated=-400 penalty to survive).
        reward_clip = config.get('reward_clip', 1.0)
        rew = self.rewards.transpose(0, 1).contiguous()
        if reward_clip is not None:
            rew = rew.clamp(-reward_clip, reward_clip)
        ter = self.terminals.T.contiguous()
        timeouts = self.timeouts.T.contiguous()
        rew = _bootstrap_timeouts(rew, val, timeouts, config['gamma'])
        sym_obs_fn = getattr(self, 'symmetry_obs_fn', None)
        sgma_metrics = {}
        if sym_obs_fn is not None:
            sgma_logratio = self.symmetry_logprobs.T - lp
            sgma_ratio = sgma_logratio.exp()
            sgma_kl = (sgma_ratio - 1) - sgma_logratio
            sgma_metrics = {
                'sgma_pre_ratio_mean': sgma_ratio.mean().item(),
                'sgma_pre_ratio_median': sgma_ratio.median().item(),
                'sgma_pre_ratio_std': sgma_ratio.std().item(),
                'sgma_pre_ratio_min': sgma_ratio.min().item(),
                'sgma_pre_ratio_max': sgma_ratio.max().item(),
                'sgma_pre_ratio_p05': torch.quantile(sgma_ratio, 0.05).item(),
                'sgma_pre_ratio_p95': torch.quantile(sgma_ratio, 0.95).item(),
                'sgma_pre_approx_kl': sgma_kl.mean().item(),
                'sgma_pre_clipfrac': (
                    (sgma_ratio - 1).abs() > config['clip_coef']).float().mean().item(),
                'sgma_action_equivariance_rmse': self.symmetry_action_error.mean().item(),
            }
            for age in (1, 10, 50, config['horizon']):
                if age > config['horizon']:
                    continue
                sgma_metrics[f'sgma_action_rmse_t{age}'] = (
                    self.symmetry_action_error[age - 1].mean().item())

        P = Profile
        prof.mark(0)
        val_g = val.permute(2, 0, 1).contiguous()
        rew_g = rew.permute(2, 0, 1).contiguous()
        adv_g = torch.zeros_like(val_g)
        for g in range(self.num_critics):
            compute_puff_advantage(
                val_g[g], rew_g[g], ter, self.ratio, adv_g[g],
                config['gamma'], config['gae_lambda'],
                config['vtrace_rho_clip'], config['vtrace_c_clip'],
            )
        row_adv = adv_g.abs().sum(dim=(0, 2))
        adv_sub = torch.empty(
            (self.minibatch_segments, ter.shape[1]), dtype=val_g.dtype, device=device
        )
        prev_idx = None
        num_minibatches = int(config['replay_ratio'] * self.batch_size / config['minibatch_size'])
        updates = 0
        for mb in range(num_minibatches):
            if prev_idx is not None:
                # Only rows updated by the prior minibatch changed val/ratio; recompute those.
                ter_sub = ter[prev_idx]
                ratio_sub = self.ratio[prev_idx]
                for g in range(self.num_critics):
                    compute_puff_advantage(
                        val_g[g, prev_idx], rew_g[g, prev_idx], ter_sub, ratio_sub, adv_sub,
                        config['gamma'], config['gae_lambda'],
                        config['vtrace_rho_clip'], config['vtrace_c_clip'],
                    )
                    adv_g[g, prev_idx] = adv_sub
                row_adv[prev_idx] = adv_g[:, prev_idx].abs().sum(dim=(0, 2))

            prio_weights = torch.nan_to_num(row_adv**a, 0, 0, 0)
            prio_probs = (prio_weights + 1e-6)/(prio_weights.sum() + 1e-6)
            idx = torch.multinomial(prio_probs,
                self.minibatch_segments, replacement=True)
            mb_prio = (self.total_agents*prio_probs[idx, None])**-anneal_beta

            mb_obs = obs[idx]
            mb_critic_obs = critic_obs[idx] if critic_obs is not None else None
            mb_actions = act[idx]
            mb_logprobs = lp[idx]
            mb_values = val_g[:, idx].permute(1, 2, 0)
            mb_advantages = adv_g[:, idx].permute(1, 2, 0)
            mb_returns = mb_advantages + mb_values

            # SGMA: append mirrored trajectories and use their independently propagated memory.
            n_real = idx.shape[0]
            if sym_obs_fn is not None:
                mb_obs = torch.cat([mb_obs, sym_obs_fn(mb_obs)], 0)
                mb_actions = torch.cat([mb_actions, self.symmetry_act_fn(mb_actions)], 0)
                if mb_critic_obs is not None:
                    mirror_critic = getattr(self, 'symmetry_critic_obs_fn', None)
                    mirrored = mirror_critic(mb_critic_obs) if mirror_critic else mb_critic_obs
                    mb_critic_obs = torch.cat([mb_critic_obs, mirrored], 0)
                mb_logprobs = mb_logprobs.repeat(2, 1)
                mb_values = mb_values.repeat(2, 1, 1)
                mb_returns = mb_returns.repeat(2, 1, 1)
                mb_advantages = mb_advantages.repeat(2, 1, 1)
                mb_prio = mb_prio.repeat(2, 1)

            prof.mark(1)
            if mb_critic_obs is None:
                if self.rollout_state and isinstance(self.policy.network, pufferlib.models.MinGRU):
                    mb_state = tuple(
                        torch.cat([s[:, idx], sg[:, idx]], 1).contiguous()
                        for s, sg in zip(self.rollout_state, self.symmetry_rollout_state)
                    ) if sym_obs_fn is not None else tuple(
                        s[:, idx].contiguous() for s in self.rollout_state)
                    mb_resets = ter[idx].repeat(2 if sym_obs_fn is not None else 1, 1)
                    logits, newvalue = self.policy.forward_train_recurrent(mb_obs, mb_state, mb_resets)
                else:
                    logits, newvalue = self.policy(mb_obs)
            else:
                mb_state = tuple(
                    torch.cat([s[:, idx], sg[:, idx]], 1).contiguous()
                    for s, sg in zip(self.rollout_state, self.symmetry_rollout_state)
                ) if sym_obs_fn is not None else tuple(
                    s[:, idx].contiguous() for s in self.rollout_state)
                mb_resets = ter[idx].repeat(2 if sym_obs_fn is not None else 1, 1)
                logits, newvalue = self.policy.forward_train_recurrent(
                    mb_obs, mb_critic_obs, mb_state, mb_resets
                )
            actions, newlogprob, entropy = sample_logits(logits, action=mb_actions)
            prof.mark(2)
            prof.elapsed(P.TRAIN_FORWARD, 1, 2)

            newlogprob = newlogprob.reshape(mb_logprobs.shape)
            logratio = newlogprob - mb_logprobs
            ratio = logratio.exp()
            self.ratio[idx] = ratio[:n_real].detach()

            with torch.no_grad():
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfrac = ((ratio - 1.0).abs() > config['clip_coef']).float().mean()
                if sym_obs_fn is not None:
                    real_logratio = logratio[:n_real]
                    real_ratio = ratio[:n_real]
                    real_approx_kl = ((real_ratio - 1) - real_logratio).mean()
                    real_clipfrac = (
                        (real_ratio - 1.0).abs() > config['clip_coef']).float().mean()
                    mirror_logratio = logratio[n_real:]
                    mirror_ratio = ratio[n_real:]
                    mirror_approx_kl = (
                        (mirror_ratio - 1) - mirror_logratio).mean()
                    mirror_clipfrac = (
                        (mirror_ratio - 1.0).abs() > config['clip_coef']).float().mean()
            # Normalize each critic's advantage independently (over segments+time, keep group axis),
            # then weight and sum groups into one scalar advantage for the shared policy surrogate.
            adv = mb_advantages
            adv = (adv - adv.mean(dim=(0, 1), keepdim=True)) / (adv.std(dim=(0, 1), keepdim=True) + 1e-8)
            if self._reward_group_weights is not None:
                adv = adv * self._reward_group_weights
            adv = mb_prio * adv.sum(-1)

            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Per-critic clipped value loss, summed over groups (each critic against its own returns).
            newvalue = newvalue.view(mb_returns.shape)
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -vf_clip, vf_clip)
            v_loss_unclipped = (newvalue - mb_returns) ** 2
            v_loss_clipped = (v_clipped - mb_returns) ** 2
            v_loss_groups = 0.5*torch.max(v_loss_unclipped, v_loss_clipped).mean(dim=(0, 1))
            v_loss = v_loss_groups.sum()

            entropy_loss = entropy.mean()
            stow_hold_loss, stow_arm_mean_abs, stow_sample_fraction = stow_hold_metrics(
                logits, mb_obs, config
            )
            loss = (pg_loss + config['vf_coef']*v_loss - config['ent_coef']*entropy_loss
                    + float(config.get('stow_hold_coef', 0.0))*stow_hold_loss)
            val_g[:, idx] = newvalue[:n_real].detach().float().permute(2, 0, 1)
            prev_idx = idx

            losses['policy_loss'] += pg_loss.detach()
            losses['value_loss'] += v_loss.detach()
            for g in range(self.num_critics):
                losses[f'value_loss_{g}'] += v_loss_groups[g].detach()
            losses['entropy'] += entropy_loss.detach()
            losses['stow_hold_loss'] += stow_hold_loss.detach()
            losses['stow_hold_weighted'] += (
                float(config.get('stow_hold_coef', 0.0))*stow_hold_loss.detach()
            )
            losses['stow_arm_mean_abs'] += stow_arm_mean_abs
            losses['stow_sample_fraction'] += stow_sample_fraction
            losses['old_approx_kl'] += old_approx_kl
            losses['approx_kl'] += approx_kl
            losses['clipfrac'] += clipfrac
            losses['importance'] += ratio.mean()
            if sym_obs_fn is not None:
                losses['sgma_real_approx_kl'] += real_approx_kl
                losses['sgma_real_clipfrac'] += real_clipfrac
                losses['sgma_mirror_approx_kl'] += mirror_approx_kl
                losses['sgma_mirror_clipfrac'] += mirror_clipfrac
                losses['sgma_mirror_importance'] += mirror_ratio.mean()

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config['max_grad_norm'])
            self.optimizer.step()
            if hasattr(self.policy, 'clamp_logstd'):
                self.policy.clamp_logstd()
            self.optimizer.zero_grad()
            losses['grad_norm'] += grad_norm
            updates += 1
            target_kl = config.get('target_kl')
            stop_kl = real_approx_kl if sym_obs_fn is not None else approx_kl
            if target_kl is not None and stop_kl.item() > target_kl:
                break

        prof.mark(1)
        prof.elapsed(P.TRAIN, 0, 1)

        losses = {k: v.item() / updates for k, v in losses.items()}
        losses.update(sgma_metrics)
        if hasattr(self.policy, 'action_logstd'):
            losses['action_logstd_mean'] = self.policy.action_logstd.mean().item()
            losses['action_logstd_max'] = self.policy.action_logstd.max().item()
            losses['action_std_mean'] = self.policy.action_logstd.exp().mean().item()
        val = val_g.permute(1, 2, 0)
        advantages = adv_g.permute(1, 2, 0)
        y_pred = val.flatten()
        y_true = advantages.flatten() + val.flatten()
        var_y = y_true.var()
        explained_var = torch.nan if var_y == 0 else (1 - (y_true - y_pred).var() / var_y).item()
        losses['explained_variance'] = explained_var
        for g in range(self.num_critics):
            y_pred_g = val[..., g].flatten()
            y_true_g = advantages[..., g].flatten() + y_pred_g
            var_g = y_true_g.var()
            losses[f'explained_variance_{g}'] = (
                torch.nan if var_g == 0 else (1 - (y_true_g - y_pred_g).var() / var_g).item()
            )

        self.losses = losses
        self.epoch += 1

    def log(self):
        P = Profile
        perf = self.profile.read_and_reset()
        logs = {
            'SPS': self.sps * self.world_size,
            'agent_steps': self.global_step * self.world_size,
            'uptime': time.time() - self.start_time,
            'epoch': self.epoch,
            'env': dict(getattr(self, 'env_logs', {})),
            'loss': dict(getattr(self, 'losses', {})),
            'perf': {
                'rollout': perf[P.ROLLOUT],
                'eval_gpu': perf[P.EVAL_GPU],
                'eval_env': perf[P.EVAL_ENV],
                'train': perf[P.TRAIN],
                'train_misc': perf[P.TRAIN_MISC],
                'train_forward': perf[P.TRAIN_FORWARD],
            },
            'util': dict(_C.get_utilization(self.args.get('gpu_id', 0))) if self.gpu else {},
        }
        self.last_log_time = time.time()
        self.last_log_step = self.global_step
        return logs

    eval_log = log

    def save_weights(self, path):
        torch.save(self.policy.state_dict(), path)

    def load_weights(self, path):
        state_dict = torch.load(path, map_location=self.device)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.policy.load_state_dict(state_dict)

    def render(self, env_id=0):
        self._vec.render(env_id)

    def close(self):
        self.vec_obs = None
        self.vec_rewards = None
        self.vec_terminals = None
        self.vec_timeouts = None
        self.vec_critic_obs = None
        self._vec.close()

    @classmethod
    def create_pufferl(cls, args):
        '''Matches _C.create_pufferl(args) interface.'''
        # DDP setup
        if 'LOCAL_RANK' in os.environ:
            world_size = int(os.environ.get('WORLD_SIZE', 1))
            local_rank = int(os.environ['LOCAL_RANK'])
            torch.cuda.set_device(local_rank)
            os.environ['CUDA_VISIBLE_DEVICES'] = str(local_rank)

        args['vec']['num_buffers'] = 1
        vec = _C.create_vec(args, _C.gpu)
        policy = load_policy(args, vec)

        if 'LOCAL_RANK' in os.environ:
            torch.distributed.init_process_group(backend='nccl', world_size=world_size)
            policy = policy.to(local_rank)
            model = torch.nn.parallel.DistributedDataParallel(
                policy, device_ids=[local_rank], output_device=local_rank)
            if hasattr(policy, 'lstm'):
                model.hidden_size = policy.hidden_size
            model.forward_eval = policy.forward_eval
            model.initial_state = policy.initial_state
            policy = model.to(local_rank)

        return cls(args, vec, policy)

def compute_puff_advantage(values, rewards, terminals,
        ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip):
    num_steps, horizon = values.shape
    fn = _C.puff_advantage if values.is_cuda else _C.puff_advantage_cpu
    fn(
        values.data_ptr(), rewards.data_ptr(), terminals.data_ptr(),
        ratio.data_ptr(), advantages.data_ptr(),
        num_steps, horizon,
        gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip)
    return advantages

class Profile:
    '''Matches pufferlib.cu profiling: accumulate ms, report seconds.'''
    ROLLOUT, EVAL_GPU, EVAL_ENV, TRAIN, TRAIN_MISC, TRAIN_FORWARD, NUM = range(7)

    def __init__(self, gpu=True):
        self.accum = [0.0] * Profile.NUM
        self.gpu = gpu
        if gpu:
            self._events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        else:
            self._stamps = [0.0] * 4

    def mark(self, idx):
        if self.gpu:
            self._events[idx].record()
        else:
            self._stamps[idx] = time.perf_counter()

    def elapsed(self, idx, start_ev, end_ev):
        if self.gpu:
            self._events[end_ev].synchronize()
            self.accum[idx] += self._events[start_ev].elapsed_time(self._events[end_ev])
        else:
            self.accum[idx] += (self._stamps[end_ev] - self._stamps[start_ev]) * 1000.0

    def read_and_reset(self):
        out = [v / 1000.0 for v in self.accum]
        self.accum = [0.0] * Profile.NUM
        return out

def load_policy(args, vec):
    import pufferlib.models
    policy_kwargs = args['policy']
    network_cls = getattr(pufferlib.models, args['torch']['network'])
    encoder_cls = getattr(pufferlib.models, args['torch']['encoder'])
    decoder_cls = getattr(pufferlib.models, args['torch']['decoder'])

    network = network_cls(**policy_kwargs)
    encoder = encoder_cls(vec.obs_size, policy_kwargs['hidden_size'])
    decoder = decoder_cls(vec.act_sizes, policy_kwargs['hidden_size'])
    policy = pufferlib.models.Policy(encoder, decoder, network)

    device = 'cuda' if _C.gpu else 'cpu'
    policy = policy.to(device)

    load_id = args['load_id']
    if load_id is not None:
        if args['wandb']:
            import wandb
            artifact = wandb.use_artifact(f'{load_id}:latest')
            data_dir = artifact.download()
            path = f'{data_dir}/{max(os.listdir(data_dir))}'
        else:
            raise ValueError('load_id requires --wandb')

        state_dict = torch.load(path, map_location=device)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        policy.load_state_dict(state_dict)

    load_path = args['load_model_path']
    if load_path == 'latest':
        pattern = os.path.join(args['checkpoint_dir'], args['env_name'], '**', '*.bin')
        candidates = glob.glob(pattern, recursive=True)
        load_path = max(candidates, key=os.path.getctime)

    if load_path is not None:
        state_dict = torch.load(load_path, map_location=device)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        policy.load_state_dict(state_dict)

    return policy
