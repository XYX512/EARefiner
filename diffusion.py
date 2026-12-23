import torch
import numpy as np
import torch.nn.functional as F
from common import *
from torch.nn import Module
from transformer import TransformerBlock
from dpm_solver import NoiseScheduleVP, model_wrapper, DPM_Solver

class VarianceSchedule(Module):
    def __init__(self, num_steps=None, keep_steps=None, beta_1=None, beta_T=None):
        super().__init__()
        self.keep_steps = keep_steps if keep_steps is not None else num_steps
        betas = torch.linspace(beta_1, beta_T, steps=num_steps).cuda()
        betas_flip = torch.cat([betas[:int(num_steps/2)], torch.flip(betas[:int(num_steps/2)], dims=[0])])
        self.sigma_sq = torch.cumsum(betas_flip, dim=0)
        self.constant = self.sigma_sq[-1].clone()
        self.mu_x0, self.mu_x1, self.std = self.compute_gaussian_product_coef(self.sigma_sq, self.constant)

    def compute_gaussian_product_coef(self, sigma1_sq, conserved):
        sigma2_sq = conserved - sigma1_sq
        coef1 = sigma2_sq / conserved
        coef2 = sigma1_sq / conserved
        std = torch.sqrt(sigma1_sq * sigma2_sq / conserved)
        return coef1[:self.keep_steps], coef2[:self.keep_steps], std[:self.keep_steps]
    
class DiffusionTraj(Module):
    def __init__(self, args, point_dim):
        super().__init__()
        self.point_dim = point_dim
        self.sample_approach = args.sample_approach
        self.sample_step = args.sample_step
        self.hidden_size = args.hidden_size
        self.std_scale = args.std_scale
        if args.dataset == 'univ':
            self.t_start = 0.8
        else:
            self.t_start = args.t_start
        self.var_sched = VarianceSchedule(
            num_steps=302,
            keep_steps=300,
            beta_1=1e-3,
            beta_T=3e-2,
            )
        self.obs_encoder = Obs_Encoder(hidden_size=self.hidden_size)
        self.coarse_encoder = Coarse_Encoder(hidden_size=self.hidden_size)
        self.feature_fusion = TransformerBlock(self.hidden_size, heads=4, batch_first=True)
        self.net = SpatioTemporal_DiT(args, point_dim=2)

    def uniform_sample_t(self, batch_size):
        ts = np.random.choice(np.arange(0, self.var_sched.keep_steps), batch_size)
        return ts.tolist()
    
    def get_loss(self, x_0, obs_mix, A_obs, x_1, t=None):
        # Fuse the observed history and coarse predictions for conditioning.
        obs_encoding = self.obs_encoder(obs_mix, A_obs).repeat(20, 1, 1)
        coarse_encoding = self.coarse_encoder(x_1)
        condition = self.feature_fusion(obs_encoding, coarse_encoding)
        # Prepare the coarse trajectories and Gaussian noise.
        x_1 = x_1.reshape(-1, 12, 2) 
        e_rand = torch.randn_like(x_0).cuda() * self.std_scale
        # Sample a diffusion timestep for each example unless supplied.
        batch_size, _, _ = x_0.size()
        if t == None:
            t = self.uniform_sample_t(batch_size)
        # Normalize the timesteps for conditioning.
        beta = torch.tensor(t).cuda() / self.var_sched.keep_steps
        # Combine the target, coarse prediction, and noise in the forward process.
        c0 = self.var_sched.mu_x0[t].view(-1, 1, 1)
        c1 = self.var_sched.mu_x1[t].view(-1, 1, 1)
        c2 = self.var_sched.std[t].view(-1, 1, 1)
        x_T = c0 * x_0 + c1 * x_1 + c2 * e_rand
        # Predict the noise and compute the mean squared error.
        e_theta = self.net(x_T, beta=beta, condition=condition, pred_hatx0=x_1)
        loss = F.mse_loss(e_theta, e_rand, reduction='mean')
        return loss

    def sample(self, num_points, obs_mix, A_obs, x_1, ret_traj=False):
        # Fuse the observed history and coarse predictions for conditioning.
        obs_encoding = self.obs_encoder(obs_mix, A_obs).repeat(20, 1, 1, 1).reshape(-1, 12, self.hidden_size)
        coarse_encoding = self.coarse_encoder(x_1)
        condition = self.feature_fusion(obs_encoding, coarse_encoding)
        # Initialize the sampler with the coarse predictions.
        num_ped = x_1.size(1)
        x_1 = x_1.reshape(-1, num_points, self.point_dim)
        x_T = x_1.clone()
        # Run the selected sampler.
        if self.sample_approach == 'ddim':
            traj_list = []
            dict_start = self.var_sched.keep_steps - 1
            traj = {dict_start: x_T}
            stride = int(self.var_sched.keep_steps / self.sample_step)
            for t in range(dict_start, -1, -stride):
                x_t = traj[t]
                t_next = max(0, t - stride)
                c0 = self.var_sched.mu_x0[t]
                c1 = self.var_sched.mu_x1[t]
                c2 = self.var_sched.std[t]
                c0_next = self.var_sched.mu_x0[t_next]
                c1_next = self.var_sched.mu_x1[t_next]
                c2_next = self.var_sched.std[t_next]
                beta = torch.ones([x_1.size(0)]).cuda() * t / self.var_sched.keep_steps
                e_theta = self.net(x_t, beta=beta, condition=condition, pred_hatx0=x_1)
                x0_t = (x_t - c1 * x_1 - c2 * e_theta) / c0
                x_next = c0_next * x0_t + c1_next * x_1 + c2_next * e_theta
                traj[t_next] = x_next.detach()
                if t - stride <= 0:
                    break
                if not ret_traj:
                    del traj[t]
            if ret_traj: 
                pass
            else:
                traj_list.append(traj[t_next])
            return traj_list[0].view(-1, num_ped, 12, 2)
        elif self.sample_approach == 'dpm-solver':
            noise_schedule = NoiseScheduleVP(
                schedule='discrete', 
                sigma=self.var_sched.sigma_sq,
                constant=self.var_sched.constant,
                timesteps=self.var_sched.keep_steps
                )
            model_fn = model_wrapper(
                self.net,
                noise_schedule,
                model_type="noise",
                model_kwargs={'pred_hatx0': x_1},
                guidance_type="classifier-free",
                condition=condition,
                guidance_scale=1.0,
            )
            dpm_solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver")
            x_sample = dpm_solver.sample(
                x=x_T,
                hatx0=x_1,
                steps=self.sample_step,
                order=2,
                skip_type="logSNR",
                method="multistep",
                t_start=self.t_start,
            )
            return x_sample.view(-1, num_ped, 12, 2)