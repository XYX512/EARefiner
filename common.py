import torch
import torch.nn as nn
from utils import *
from torch.nn import Module
from transformer import TransformerBlock

###################################  obs trajectory encoder  ##################################

class Obs_Encoder(Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.temporal_encoder = Temperal_Encoder(in_c=4, hidden_size=hidden_size)
        self.spatial_encoder = GraphConvolution(hidden_size, hidden_size)
        self.obs2pred = Conv_Decoder(hidden_size)
        self.obs_gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, obs_traj, A):
        temporal_encoding = self.temporal_encoder(obs_traj.permute(1, 2, 0))
        spatial_encoding = self.spatial_encoder(temporal_encoding[:, -1, :], A[-1, :, :])
        temporal_spatial_encoding = temporal_encoding[:, -1, :] + torch.tanh(spatial_encoding)
        temporal_encoding_obs2pred = self.obs2pred(temporal_encoding)
        output, _ = self.obs_gru(temporal_encoding_obs2pred.transpose(0, 1), temporal_spatial_encoding.unsqueeze(0))
        return output

##################################  coarse trajectory encoder  ################################

class Coarse_Encoder(Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        self.temporal_attn = TransformerBlock(embed_size=self.hidden_size, heads=4, batch_first=True, need_pe=True)
        self.spatial_attn = TransformerBlock(embed_size=self.hidden_size, heads=4, batch_first=False)
    
    def forward(self, coarse_traj):
        mask = cal_adj_mask(coarse_traj)
        coarse_embedding = self.mlp(coarse_traj.reshape(-1, 12, 2))
        temporal_encoding = self.temporal_attn(coarse_embedding, coarse_embedding)
        coarse_embedding_reshape = coarse_embedding.view(20, -1, 12, self.hidden_size).permute(1, 0, 2, 3).reshape(-1, 20*12, self.hidden_size)
        spatial_encoding = self.spatial_attn(coarse_embedding_reshape, coarse_embedding_reshape, mask.repeat(4, 1, 1))
        spatial_encoding = spatial_encoding.view(-1, 20, 12, self.hidden_size).transpose(0, 1).reshape(-1, 12, self.hidden_size)
        return temporal_encoding + spatial_encoding

##########################################   Unet  ############################################

class SpatioTemporal_DiT(nn.Module):
    def __init__(self, args, point_dim=2):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.pred_len = args.pred_len
        # Project the noisy trajectory x_T and coarse prediction x_1 into latent space.
        self.xT_proj = nn.Linear(point_dim, self.hidden_size)
        self.x1_proj = nn.Linear(point_dim, self.hidden_size)
        self.time_embed = TimeEmbedding(self.hidden_size)
        # Stack six spatiotemporal blocks.
        self.blocks = nn.ModuleList([
            Performance_DiTBlock(self.hidden_size, heads=8) for _ in range(6)
        ])
        self.final_norm = nn.LayerNorm(self.hidden_size)
        self.out_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.GELU(),
            nn.Linear(self.hidden_size // 2, point_dim)
        )

    def forward(self, x_T, beta, condition, pred_hatx0):
        # x_T, pred_hatx0: [20*N, 12, 2] condition: [20*N, 12, 128] beta: [20*N]
        B, T, _ = x_T.shape
        M = 20
        N = B // M
        # Embed the diffusion timestep for each mode and pedestrian [20*N, hidden_size].
        t_emb = self.time_embed(beta.view(B, 1)).squeeze(1)
        # Add the projected coarse trajectory to the noisy trajectory embedding.
        x = self.xT_proj(x_T) + self.x1_proj(pred_hatx0)
        # Apply the spatiotemporal blocks in sequence.
        for block in self.blocks:
            x = block(x, condition, t_emb, M, N, T)
        # Project the hidden features to the predicted noise.
        x = self.final_norm(x)
        out = self.out_proj(x)
        return out