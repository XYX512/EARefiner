import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def cal_adj_mask(traj):
    traj = traj.permute(0, 2, 1, 3)
    traj = traj.reshape(20*12, -1, 2)
    distance = traj.unsqueeze(-2) - traj.unsqueeze(-3)
    o_distance = torch.norm(distance, dim=-1)
    return o_distance > 10

def initialize_weights(modules):
    for m in modules:
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d) :
            nn.init.constant_(m.weight, 1)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    torch.nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    torch.nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    param.data.fill_(0)
        else:
            print(m, "************")

class Temperal_Encoder(nn.Module):
    """Construct the sequence model"""
    def __init__(self,in_c, hidden_size):
        super(Temperal_Encoder, self).__init__()
        self.hidden_size = hidden_size
        self.conv1d=nn.Conv1d(in_c, self.hidden_size, kernel_size=3, stride=1, padding=1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_size, nhead = 8, dim_feedforward=self.hidden_size, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers = 3)
        self.mlp1 = MLP1(self.hidden_size)
        self.mlp = MLP1(self.hidden_size)
        initialize_weights(self.conv1d.modules())

    def forward(self, x):
        self.x_dense=self.conv1d(x).permute(0, 2, 1)
        self.x_dense=self.mlp1(self.x_dense) + self.x_dense
        output = self.transformer_encoder(self.x_dense) + self.x_dense
        self.x_endoced = self.mlp(output) + output
        return self.x_endoced
    
class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def extra_repr(self):
        return f'{self.in_features} -> {self.out_features}'

    def forward(self, input, laplacian):
        support = torch.mm(input, self.weight)
        output = torch.spmm(laplacian, support)
        return output
    
class Conv_Decoder(nn.Module):
    def __init__(self, hidden_size):
        super(Conv_Decoder, self).__init__()
        self.hidden_size = hidden_size
        self.n_tcns = 6
        self.dropout = 0.1
        # The TCNs expect input of shape [T, N, C].
        self.tcns = nn.ModuleList()
        self.tcns.append(nn.Sequential(
            nn.Conv2d(8, 12, (1, 3), padding=(0, 1)),
            nn.PReLU()
        ))
        for j in range(1, self.n_tcns):
            self.tcns.append(nn.Sequential(
                nn.Conv2d(12, 12, (1, 3), padding=(0, 1)),
                nn.PReLU()
        ))

    def forward(self,x_encoded):
        tcn_out = self.tcns[0](x_encoded.transpose(0, 1))
        for k in range(1, self.n_tcns):
            tcn_out = F.dropout(self.tcns[k](tcn_out) + tcn_out, p=self.dropout)
        return tcn_out
    
class MLP1(nn.Module):
    def __init__(self, hidden_size, out_features=None):
        super(MLP1, self).__init__()
        if out_features is None:
            out_features = hidden_size
        self.linear = nn.Linear(hidden_size, out_features)
        self.layer_norm = LayerNorm(out_features)

    def forward(self, hidden_states):
        hidden_states = self.linear(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = F.relu(hidden_states)
        return hidden_states
    
class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
    
class TimeEmbedding(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, t):
        return self.mlp(t)

class Performance_DiTBlock(nn.Module):
    """
    Apply temporal self-attention for smoothing, spatial self-attention for collision avoidance, and cross-attention for conditioning.
    """
    def __init__(self, hidden_size=128, heads=8):
        super().__init__()
        # Smooth each trajectory over time.
        self.temp_attn = nn.MultiheadAttention(hidden_size, heads, batch_first=True)
        # Model interactions between pedestrians during sampling.
        self.spat_attn = nn.MultiheadAttention(hidden_size, heads, batch_first=True)
        # Incorporate conditioning features.
        self.cross_attn = nn.MultiheadAttention(hidden_size, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.norm4 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size)
        )
        # Use AdaLN-Zero to modulate features at each diffusion timestep.
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        # Start with zero modulation so the gated residual branches initially act as identity mappings.
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, condition, t_emb, M, N, T):
        # Compute timestep-dependent shifts, scales, and gates.
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).unsqueeze(1).chunk(6, dim=-1)
        # Attend over time within each trajectory.
        norm_x = self.norm1(x) * (1 + scale_msa) + shift_msa
        temp_out, _ = self.temp_attn(norm_x, norm_x, norm_x)
        x = x + gate_msa * temp_out
        # Reshape to [M*T, N, hidden_size] so pedestrians interact within each mode and timestep.
        x_spat = x.reshape(M, N, T, -1).permute(0, 2, 1, 3).reshape(M * T, N, -1)
        norm_x_spat = self.norm2(x_spat)
        spat_out, _ = self.spat_attn(norm_x_spat, norm_x_spat, norm_x_spat)
        # Restore the shape [M*N, T, hidden_size].
        spat_out = spat_out.reshape(M, T, N, -1).permute(0, 2, 1, 3).reshape(M * N, T, -1)
        x = x + spat_out
        # Query the fused conditioning features with cross-attention.
        norm_x_cross = self.norm3(x)
        cross_out, _ = self.cross_attn(query=norm_x_cross, key=condition, value=condition)
        x = x + cross_out
        # MLP
        norm_x_mlp = self.norm4(x) * (1 + scale_mlp) + shift_mlp
        mlp_out = self.mlp(norm_x_mlp)
        x = x + gate_mlp * mlp_out
        return x