import os
import math
import torch
import pickle
import numpy as np
import networkx as nx
from tqdm import tqdm
from torch.utils.data import Dataset

def anorm(p1,p2): 
    NORM = math.sqrt((p1[0]-p2[0])**2+ (p1[1]-p2[1])**2)
    if NORM ==0:
        return 0
    return 1/(NORM)

# Prepend a one-based timestep index to each pedestrian's features.
def loc_pos(seq_):
    obs_len = seq_.shape[0]
    num_ped = seq_.shape[1]
    pos_seq = np.arange(1, obs_len + 1)
    pos_seq = pos_seq[:, np.newaxis, np.newaxis]
    pos_seq = pos_seq.repeat(num_ped, axis=1)
    result = np.concatenate((pos_seq, seq_), axis=-1)
    return result

# Build the trajectory graph with optional temporal position encoding.
def seq_to_graph(seq_, seq_rel, norm_lap_matr=True, pos_enc=False):
    seq_ = seq_.squeeze()
    seq_rel = seq_rel.squeeze()
    seq_len = seq_.shape[2]
    max_nodes = seq_.shape[0]
    V = np.zeros((seq_len,max_nodes,2))
    A = np.zeros((seq_len,max_nodes,max_nodes))
    for s in range(seq_len):
        step_ = seq_[:,:,s]
        step_rel = seq_rel[:,:,s]
        for h in range(len(step_)): 
            V[s,h,:] = step_rel[h]
            A[s,h,h] = 1
            for k in range(h+1,len(step_)):
                l2_norm = anorm(step_rel[h],step_rel[k])
                A[s,h,k] = l2_norm
                A[s,k,h] = l2_norm
        if norm_lap_matr: 
            G = nx.from_numpy_array(A[s,:,:])
            A[s,:,:] = nx.normalized_laplacian_matrix(G).toarray()
            
    # Prepend the timestep index to V when requested.
    if pos_enc:
        V = loc_pos(V)
    return torch.from_numpy(V).type(torch.float),\
           torch.from_numpy(A).type(torch.float)

def poly_fit(traj, traj_len, threshold):
    """
    Input:
    - traj: Numpy array of shape (2, traj_len)
    - traj_len: Len of trajectory
    - threshold: Minimum error to be considered for non linear traj
    Output:
    - int: 1 -> Non Linear 0-> Linear
    """
    t = np.linspace(0, traj_len - 1, traj_len)
    res_x = np.polyfit(t, traj[0, -traj_len:], 2, full=True)[1]
    res_y = np.polyfit(t, traj[1, -traj_len:], 2, full=True)[1]
    if res_x + res_y >= threshold:
        return 1.0
    else:
        return 0.0
    
def read_file(_path, delim='\t'):
    data = []
    if delim == 'tab':
        delim = '\t'
    elif delim == 'space':
        delim = ' '
    with open(_path, 'r') as f:
        for line in f:
            line = line.strip().split(delim)
            line = [float(i) for i in line]
            data.append(line)
    return np.asarray(data)

class TrajectoryDataset(Dataset):
    """Dataloader for Trajectory datasets with caching."""
    def __init__(
        self, data_dir, obs_len=8, pred_len=8, skip=1, threshold=0.002,
        min_ped=1, delim='\t', norm_lap_matr=True
    ):
        """
        Args:
        - data_dir: Directory containing dataset files in the format
          <frame_id> <ped_id> <x> <y>
        - obs_len: Number of time-steps in input trajectories
        - pred_len: Number of time-steps in output trajectories
        - skip: Number of frames to skip while making the dataset
        - threshold: Minimum error to be considered for non linear traj
        - min_ped: Minimum number of pedestrians that should be in a sequence
        - delim: Delimiter in the dataset files
        - norm_lap_matr: Whether to normalize Laplacian matrix
        """
        super(TrajectoryDataset, self).__init__()
        self.data_dir = data_dir
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.skip = skip
        self.seq_len = obs_len + pred_len
        self.delim = delim
        self.norm_lap_matr = norm_lap_matr
        cache_filename = f"processed_obs{obs_len}_pred{pred_len}.pkl"
        cache_path = os.path.join(data_dir, cache_filename)
        if os.path.exists(cache_path):
            self._load_cache(cache_path)
        else:
            self._process_data(threshold, min_ped)
            self._save_cache(cache_path)

    def _process_data(self, threshold, min_ped):
        """Process the raw trajectories and store the results as instance attributes."""
        all_files = os.listdir(self.data_dir)
        all_files = [os.path.join(self.data_dir, _path) for _path in all_files]

        num_peds_in_seq = []
        seq_list = []
        seq_list_rel = []
        loss_mask_list = []
        non_linear_ped = []
        self.max_peds_in_frame = 0

        for path in all_files:
            data = read_file(path, delim=self.delim)
            frames = np.unique(data[:, 0]).tolist()
            frame_data = []
            for frame in frames:
                frame_data.append(data[frame == data[:, 0], :])
            num_sequences = int(
                math.ceil((len(frames) - self.seq_len + 1) / self.skip))
            for idx in range(0, num_sequences * self.skip + 1, self.skip):
                curr_seq_data = np.concatenate(
                    frame_data[idx:idx + self.seq_len], axis=0)
                peds_in_curr_seq = np.unique(curr_seq_data[:, 1])
                self.max_peds_in_frame = max(self.max_peds_in_frame, len(peds_in_curr_seq))
                curr_seq_rel = np.zeros((len(peds_in_curr_seq), 2, self.seq_len))
                curr_seq = np.zeros((len(peds_in_curr_seq), 2, self.seq_len))
                curr_loss_mask = np.zeros((len(peds_in_curr_seq), self.seq_len))
                num_peds_considered = 0
                _non_linear_ped = []
                for _, ped_id in enumerate(peds_in_curr_seq):
                    curr_ped_seq = curr_seq_data[curr_seq_data[:, 1] == ped_id, :]
                    curr_ped_seq = np.around(curr_ped_seq, decimals=4)
                    pad_front = frames.index(curr_ped_seq[0, 0]) - idx
                    pad_end = frames.index(curr_ped_seq[-1, 0]) - idx + 1
                    if pad_end - pad_front != self.seq_len:
                        continue
                    curr_ped_seq = np.transpose(curr_ped_seq[:, 2:])
                    
                    # Make coordinates relative
                    rel_curr_ped_seq = np.zeros(curr_ped_seq.shape)
                    rel_curr_ped_seq[:, 1:] = curr_ped_seq[:, 1:] - curr_ped_seq[:, :-1]
                    _idx = num_peds_considered
                    curr_seq[_idx, :, pad_front:pad_end] = curr_ped_seq
                    curr_seq_rel[_idx, :, pad_front:pad_end] = rel_curr_ped_seq
                    _non_linear_ped.append(
                        poly_fit(curr_ped_seq, self.pred_len, threshold))
                    curr_loss_mask[_idx, pad_front:pad_end] = 1
                    num_peds_considered += 1
                if num_peds_considered > min_ped:
                    non_linear_ped += _non_linear_ped
                    num_peds_in_seq.append(num_peds_considered)
                    loss_mask_list.append(curr_loss_mask[:num_peds_considered])
                    seq_list.append(curr_seq[:num_peds_considered])
                    seq_list_rel.append(curr_seq_rel[:num_peds_considered])
        self.num_seq = len(seq_list)
        seq_list = np.concatenate(seq_list, axis=0)
        seq_list_rel = np.concatenate(seq_list_rel, axis=0)
        loss_mask_list = np.concatenate(loss_mask_list, axis=0)
        non_linear_ped = np.asarray(non_linear_ped)

        # Convert numpy -> Torch Tensor
        self.obs_traj = torch.from_numpy(
            seq_list[:, :, :self.obs_len]).type(torch.float)
        self.pred_traj = torch.from_numpy(
            seq_list[:, :, self.obs_len:]).type(torch.float)
        self.obs_traj_rel = torch.from_numpy(
            seq_list_rel[:, :, :self.obs_len]).type(torch.float)
        self.pred_traj_rel = torch.from_numpy(
            seq_list_rel[:, :, self.obs_len:]).type(torch.float)
        self.loss_mask = torch.from_numpy(loss_mask_list).type(torch.float)
        self.non_linear_ped = torch.from_numpy(non_linear_ped).type(torch.float)
        cum_start_idx = [0] + np.cumsum(num_peds_in_seq).tolist()
        self.seq_start_end = [
            (start, end)
            for start, end in zip(cum_start_idx, cum_start_idx[1:])
        ]

        # Convert to Graphs
        self.v_obs = []
        self.A_obs = []
        self.v_pred = []
        self.A_pred = []
        print("Processing Data .....")
        pbar = tqdm(total=len(self.seq_start_end))
        for ss in range(len(self.seq_start_end)):
            pbar.update(1)
            start, end = self.seq_start_end[ss]
            
            # Include timestep indices in the observed features.
            v_, a_ = seq_to_graph(
                self.obs_traj[start:end, :],
                self.obs_traj_rel[start:end, :],
                self.norm_lap_matr,
                pos_enc=True
            )
            self.v_obs.append(v_.clone())
            self.A_obs.append(a_.clone())
            
            # Keep only displacements in the prediction targets.
            v_, a_ = seq_to_graph(
                self.pred_traj[start:end, :],
                self.pred_traj_rel[start:end, :],
                self.norm_lap_matr,
                pos_enc=False
            )
            self.v_pred.append(v_.clone())
            self.A_pred.append(a_.clone())
        pbar.close()

    def _save_cache(self, cache_path):
        cache_data = {
            'obs_traj': self.obs_traj,
            'pred_traj': self.pred_traj,
            'obs_traj_rel': self.obs_traj_rel,
            'pred_traj_rel': self.pred_traj_rel,
            'non_linear_ped': self.non_linear_ped,
            'loss_mask': self.loss_mask,
            'v_obs': self.v_obs,
            'v_pred': self.v_pred,
            'A_obs': self.A_obs,
            'A_pred': self.A_pred,
            'seq_start_end': self.seq_start_end,
            'max_peds_in_frame': self.max_peds_in_frame,
            'num_seq': self.num_seq,
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"Cache saved to {cache_path}")

    def _load_cache(self, cache_path):
        with open(cache_path, 'rb') as f:
            cache_data = pickle.load(f)
        self.obs_traj = cache_data['obs_traj']
        self.pred_traj = cache_data['pred_traj']
        self.obs_traj_rel = cache_data['obs_traj_rel']
        self.pred_traj_rel = cache_data['pred_traj_rel']
        self.non_linear_ped = cache_data['non_linear_ped']
        self.loss_mask = cache_data['loss_mask']
        self.v_obs = cache_data['v_obs']
        self.v_pred = cache_data['v_pred']
        self.A_obs = cache_data['A_obs']
        self.A_pred = cache_data['A_pred']
        self.seq_start_end = cache_data['seq_start_end']
        self.max_peds_in_frame = cache_data['max_peds_in_frame']
        self.num_seq = cache_data['num_seq']
        print(f"Loaded cached data from {cache_path}")

    def __len__(self):
        return self.num_seq

    def __getitem__(self, idx):
        start, end = self.seq_start_end[idx]
        return (
            self.obs_traj[start:end],
            self.pred_traj[start:end],
            self.obs_traj_rel[start:end],
            self.pred_traj_rel[start:end],
            self.non_linear_ped[start:end],
            self.loss_mask[start:end],
            self.v_obs[idx],
            self.v_pred[idx],
            self.A_obs[idx],
            self.A_pred[idx],
        )