import torch
import random
import warnings
from model import *
from metrics import *
from dataloader import *
from tqdm import tqdm
from diffusion import DiffusionTraj
from torch.utils.data import DataLoader
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

rdseed = 4

class Processor():
    def __init__(self, args):
        self.args = args
        dset_train = TrajectoryDataset(args.data_dir + '/train/', obs_len=args.obs_len, pred_len=args.pred_len, skip=1)
        self.loader_train = DataLoader(dset_train, batch_size=1, shuffle=True, num_workers=0)
        dset_val = TrajectoryDataset(args.data_dir + '/val/', obs_len=args.obs_len, pred_len=args.pred_len, skip=1)
        self.loader_val = DataLoader(dset_val, batch_size=1, shuffle=False, num_workers=1)
        dset_test = TrajectoryDataset(args.data_dir + '/test/', obs_len=args.obs_len, pred_len=args.pred_len, skip=1)
        self.loader_test = DataLoader(dset_test, batch_size=1, shuffle=False, num_workers=1)
        self.net = TrajectoryModel(embedding_dims=64, number_gcn_layers=1, dropout=0.1, obs_len=args.obs_len, pred_len=args.pred_len, n_tcn=5).cuda()
        if args.ifDiffusion:
            self.diff_refiner = DiffusionTraj(args=args, point_dim=2).cuda()
        self.load_model()
        if self.args.phase == 'train':
            self.set_optimizer()
        if self.args.phase == 'train' and not self.args.ifDiffusion:
            self.net_file = open(os.path.join(self.args.basemodel_dir, 'net.txt'), 'w')
            self.net_file.write(str(self.net))
            self.net_file.close()
            self.log_file_curve = open(os.path.join(self.args.basemodel_dir, 'log_curve.txt'), 'w')
        elif self.args.phase == 'train' and self.args.ifDiffusion:
            self.net_file = open(os.path.join(self.args.diffmodel_dir, 'net_diff.txt'), 'w')
            self.net_file.write(f"Baseline:\n{self.net}\n\n")
            self.net_file.write(f"Diffusion Refiner:\n{self.diff_refiner}\n")
            self.net_file.close()
            self.log_file_curve = open(os.path.join(self.args.diffmodel_dir, 'log_curve_diff.txt'), 'w')

    def load_model(self):
        # load base model
        if self.args.phase == 'test' or self.args.ifDiffusion:
            self.args.model_save_path = self.args.basemodel_dir + 'PCHGCN.pth'
            if os.path.isfile(self.args.model_save_path):
                checkpoint = torch.load(self.args.model_save_path, map_location='cuda:' + self.args.gpu)
                self.net.load_state_dict(checkpoint)
            else:
                raise ValueError('No checkpoint found at', self.args.model_save_path)
        # load diff model
        if self.args.phase == 'test' and self.args.ifDiffusion:
            self.args.model_save_path_diff = self.args.diffmodel_dir + 'PCHGCN_diff.pth'
            if os.path.isfile(self.args.model_save_path_diff):
                checkpoint = torch.load(self.args.model_save_path_diff, map_location='cuda:' + self.args.gpu)
                self.diff_refiner.load_state_dict(checkpoint)
            else:
                raise ValueError('No checkpoint found at', self.args.model_save_path_diff)

    def set_optimizer(self):
        if self.args.ifDiffusion:
            self.optimizer = torch.optim.Adam(self.diff_refiner.parameters(), lr=self.args.lr)
            if self.args.use_lrschd:
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optimizer, T_max=self.args.num_epochs, eta_min=self.args.eta_min)
        else:
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
            if self.args.use_lrschd:
                self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=self.args.milestones, gamma=0.5)

    def save_model(self):
        # save base model
        if not self.args.ifDiffusion: 
            model_path = self.args.basemodel_dir + 'PCHGCN.pth'
            torch.save(self.net.state_dict(), model_path, _use_new_zipfile_serialization=False)
        # save diff model
        elif self.args.ifDiffusion: 
            model_path_diff = self.args.diffmodel_dir + 'PCHGCN_diff.pth'
            torch.save(self.diff_refiner.state_dict(), model_path_diff, _use_new_zipfile_serialization=False)

    def playtrain(self):
        print('Start training')
        last_test_sum = float('inf')
        for epoch in range(0, self.args.num_epochs):
            train_loss = self.train_epoch(epoch_num=epoch)
            if self.args.use_lrschd:
                self.scheduler.step()
            if (epoch + 1) % 2 == 0:
                ADE, FDE = self.val_epoch(epoch_num=epoch)
                if ADE + FDE < last_test_sum: 
                    self.save_model()
                    last_test_sum = ADE + FDE
                    self.log_file_curve.write('epoch: {}, train_loss={:.5f}, ADE={:.3f}, FDE={:.3f}, best_epoch: {}\n'.
                                            format(epoch + 1, train_loss, ADE, FDE, epoch + 1))
                else:
                    self.log_file_curve.write('epoch: {}, train_loss={:.5f}, ADE={:.3f}, FDE={:.3f}\n'.
                                            format(epoch + 1, train_loss, ADE, FDE))
                self.log_file_curve.flush()
        print('End training')

    def playtest(self):
        print('Start testing')
        ade, fde = self.test_epoch()
        print('Set: {}, ADE: {:.5f}, FDE: {:.5f}'.format(self.args.dataset, ade, fde))
        print('End testing')

    def train_epoch(self, epoch_num=None):
        # Set the training and evaluation modes. 
        if not self.args.ifDiffusion:
            self.net.train()
        elif self.args.ifDiffusion:
            self.net.eval()
            self.diff_refiner.train()
        # Initialize the loss accumulator and sample counter.
        loss_batch = 0
        batch_count = 0
        # Configure the training progress bar.
        current_lr = self.optimizer.param_groups[0]['lr']
        desc_str = f"Epoch-{epoch_num + 1} | LR: {current_lr:.5e} | Train"
        batch_iterator = tqdm(enumerate(self.loader_train), desc=desc_str, leave=False, ncols=100, total=len(self.loader_train))
        # Clear gradients before the first sample of the epoch.
        self.optimizer.zero_grad()
        # Iterate over the training samples.
        for _, batch in batch_iterator:
            # Count processed samples.
            batch_count += 1
            # Move the batch to the GPU.
            batch = [tensor.cuda() for tensor in batch]
            # Unpack the batch.
            traj_obs_abs, traj_gt_abs, _, _, _, _, traj_obs_rel, traj_gt_rel, A_obs, _ = batch
            # Prepare the baseline inputs.
            identity_spatial = torch.ones((traj_obs_rel.shape[1], traj_obs_rel.shape[2], traj_obs_rel.shape[2]), device='cuda') * torch.eye(traj_obs_rel.shape[2], device='cuda')
            identity_temporal = torch.ones((traj_obs_rel.shape[2], traj_obs_rel.shape[1], traj_obs_rel.shape[1]), device='cuda') * torch.eye(traj_obs_rel.shape[1], device='cuda')
            identity = [identity_spatial, identity_temporal]
            CVM = traj_obs_rel[:, -1:, :, 1:]
            # Run a forward pass for every sample.
            if self.args.ifDiffusion:
                # Get each pedestrian's last observed position.
                last_point = traj_obs_abs[0, :, :, -1]
                # Construct x_0 from the ground truth for all 20 modes.
                gt_shifted = (traj_gt_abs.squeeze(0).permute(0, 2, 1) - last_point.unsqueeze(1)).repeat(20, 1, 1)
                # Center each observed trajectory on its last position.
                traj_obs_abs_shifted = traj_obs_abs.squeeze(0).permute(2, 0, 1) - last_point
                # Concatenate centered positions and observed displacements.
                obs_mix = torch.cat([traj_obs_abs_shifted, traj_obs_rel[:, :, :, 1:].squeeze(0)], dim=-1)
                # Predict coarse displacements with the frozen baseline.
                with torch.no_grad():
                    traj_pred_rel = self.net(traj_obs_rel, identity, traj_obs_abs) + CVM
                # Integrate displacements to recover absolute positions.
                traj_pred_abs = traj_pred_rel.cumsum(dim=1) + last_point.unsqueeze(0)
                # Compute the diffusion refiner's noise prediction loss.
                current_loss = self.diff_refiner.get_loss(gt_shifted, obs_mix, A_obs.squeeze(), (traj_pred_abs.transpose(1, 2) - last_point.unsqueeze(1)))
            else:
                traj_pred_rel = self.net(traj_obs_rel, identity, traj_obs_abs)
                traj_pred_rel = traj_pred_rel.squeeze()
                traj_gt_rel = traj_gt_rel.squeeze()
                current_loss = bivariate_loss(traj_pred_rel, traj_gt_rel, CVM)
            # Scale the loss by the effective batch size.
            loss = current_loss / self.args.batch_size
            # Accumulate gradients now so the computation graph can be freed.
            loss.backward()
            # Record the unscaled loss for logging.
            loss_batch += current_loss.item()
            # Update after a full batch or the last sample of the epoch.
            if batch_count % self.args.batch_size == 0 or batch_count == len(self.loader_train):
                # Clip gradients if requested.
                if self.args.clip_grad is not None:
                    if self.args.ifDiffusion:
                        torch.nn.utils.clip_grad_norm_(self.diff_refiner.parameters(), self.args.clip_grad)
                    else:
                        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.args.clip_grad)
                # Update the model weights.
                self.optimizer.step()
                # Clear gradients before accumulating the next batch.
                self.optimizer.zero_grad()
        return loss_batch / batch_count
    
    def val_epoch(self, epoch_num=0):

        rng_state = torch.random.get_rng_state()
        np_rng_state = np.random.get_state()
        random_state = random.getstate()
        torch.manual_seed(rdseed)
        np.random.seed(rdseed)
        random.seed(rdseed)

        self.net.eval()
        if self.args.ifDiffusion:
            self.diff_refiner.eval()
        ade_all, fde_all = [], []
        current_lr = self.optimizer.param_groups[0]['lr']
        desc_str = f"Epoch-{epoch_num + 1} | LR: {current_lr:.5e} | Val"
        batch_iterator = tqdm(enumerate(self.loader_test, start=1), desc=desc_str, leave=False, ncols=100, total=len(self.loader_test))
        with torch.no_grad():
            for _, batch in batch_iterator:
                ade_stack, fde_stack = [], []
                batch = [tensor.cuda() for tensor in batch]
                traj_obs_abs, traj_gt_abs, _, _, _, _, traj_obs_rel, _, A_obs, _ = batch
                identity_spatial = (torch.ones((traj_obs_rel.shape[1], traj_obs_rel.shape[2], traj_obs_rel.shape[2])) * torch.eye(traj_obs_rel.shape[2])).cuda()
                identity_temporal = (torch.ones((traj_obs_rel.shape[2], traj_obs_rel.shape[1], traj_obs_rel.shape[1])) * torch.eye(traj_obs_rel.shape[1])).cuda()
                identity = [identity_spatial, identity_temporal]
                traj_pred_rel = self.net(traj_obs_rel, identity, traj_obs_abs) + traj_obs_rel[:, -1:, :, 1:]
                last_point = traj_obs_abs[0, :, :, -1]
                traj_pred_abs = traj_pred_rel.cumsum(dim=1) + last_point.unsqueeze(0)
                if self.args.ifDiffusion:
                    traj_obs_abs_shifted = traj_obs_abs.squeeze(0).permute(2, 0, 1) - last_point
                    obs_mix = torch.cat([traj_obs_abs_shifted, traj_obs_rel.squeeze(0)[:, :, 1:]], dim=-1)
                    traj_pred_abs_refine = self.diff_refiner.sample(12, obs_mix, A_obs.squeeze(), x_1=traj_pred_abs.transpose(1, 2) - last_point.unsqueeze(1)).transpose(1, 2) + last_point
                    ADEs, FDEs = self.compute_batch_metric(traj_pred_abs_refine, traj_gt_abs.permute(0, 3, 1, 2).squeeze(dim=0))
                else:
                    ADEs, FDEs = self.compute_batch_metric(traj_pred_abs, traj_gt_abs.permute(0, 3, 1, 2).squeeze(dim=0))
                ade_stack.append(ADEs.detach().cpu().numpy())
                fde_stack.append(FDEs.detach().cpu().numpy())
                ade_all.append(np.array(ade_stack))
                fde_all.append(np.array(fde_stack))
        ade_all = np.concatenate(ade_all, axis=1)
        fde_all = np.concatenate(fde_all, axis=1)
        mean_ade, mean_fde = ade_all.mean(axis=0).mean(), fde_all.mean(axis=0).mean()
        
        torch.random.set_rng_state(rng_state)
        np.random.set_state(np_rng_state)
        random.setstate(random_state)

        return mean_ade, mean_fde
    
    def test_epoch(self):

        rng_state = torch.random.get_rng_state()
        np_rng_state = np.random.get_state()
        random_state = random.getstate()
        torch.manual_seed(rdseed)
        np.random.seed(rdseed)
        random.seed(rdseed)

        # Switch the models to evaluation mode.
        self.net.eval()
        if self.args.ifDiffusion:
            self.diff_refiner.eval()
        # Collect displacement errors across batches.
        ade_all, fde_all = [], []
        # Configure the test progress bar.
        batch_iterator = tqdm(enumerate(self.loader_test, start=1), desc='Test', leave=False, ncols=100, total=len(self.loader_test))
        # Evaluate without tracking gradients.
        with torch.no_grad():
            for _, batch in batch_iterator:
                # Collect displacement errors for this batch.
                ade_stack, fde_stack = [], []
                # Move the batch to the GPU.
                batch = [tensor.cuda() for tensor in batch]
                # Unpack the batch.
                traj_obs_abs, traj_gt_abs, _, _, _, _, traj_obs_rel, _, A_obs, _ = batch
                # Prepare the baseline inputs.
                identity_spatial = (torch.ones((traj_obs_rel.shape[1], traj_obs_rel.shape[2], traj_obs_rel.shape[2])) * torch.eye(traj_obs_rel.shape[2])).cuda()
                identity_temporal = (torch.ones((traj_obs_rel.shape[2], traj_obs_rel.shape[1], traj_obs_rel.shape[1])) * torch.eye(traj_obs_rel.shape[1])).cuda()
                identity = [identity_spatial, identity_temporal]
                # Predict 20 sequences of future displacements with the baseline.
                traj_pred_rel = self.net(traj_obs_rel, identity, traj_obs_abs) + traj_obs_rel[:, -1:, :, 1:]
                # Get each pedestrian's last observed position.
                last_point = traj_obs_abs[0, :, :, -1]
                # Integrate displacements to recover absolute positions.
                traj_pred_abs = traj_pred_rel.cumsum(dim=1) + last_point.unsqueeze(0)
                if self.args.ifDiffusion:
                    # Center each observed trajectory on its last position.
                    traj_obs_abs_shifted = traj_obs_abs.squeeze(0).permute(2, 0, 1) - last_point
                    # Concatenate centered positions and observed displacements.
                    obs_mix = torch.cat([traj_obs_abs_shifted, traj_obs_rel.squeeze(0)[:, :, 1:]], dim=-1)
                    traj_pred_abs_refine = self.diff_refiner.sample(12, obs_mix, A_obs.squeeze(0), x_1=traj_pred_abs.transpose(1, 2) - last_point.unsqueeze(1)).transpose(1, 2) + last_point
                    ADEs, FDEs = self.compute_batch_metric(traj_pred_abs_refine, traj_gt_abs.permute(0, 3, 1, 2).squeeze(dim=0))
                else:
                    ADEs, FDEs = self.compute_batch_metric(traj_pred_abs, traj_gt_abs.permute(0, 3, 1, 2).squeeze(dim=0))
                ade_stack.append(ADEs.detach().cpu().numpy())
                fde_stack.append(FDEs.detach().cpu().numpy())
                ade_all.append(np.array(ade_stack))
                fde_all.append(np.array(fde_stack))
        ade_all = np.concatenate(ade_all, axis=1)
        fde_all = np.concatenate(fde_all, axis=1)
        mean_ade, mean_fde = ade_all.mean(axis=0).mean(), fde_all.mean(axis=0).mean()

        torch.random.set_rng_state(rng_state)
        np.random.set_state(np_rng_state)
        random.setstate(random_state)

        return mean_ade, mean_fde

    def compute_batch_metric(self, pred, gt):
        temp = (pred - gt).norm(p=2, dim=-1)
        ADEs = temp.mean(dim=1).min(dim=0)[0]
        FDEs = temp[:, -1, :].min(dim=0)[0]
        return ADEs, FDEs