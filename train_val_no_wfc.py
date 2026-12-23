# decompyle3 version 3.9.3
# Python bytecode version base 3.8.0 (3413)
# Decompiled from: Python 3.10.20 | packaged by conda-forge | (main, Mar  5 2026, 16:42:22) [GCC 14.3.0]
# Embedded file name: train_val_no_wfc.py
# Compiled at: 2026-09-03 14:31:45
# Size of source mod 2**32: 83927 bytes
import argparse, datetime, gzip, itertools, pickle, subprocess, time, torch, numpy as np, random, sys
from torch.utils.data import Dataset, DataLoader
from tg_src.e3modules import e3TensorDecomp, get_random_R
from output_data_convert import get_hamiltion_data
import gc, os
from logger import FileLogger
from pathlib import Path
from typing import Iterable, Optional
import copy
import torch.multiprocessing as mp
import nets
from nets import model_entrypoint
from timm.utils import ModelEmaV2, get_state_dict
from timm.scheduler import create_scheduler
from engine import AverageMeter, compute_stats
from dataset_nano import nanotube_weak, config_set_target, DatasetInfo
from operator import itemgetter
from nets.nonlinear_graph_transformer import Hamiltonian_Transformer
from scipy.linalg import block_diag
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
ModelEma = ModelEmaV2
elements_index_info = [
 (1, 'H', 1, 1), (2, 'He', 18, 1),
 (3, 'Li', 1, 2), (4, 'Be', 2, 2), (5, 'B', 13, 2), (6, 'C', 14, 2),
 (7, 'N', 15, 2), (8, 'O', 16, 2), (9, 'F', 17, 2), (10, 'Ne', 18, 2),
 (11, 'Na', 1, 3), (12, 'Mg', 2, 3), (13, 'Al', 13, 3), (14, 'Si', 14, 3),
 (15, 'P', 15, 3), (16, 'S', 16, 3), (17, 'Cl', 17, 3), (18, 'Ar', 18, 3),
 (19, 'K', 1, 4), (20, 'Ca', 2, 4), (21, 'Sc', 3, 4), (22, 'Ti', 4, 4),
 (23, 'V', 5, 4), (24, 'Cr', 6, 4), (25, 'Mn', 7, 4), (26, 'Fe', 8, 4),
 (27, 'Co', 9, 4), (28, 'Ni', 10, 4), (29, 'Cu', 11, 4), (30, 'Zn', 12, 4),
 (31, 'Ga', 13, 4), (32, 'Ge', 14, 4), (33, 'As', 15, 4), (34, 'Se', 16, 4),
 (35, 'Br', 17, 4), (36, 'Kr', 18, 4),
 (37, 'Rb', 1, 5), (38, 'Sr', 2, 5), (39, 'Y', 3, 5), (40, 'Zr', 4, 5),
 (41, 'Nb', 5, 5), (42, 'Mo', 6, 5), (43, 'Tc', 7, 5), (44, 'Ru', 8, 5),
 (45, 'Rh', 9, 5), (46, 'Pd', 10, 5), (47, 'Ag', 11, 5), (48, 'Cd', 12, 5),
 (49, 'In', 13, 5), (50, 'Sn', 14, 5), (51, 'Sb', 15, 5), (52, 'Te', 16, 5),
 (53, 'I', 17, 5), (54, 'Xe', 18, 5),
 (55, 'Cs', 1, 6), (56, 'Ba', 2, 6),
 (72, 'Hf', 4, 6), (73, 'Ta', 5, 6), (74, 'W', 6, 6), (75, 'Re', 7, 6),
 (76, 'Os', 8, 6), (77, 'Ir', 9, 6), (78, 'Pt', 10, 6), (79, 'Au', 11, 6),
 (80, 'Hg', 12, 6), (81, 'Tl', 13, 6), (82, 'Pb', 14, 6), (83, 'Bi', 15, 6),
 (84, 'Po', 16, 6), (85, 'At', 17, 6), (86, 'Rn', 18, 6)]
ele_dict = {}
for tuple_ele in elements_index_info:
    if tuple_ele[1] not in ele_dict:
        ele_dict[tuple_ele[1]] = int(tuple_ele[0]) - 1

def get_args_parser():
    parser = argparse.ArgumentParser("Training general equivariant networks for electronic-structure prediction", add_help=False)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="graph_attention_transformer_nonlinear_materials_ham_soc")
    parser.add_argument("--input-irreps", type=str, default=None)
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--num-basis", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-workers", type=int, default=0,
                        help="Validation DataLoader workers. Keep at 0 for large v3 samples.")
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--opt", default="adam", type=str, metavar="OPTIMIZER", help='Optimizer (default: "adam"')
    parser.add_argument("--opt-eps", default=1e-08, type=float, metavar="EPSILON", help="Optimizer Epsilon (default: 1e-8)")
    parser.add_argument("--opt-betas", default=None, type=float, nargs="+", metavar="BETA", help="Optimizer Betas (default: None, use opt default)")
    parser.add_argument("--clip-grad", type=float, default=None, metavar="NORM", help="Clip gradient norm (default: None, no clipping)")
    parser.add_argument("--momentum", type=float, default=0.9, metavar="M", help="SGD momentum (default: 0.9)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay (default: 5e-3)")
    parser.add_argument("--sched", default="cosine", type=str, metavar="SCHEDULER", help='LR scheduler (default: "cosine")')
    parser.add_argument("--lr", type=float, default=0.0005, metavar="LR", help="learning rate (default: 5e-4)")
    parser.add_argument("--lr-noise", type=float, nargs="+", default=None, metavar="pct, pct", help="learning rate noise on/off epoch percentages")
    parser.add_argument("--lr-noise-pct", type=float, default=0.0, metavar="PERCENT", help="learning rate noise limit percent (set to 0.0 for off)")
    parser.add_argument("--lr-noise-std", type=float, default=0.0, metavar="STDDEV", help="learning rate noise std-dev (set to 0.0 for off)")
    parser.add_argument("--warmup-lr", type=float, default=1e-06, metavar="LR", help="warmup learning rate (default: 1e-6)")
    parser.add_argument("--warmup-epochs", type=int, default=0, metavar="N", help="epochs to warmup LR, if scheduler supports")
    parser.add_argument("--decay-epochs", type=float, default=0, metavar="N", help="not used for cosine scheduler")
    parser.add_argument("--decay-rate", "--dr", type=float, default=1.0, metavar="RATE", help="not used for cosine scheduler")
    parser.add_argument("--min-lr", type=float, default=1e-05, metavar="LR", help="lower lr bound for cyclic schedulers that hit 0 (1e-6)")
    parser.add_argument("--cooldown-epochs", type=int, default=0, metavar="N", help="epochs to cooldown LR at min_lr, after cyclic schedule ends")
    parser.add_argument("--patience-epochs", type=int, default=0, metavar="N", help="not used for cosine scheduler")
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--target", type=str, default="hamiltonian")
    parser.add_argument("--target-blocks-type", type=str, default="all")
    parser.add_argument("--no-parity", action="store_true")
    parser.add_argument("--convert-net-out", action="store_true")
    parser.add_argument("--data-path", type=str, nargs="+", default=["datasets/md17"])
    parser.add_argument("--replay-ratio", type=float, default=None, help="Original replay samples per new sample. The first data path is the replay pool.")
    parser.add_argument("--weakdata-path", type=str, default="datasets/md17")
    parser.add_argument("--data-ratio", type=float, default=0.1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--is-accurate-label", action="store_true")
    parser.add_argument("--with-trace", action="store_true")
    parser.add_argument("--ham-loss-mode", type=str, default="original", choices=('original',
                                                                                  'full_hk'),
      help="Hamiltonian loss mode: original keeps the P/Q/PQ WFC loss when available and H(R) fallback otherwise; full_hk mixes full-space H(k) and H(R) losses.")
    parser.add_argument("--hk-loss-weight", type=float, default=1.0, help="H(k) mixing ratio in [0, 1] for --ham-loss-mode=full_hk: loss = ratio * H(k) + (1 - ratio) * H(R).")
    parser.add_argument("--hk-train-kpoints", type=int, default=8,
                        help="Number of random k points per sample for the training H(k) loss.")
    parser.add_argument("--band-loss-weight", type=float, default=0.0,
                        help="Weight of the band loss in full_hk mode.")
    parser.add_argument("--band-loss-kpoints", type=int, default=2,
                        help="Number of random k points used by the band loss.")
    parser.add_argument("--band-loss-interval", type=int, default=4,
                        help="Compute band loss once every N training steps.")
    parser.add_argument("--band-loss-bands", type=int, default=16,
                        help="Maximum number of bands used by the band loss.")
    parser.add_argument("--band-loss-max-dim", type=int, default=512,
                        help="Skip direct band diagonalization above this basis dimension; 0 disables the limit.")
    parser.add_argument("--fermi-loss-weight", type=float, default=0.0,
                        help="Mixing weight for the WFC-only Fermi-window FF loss.")
    parser.add_argument("--fermi-window-min", type=float, default=-6.0,
                        help="Lower edge of the Fermi window in eV.")
    parser.add_argument("--fermi-window-max", type=float, default=4.0,
                        help="Upper edge of the Fermi window in eV.")
    parser.add_argument("--fermi-reference-cutoff", type=float, default=10.0,
                        help="Energy in eV used to create band_cut_index relative to EF.")
    parser.add_argument("--trace-out-len", type=int, default=25)
    parser.add_argument("--select-stru-id", type=int, default=(-1))
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--compute-stats", action="store_true", dest="compute_stats")
    parser.set_defaults(compute_stats=False)
    parser.add_argument("--test-interval", type=int, default=10, help="epoch interval to evaluate on the testing set")
    parser.add_argument("--test-max-iter", type=int, default=1000, help="max iteration to evaluate on the testing set")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pin-mem", action="store_true", help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.")
    parser.add_argument("--no-pin-mem", action="store_false", dest="pin_mem", help="")
    parser.set_defaults(pin_mem=True)
    parser.add_argument("--checkpoint-path1", type=str, default=None)
    parser.add_argument("--checkpoint-path2", type=str, default=None)
    parser.add_argument("--checkpoint-path3", type=str, default=None)
    parser.add_argument("--checkpoint-path4", type=str, default=None)
    parser.add_argument("--evaluate", action="store_true", dest="evaluate")
    parser.set_defaults(evaluate=False)
    return parser


def reverse_transform_matrix(tensor, ls):
    C = tensor.shape[0]
    total_HW = sum(ls)
    original = torch.zeros((C, total_HW, total_HW), dtype=(tensor.dtype), device=(tensor.device))
    total_idx = 0
    a = 0
    for i in ls:
        b = 0
        for j in ls:
            original[:, a:a + i, b:b + j] = tensor[:, total_idx:total_idx + i * j].reshape((C, i, j))
            b += j
            total_idx += i * j

        a += i

    return original


def convert_label_with_overlap(pred_h, label, overlap):
    Denominator = torch.sum(overlap * torch.conj(overlap))
    Numerator = torch.real(torch.sum((pred_h - label) * torch.conj(overlap)))
    delta_mu = Numerator / (Denominator + 1e-06)
    new_label = label + delta_mu * overlap
    return new_label


class MaskedMAELoss(torch.nn.Module):

    def __init__(self, threshold_max=10000, threshold_min=-10000, factor=1.0):
        super(MaskedMAELoss, self).__init__()
        self.mae_loss = torch.nn.L1Loss(reduction="none")
        self.threshold_max = threshold_max
        self.threshold_min = threshold_min
        self.factor = factor

    def forward(self, input, target, mask):
        loss = self.mae_loss(input, target)
        threshold_mask = ((self.threshold_min < target.abs()) & (target.abs() < self.threshold_max)).float()
        combined_mask = mask * threshold_mask
        loss = loss * combined_mask * self.factor
        masked_loss = loss.sum() / (combined_mask.sum() + 1e-06)
        return masked_loss


class MaskedMAELosswithGuage(torch.nn.Module):

    def __init__(self, threshold_max=100000000, threshold_min=-100000000, factor=1.0):
        super(MaskedMAELosswithGuage, self).__init__()
        self.mae_loss = torch.nn.L1Loss(reduction="none")
        self.threshold_max = threshold_max
        self.threshold_min = threshold_min
        self.factor = factor

    def forward(self, input, target, overlap, mask, gauge_correct=True):
        if gauge_correct:
            target = convert_label_with_overlap(input, target, overlap)
        loss = self.mae_loss(input, target)
        threshold_mask = ((self.threshold_min < target.abs()) & (target.abs() < self.threshold_max)).float()
        combined_mask = mask * threshold_mask
        loss = loss * self.factor * combined_mask
        combined_mask_sum = combined_mask.sum()
        masked_loss = loss.sum() / (combined_mask_sum + 1e-07)
        return (
         combined_mask_sum, masked_loss.real)


class MaskedWALoss_Guage(torch.nn.Module):

    def __init__(self, threshold_max=10000, threshold_min=-10000, factor_pspace=0.0004, factor_qspace=0.0001, factor_overlap=0.00015, factor_hk=1.0):
        super(MaskedWALoss_Guage, self).__init__()
        self.wa_loss = torch.nn.L1Loss(reduction="none")
        self.threshold_max = threshold_max
        self.threshold_min = threshold_min
        self.factor_pspace = factor_pspace
        self.factor_qspace = factor_qspace
        self.factor_overlap = factor_overlap
        self.factor_hk = factor_hk
        self.unify_orb_num = 54
        self.band_loss_skip_warnings = 0

    def _switch_wa_loss_mse(self):
        self.wa_loss = torch.nn.MSELoss(reduction="none")

    def _switch_wa_loss_mae(self):
        self.wa_loss = torch.nn.L1Loss(reduction="none")

    def get_R_list(self, edge_vec, edge_src, edge_dst, lattice_vector, atoms_positions, file_path=None):
        self.pair_num = edge_dst.shape[0]
        if lattice_vector.dim() > 2:
            lattice_vector = lattice_vector.squeeze(0)
        if lattice_vector.shape != (3, 3):
            raise ValueError(f"lattice_vector must be a 3x3 matrix, got shape {tuple(lattice_vector.shape)}")
        cell_inv = torch.inverse(torch.transpose(lattice_vector, 0, 1))
        threshold = 0.001
        self.tot_num = atoms_positions.shape[0]
        posit_ii = atoms_positions[edge_src]
        posit_jj = atoms_positions[edge_dst]
        R_dis = edge_vec - (posit_jj - posit_ii)
        R_temp = torch.matmul(R_dis, cell_inv.transpose(0, 1))
        R_tot = torch.round(R_temp)
        diff = torch.abs(R_tot - R_temp)
        if torch.any(diff > threshold):
            edge_bad = torch.any((diff > threshold), dim=1)
            worst_flat = torch.argmax(diff.reshape(-1)).item()
            worst_edge = worst_flat // diff.shape[1]
            worst_dim = worst_flat % diff.shape[1]
            max_diff = diff[(worst_edge, worst_dim)].detach().cpu().item()
            src_atom = edge_src[worst_edge].detach().cpu().item()
            dst_atom = edge_dst[worst_edge].detach().cpu().item()
            r_temp = R_temp[worst_edge].detach().cpu().tolist()
            r_round = R_tot[worst_edge].detach().cpu().tolist()
            location = f" for {file_path}" if file_path is not None else ""
            raise ValueError(f"Failed to reconstruct integer R vectors from edge_vec and STRU{location}: max_diff={max_diff:.6g}, bad_edges={int(edge_bad.sum().detach().cpu().item())}/{diff.shape[0]}, worst_edge={worst_edge}, worst_dim={worst_dim}, src={src_atom}, dst={dst_atom}, R_temp={r_temp}, R_round={r_round}")
        self.R_tot_list = list(R_tot.unbind(0))
        return self.R_tot_list

    def divide_space(self, tot_kunm_torch, tot_basis_num_torch, kpt_data, band_cut_index, eigenvectors_enlager_torch):
        rand_kpt_index = torch.randint(low=0, high=tot_kunm_torch, size=(1, )).item()
        kpt_coord = kpt_data[rand_kpt_index]
        nbasis = eigenvectors_enlager_torch.shape[1]
        eigenvectors_recovered = eigenvectors_enlager_torch.view(tot_kunm_torch, tot_basis_num_torch, nbasis)
        eigenvectors_P_space = eigenvectors_recovered[rand_kpt_index, :band_cut_index, :]
        eigenvectors_Q_space = eigenvectors_recovered[rand_kpt_index, band_cut_index:, :]
        return (
         kpt_coord, eigenvectors_P_space, eigenvectors_Q_space)

    def select_kpt(self, kpt_data=None, tot_kunm_torch=None, device=None):
        if device is None:
            device = torch.device("cpu")
        if torch.is_tensor(kpt_data):
            if kpt_data.numel() >= 3:
                kpt_data = kpt_data.reshape(-1, 3).to(device).float()
                total_kpt = kpt_data.shape[0]
                if torch.is_tensor(tot_kunm_torch) and tot_kunm_torch.numel() > 0:
                    total_kpt = min(total_kpt, max(1, int(tot_kunm_torch.reshape(-1)[0].item())))
                elif isinstance(tot_kunm_torch, (int, float)):
                    total_kpt = min(total_kpt, max(1, int(tot_kunm_torch)))
                rand_kpt_index = torch.randint(low=0, high=total_kpt, size=(1, ), device=device).item()
                return kpt_data[rand_kpt_index]
            return torch.rand(3, device=device, dtype=(torch.float32)) - 0.5

    def cal_hk_vectorized(self, edge_src, edge_dst, hr_matrix, kpt_coord):
        device = hr_matrix.device
        R_tot_tensor = torch.stack((self.R_tot_list), dim=0).to(device).float()
        pair_count = R_tot_tensor.shape[0]
        orb_per_atom = self.unify_orb_num
        total_atom_count = self.tot_num
        matrix_dim = orb_per_atom * total_atom_count
        kpt_tensor = kpt_coord.to(device).float()
        if kpt_tensor.dim() == 1:
            kpt_tensor = kpt_tensor.unsqueeze(0)
        kpt_tensor = kpt_tensor.reshape(-1, 3)
        total_kpoints = kpt_tensor.shape[0]
        hr_tensor = hr_matrix.to(device).view(pair_count, orb_per_atom, orb_per_atom).to(torch.complex64)
        dot_products = kpt_tensor @ R_tot_tensor.t()
        phase_factors = torch.exp(complex(0.0, 2.0) * torch.pi * dot_products)
        hr_expand = hr_tensor.unsqueeze(0)
        phase_expand = phase_factors.view(total_kpoints, pair_count, 1, 1)
        contrib = phase_expand * hr_expand
        contrib_flat = contrib.reshape(total_kpoints, -1)
        idx_local = torch.arange(orb_per_atom, device=device)
        row_local = idx_local.view(orb_per_atom, 1).expand(orb_per_atom, orb_per_atom)
        col_local = idx_local.view(1, orb_per_atom).expand(orb_per_atom, orb_per_atom)
        start_row = (edge_src.to(device) * orb_per_atom).view(pair_count, 1, 1)
        start_col = (edge_dst.to(device) * orb_per_atom).view(pair_count, 1, 1)
        global_row_idx = (start_row + row_local).reshape(-1)
        global_col_idx = (start_col + col_local).reshape(-1)
        flat_index = global_row_idx * matrix_dim + global_col_idx
        index_tensor = flat_index.unsqueeze(0).expand(total_kpoints, -1)
        hk_flat = torch.zeros((
         total_kpoints, matrix_dim * matrix_dim),
          dtype=(torch.complex64),
          device=device)
        hk_flat.scatter_add_(1, index_tensor, contrib_flat)
        return hk_flat.view(total_kpoints, matrix_dim, matrix_dim)

    def grep_min_mu_hk(self, hk_gt, hk_pred, overlap_k):
        return self.grep_min_mu_hk_from_diff(hk_pred - hk_gt, overlap_k)

    def grep_min_mu_hk_from_diff(self, hk_diff, overlap_k, gauge_correct=True):
        if not gauge_correct:
            self.mu = hk_diff.real.new_zeros(())
            return self.mu
        if hk_diff.dim() >= 3:
            reduce_dims = tuple(range(1, hk_diff.dim()))
            numerator = torch.real(torch.sum(hk_diff * torch.conj(overlap_k), dim=reduce_dims))
            denominator = torch.real(torch.sum(overlap_k * torch.conj(overlap_k), dim=reduce_dims))
        else:
            numerator = torch.real(torch.sum(hk_diff * torch.conj(overlap_k)))
            denominator = torch.real(torch.sum(overlap_k * torch.conj(overlap_k)))
        self.mu = numerator / (denominator + 1e-12)
        return self.mu

    def cal_hk_loss(self, hk_gt, hk_pred, overlap_k):
        return self.cal_hk_loss_from_diff(hk_pred - hk_gt, overlap_k)

    def cal_hk_loss_from_diff(self, hk_diff, overlap_k):
        try:
            mu = self.mu.to(hk_diff.device).float()
        except Exception:
            print("mu except!")
            mu = torch.tensor(0.0, device=hk_diff.device)

        if hk_diff.dim() >= 3 and mu.dim() > 0:
            mu = mu.reshape(-1, *([1] * (hk_diff.dim() - 1)))
        shifted_hk_diff = hk_diff - mu * overlap_k
        zero_real = torch.zeros_like(torch.real(shifted_hk_diff).float())
        zero_imag = torch.zeros_like(torch.imag(shifted_hk_diff).float())
        loss_real = self.wa_loss(torch.real(shifted_hk_diff).float(), zero_real)
        loss_imag = self.wa_loss(torch.imag(shifted_hk_diff).float(), zero_imag)
        return self.factor_hk * (loss_real.sum() + loss_imag.sum()) / (hk_diff.numel() + 1e-07)

    def select_hk_mae_kpoints(self, kpt_data=None, num_kpoints=64, sample_kpoints=8, device=None):
        """Generate the WFC-style 4x4x4 mesh and randomly select k points."""
        if device is None:
            device = torch.device("cpu")
        if torch.is_tensor(kpt_data) and kpt_data.numel() >= 3:
            all_kpoints = kpt_data.reshape(-1, 3).to(device).float()[:num_kpoints]
        else:
            mp_grid = np.array([4, 4, 4], dtype=int)
            disp_k = np.random.rand(1, 3) / mp_grid[0]
            k_start = np.array([[0.0, 0.0, 0.0]]) + disp_k
            k_vect1 = np.array([[1.0, 0.0, 0.0]]) + disp_k
            k_vect2 = np.array([[0.0, 1.0, 0.0]]) + disp_k
            k_vect3 = np.array([[0.0, 0.0, 1.0]]) + disp_k
            generated_kpoints = []
            for x in range(mp_grid[0]):
                for y in range(mp_grid[1]):
                    for z in range(mp_grid[2]):
                        generated_kpoints.append(k_start[0] + k_vect1[0] * (x / mp_grid[0]) + k_vect2[0] * (y / mp_grid[1]) + k_vect3[0] * (z / mp_grid[2]))

            all_kpoints = torch.tensor((np.asarray(generated_kpoints)),
              dtype=(torch.float32), device=device)
        if all_kpoints.shape[0] < num_kpoints:
            repeat_num = (num_kpoints + all_kpoints.shape[0] - 1) // all_kpoints.shape[0]
            all_kpoints = all_kpoints.repeat((repeat_num, 1))[:num_kpoints]
        sample_kpoints = min(sample_kpoints, num_kpoints)
        selected = torch.randperm(num_kpoints, device=device)[:sample_kpoints]
        return all_kpoints[selected]

    def cal_hk_mae_averaged(self, edge_src, edge_dst, hk_diff, overlap, kpt_coord):
        """Calculate gauge-corrected H(k) MAE averaged over all supplied k points."""
        hk_diff_all = self.cal_hk_vectorized(edge_src, edge_dst, hk_diff, kpt_coord)
        overlap_all = self.cal_hk_vectorized(edge_src, edge_dst, overlap, kpt_coord)
        numerator = torch.real(torch.sum((hk_diff_all * torch.conj(overlap_all)), dim=(1,
                                                                                       2)))
        denominator = torch.real(torch.sum((overlap_all * torch.conj(overlap_all)), dim=(1,
                                                                                         2)))
        mu = numerator / (denominator + 1e-12)
        shifted_diff = hk_diff_all - mu[:, None, None] * overlap_all
        matrix_mae = (torch.abs(torch.real(shifted_diff)).sum(dim=(1, 2)) + torch.abs(torch.imag(shifted_diff)).sum(dim=(1,
                                                                                                                         2))) / (shifted_diff.shape[1] * shifted_diff.shape[2] + 1e-07)
        return matrix_mae.mean()

    def select_train_kpoints(self, kpt_data=None, tot_kunm_torch=None,
                             num_kpoints=8, device=None):
        """Select random, non-repeated k points for the training H(k) loss."""
        if device is None:
            device = torch.device("cpu")
        if torch.is_tensor(kpt_data) and kpt_data.numel() >= 3:
            all_kpoints = kpt_data.reshape(-1, 3).to(device).float()
            total_kpoints = all_kpoints.shape[0]
            if torch.is_tensor(tot_kunm_torch) and tot_kunm_torch.numel() > 0:
                total_kpoints = min(total_kpoints,
                                     max(1, int(tot_kunm_torch.reshape(-1)[0].item())))
            elif isinstance(tot_kunm_torch, (int, float)):
                total_kpoints = min(total_kpoints, max(1, int(tot_kunm_torch)))
            all_kpoints = all_kpoints[:total_kpoints]
            sample_kpoints = min(max(1, int(num_kpoints)), total_kpoints)
            indices = torch.randperm(total_kpoints, device=device)[:sample_kpoints]
            return all_kpoints[indices]
        return torch.rand((max(1, int(num_kpoints)), 3), device=device) - 0.5

    def _warn_band_loss_skip(self, reason, file_path=None, k_index=None):
        if self.band_loss_skip_warnings < 8:
            location = f", sample={file_path}" if file_path is not None else ""
            print(f"WARNING: skipping unstable band loss at k_index={k_index}: "
                  f"{reason}{location}")
        self.band_loss_skip_warnings += 1

    def cal_band_loss(self, hk_pred, hk_gt, overlap_k, band_cut_index=None,
                      num_bands=16, max_dim=512, file_path=None,
                      return_mae=False, gauge_correct=True):
        """Optionally align band loss; reported band MAE remains gauge-aligned."""
        hk_pred = 0.5 * (hk_pred + hk_pred.conj().transpose(-1, -2))
        hk_gt = 0.5 * (hk_gt + hk_gt.conj().transpose(-1, -2))
        overlap_k = 0.5 * (overlap_k + overlap_k.conj().transpose(-1, -2))
        losses = []
        maes = []
        for k_index in range(hk_pred.shape[0]):
            h_pred = hk_pred[k_index]
            h_gt = hk_gt[k_index]
            overlap = overlap_k[k_index]
            dim = h_pred.shape[-1]
            if max_dim > 0 and dim > max_dim:
                continue

            finite = (torch.isfinite(h_pred).all() and torch.isfinite(h_gt).all()
                      and torch.isfinite(overlap).all())
            if not finite:
                self._warn_band_loss_skip("non-finite H or S", file_path, k_index)
                continue

            # The fixed 54-orbital representation contains exact zero rows for
            # absent orbitals. Remove them before diagonalizing S(k).
            overlap_diag = torch.real(torch.diagonal(overlap))
            diag_scale = overlap_diag.abs().max().clamp_min(1.0)
            active = overlap_diag > diag_scale * 1e-7
            if int(active.sum().item()) < 2:
                self._warn_band_loss_skip("fewer than two active overlap orbitals",
                                          file_path, k_index)
                continue
            h_pred = h_pred[active][:, active]
            h_gt = h_gt[active][:, active]
            overlap = overlap[active][:, active]
            overlap = 0.5 * (overlap + overlap.conj().transpose(-1, -2))
            identity_s = torch.eye(overlap.shape[-1], device=overlap.device,
                                   dtype=overlap.dtype)
            overlap = overlap + (diag_scale * 1e-7).to(overlap.dtype) * identity_s

            try:
                overlap_eig, overlap_vec = torch.linalg.eigh(overlap)
                eig_scale = overlap_eig.abs().max().clamp_min(1.0)
                positive = overlap_eig > eig_scale * 1e-6
                if int(positive.sum().item()) < 2:
                    self._warn_band_loss_skip("overlap has fewer than two stable positive eigenvalues",
                                              file_path, k_index)
                    continue
                projector = overlap_vec[:, positive] / torch.sqrt(overlap_eig[positive]).unsqueeze(0)
                h_pred_ortho = projector.conj().transpose(0, 1) @ h_pred @ projector
                h_gt_ortho = projector.conj().transpose(0, 1) @ h_gt @ projector
                h_pred_ortho = 0.5 * (h_pred_ortho + h_pred_ortho.conj().transpose(-1, -2))
                h_gt_ortho = 0.5 * (h_gt_ortho + h_gt_ortho.conj().transpose(-1, -2))
                identity = torch.eye(h_pred_ortho.shape[-1], device=h_pred.device,
                                     dtype=h_pred_ortho.dtype)
                diff = h_pred_ortho - h_gt_ortho
                mu = torch.real(torch.sum(diff * torch.conj(identity))) / identity.shape[-1]
                loss_mu = mu if gauge_correct else 0.0
                pred_energy = torch.linalg.eigvalsh(h_pred_ortho - loss_mu * identity)
                gt_energy = torch.linalg.eigvalsh(h_gt_ortho)
            except RuntimeError as exc:
                self._warn_band_loss_skip(str(exc).splitlines()[0], file_path, k_index)
                continue
            band_count = min(max(1, int(num_bands)), gt_energy.numel())
            if torch.is_tensor(band_cut_index) and band_cut_index.numel() > 0:
                center = int(band_cut_index.reshape(-1)[0].detach().cpu().item())
                center = min(max(center, 0), gt_energy.numel() - 1)
            else:
                center = int(torch.argmin(torch.abs(gt_energy.detach())).item())
            start = max(0, min(center - band_count // 2,
                               gt_energy.numel() - band_count))
            stop = start + band_count
            band_diff = pred_energy[start:stop] - gt_energy[start:stop]
            distance = torch.arange(start, stop, device=band_diff.device)
            weights = torch.exp(-torch.abs(distance - center).float() /
                                max(1.0, band_count / 3.0))
            band_loss = torch.nn.functional.smooth_l1_loss(
                band_diff, torch.zeros_like(band_diff), reduction="none", beta=0.05)
            losses.append((band_loss * weights).sum() / (weights.sum() + 1e-8))
            metric_diff = band_diff if gauge_correct else band_diff - mu
            maes.append(torch.mean(torch.abs(metric_diff)))
        if not losses:
            return (None, None) if return_mae else None
        loss = torch.stack(losses).mean()
        mae = torch.stack(maes).mean()
        return (loss, mae) if return_mae else loss

    def cal_wfc_hk_vectorized(self, edge_src, edge_dst, hr_matrix, kpt_coord, eigenvectors_P_space, eigenvectors_Q_space):
        device = hr_matrix.device
        R_tot_tensor = torch.stack((self.R_tot_list), dim=0).to(device)
        pair_count = R_tot_tensor.shape[0]
        orb_per_atom = self.unify_orb_num
        total_atom_count = self.tot_num
        total_kpoints = 1
        matrix_dim = orb_per_atom * total_atom_count
        kpt_tensor = kpt_coord.to(device).float()
        hr_tensor = hr_matrix.to(device).view(pair_count, orb_per_atom, orb_per_atom)
        dot_products = kpt_tensor @ R_tot_tensor.t()
        phase_factors = torch.exp(complex(0.0, 2.0) * torch.pi * dot_products)
        hr_expand = hr_tensor.unsqueeze(0)
        phase_expand = phase_factors.view(total_kpoints, pair_count, 1, 1)
        contrib = phase_expand * hr_expand
        contrib_flat = contrib.reshape(total_kpoints, -1)
        idx_local = torch.arange(orb_per_atom, device=device)
        row_local = idx_local.view(orb_per_atom, 1).expand(orb_per_atom, orb_per_atom)
        col_local = idx_local.view(1, orb_per_atom).expand(orb_per_atom, orb_per_atom)
        start_row = (edge_src.to(device) * orb_per_atom).view(pair_count, 1, 1)
        start_col = (edge_dst.to(device) * orb_per_atom).view(pair_count, 1, 1)
        global_row_idx = (start_row + row_local).reshape(-1)
        global_col_idx = (start_col + col_local).reshape(-1)
        flat_index = global_row_idx * matrix_dim + global_col_idx
        index_tensor = flat_index.unsqueeze(0).expand(total_kpoints, -1)
        hk_flat = torch.zeros((total_kpoints, matrix_dim * matrix_dim), dtype=(torch.complex64),
          device=device)
        hk_flat.scatter_add_(1, index_tensor, contrib_flat)
        hk_matrix = hk_flat.view(total_kpoints, matrix_dim, matrix_dim)
        eigenvectors_P_space = eigenvectors_P_space.unsqueeze(0)
        eigenvectors_Q_space = eigenvectors_Q_space.unsqueeze(0)
        reduce_P_space = eigenvectors_P_space.conj() @ hk_matrix @ eigenvectors_P_space.transpose(1, 2)
        reduce_Q_space = eigenvectors_Q_space.conj() @ hk_matrix @ eigenvectors_Q_space.transpose(1, 2)
        reduce_PQ_space = eigenvectors_P_space.conj() @ hk_matrix @ eigenvectors_Q_space.transpose(1, 2)
        return (
         reduce_P_space, reduce_Q_space, reduce_PQ_space)

    def cal_fermi_loss(self, reduce_P_space1, reduce_Q_space1, reduce_PQ_space1,
                       reduce_P_space2, reduce_Q_space2, reduce_PQ_space2,
                       band_cut_index, window_min=-6.0, window_max=4.0,
                       reference_cutoff=10.0):
        """Apply the PP loss definition to states near the estimated Fermi level."""
        gt_top = torch.cat((reduce_P_space1, reduce_PQ_space1), dim=2)
        gt_bottom = torch.cat((reduce_PQ_space1.conj().transpose(1, 2),
                               reduce_Q_space1), dim=2)
        pred_top = torch.cat((reduce_P_space2, reduce_PQ_space2), dim=2)
        pred_bottom = torch.cat((reduce_PQ_space2.conj().transpose(1, 2),
                                 reduce_Q_space2), dim=2)
        full_gt = torch.cat((gt_top, gt_bottom), dim=1)
        full_pred = torch.cat((pred_top, pred_bottom), dim=1)
        energies = torch.real(torch.diagonal(full_gt, dim1=1, dim2=2))[0]

        if torch.is_tensor(band_cut_index):
            cut = int(band_cut_index.reshape(-1)[0].detach().cpu().item())
        else:
            cut = int(band_cut_index)
        if cut < 0 or cut + 1 >= energies.numel():
            return None
        # outwf.py stores first(E >= EF + reference_cutoff) - 1. The midpoint
        # of the two adjacent projected energies is the least-biased EF proxy
        # available in legacy WFC payloads, which do not store EF explicitly.
        estimated_fermi = 0.5 * (energies[cut] + energies[cut + 1]) - reference_cutoff
        relative_energy = energies - estimated_fermi
        fermi_mask = ((relative_energy >= window_min)
                      & (relative_energy <= window_max))
        if int(fermi_mask.sum().item()) == 0:
            return None

        gt_ff = full_gt[:, fermi_mask][:, :, fermi_mask]
        pred_ff = full_pred[:, fermi_mask][:, :, fermi_mask]
        eye_ff = torch.eye(gt_ff.shape[1], device=gt_ff.device,
                           dtype=torch.real(gt_ff).dtype).unsqueeze(0)
        loss_real = self.wa_loss(
            torch.real(gt_ff).float() + self.mu * eye_ff,
            torch.real(pred_ff).float())
        loss_imag = self.wa_loss(torch.imag(gt_ff).float(),
                                 torch.imag(pred_ff).float())
        normalizer = gt_ff.shape[0] * gt_ff.shape[1] * gt_ff.shape[2]
        return (loss_real.sum() + loss_imag.sum()) / (normalizer + 1e-07)

    def grep_min_mu(self, reduce_P_space1, reduce_Q_space1, reduce_P_space2, reduce_Q_space2, H_gt, pred_H, overlap, mask_tensor, gauge_correct=True):
        self.factor_R = 1 - self.factor_pspace - self.factor_qspace - self.factor_overlap
        self.N_number1 = torch.sum(mask_tensor)
        self.N_number2 = reduce_P_space1.shape[0] * reduce_P_space1.shape[1] * reduce_P_space1.shape[2]
        self.N_number3 = reduce_Q_space1.shape[0] * reduce_Q_space1.shape[1] * reduce_Q_space1.shape[2]
        if not gauge_correct:
            self.mu = pred_H.real.new_zeros(())
            return self.mu
        n1 = self.factor_R * torch.real(torch.sum((pred_H - H_gt) * torch.conj(overlap))) / self.N_number1
        d1 = self.factor_R * torch.real(torch.sum(overlap * torch.conj(overlap))) / self.N_number1
        reduce_P_space = reduce_P_space2 - reduce_P_space1
        n2 = self.factor_pspace * torch.real(reduce_P_space.diagonal(dim1=1, dim2=2).sum()) / self.N_number2
        d2 = self.factor_pspace / reduce_P_space1.shape[1]
        reduce_Q_space = reduce_Q_space2 - reduce_Q_space1
        n3 = self.factor_qspace * torch.real(reduce_Q_space.diagonal(dim1=1, dim2=2).sum()) / self.N_number3
        d3 = self.factor_qspace / reduce_Q_space1.shape[1]
        Numerator = n1 + n2 + n3
        Denominator = d1 + d2 + d3
        self.mu = Numerator / Denominator
        return self.mu

    def cal_loss(self, reduce_P_space1, reduce_Q_space1, reduce_PQ_space1, reduce_P_space2, reduce_Q_space2, reduce_PQ_space2, H_gt, pred_H, overlap):
        try:
            self.mu = self.mu.float()
        except:
            print("mu except!")
            self.mu = 0.0
        else:
            eye_matrix_p = torch.eye(reduce_P_space1.shape[1]).to(H_gt.device)
            eye_batch_p = eye_matrix_p.unsqueeze(0).repeat(reduce_P_space1.shape[0], 1, 1).float().to(H_gt.device)
            eye_matrix_q = torch.eye(reduce_Q_space1.shape[1]).to(H_gt.device)
            eye_batch_q = eye_matrix_q.unsqueeze(0).repeat(reduce_Q_space1.shape[0], 1, 1).float().to(H_gt.device)
            loss_hr = self.wa_loss(torch.real(H_gt + self.mu * overlap).float(), torch.real(pred_H).float())
            loss_p_space_real = self.wa_loss(torch.real(reduce_P_space1).float() + self.mu * eye_batch_p, torch.real(reduce_P_space2).float())
            loss_p_space_imag = self.wa_loss(torch.imag(reduce_P_space1).float(), torch.imag(reduce_P_space2).float())
            loss_q_space_real = self.wa_loss(torch.real(reduce_Q_space1).float() + self.mu * eye_batch_q, torch.real(reduce_Q_space2).float())
            loss_q_space_imag = self.wa_loss(torch.imag(reduce_Q_space1).float(), torch.imag(reduce_Q_space2).float())
            loss_pq_space_real = self.wa_loss(torch.real(reduce_PQ_space1).float(), torch.real(reduce_PQ_space2).float())
            loss_pq_space_imag = self.wa_loss(torch.imag(reduce_PQ_space1).float(), torch.imag(reduce_PQ_space2).float())
            self.N_number4 = reduce_PQ_space1.shape[0] * reduce_PQ_space1.shape[1] * reduce_PQ_space1.shape[2]
            tot_loss = self.factor_R * loss_hr.sum() / self.N_number1 + self.factor_pspace * (loss_p_space_real.sum() + loss_p_space_imag.sum()) / self.N_number2 + self.factor_qspace * (loss_q_space_real.sum() + loss_q_space_imag.sum()) / self.N_number3 + self.factor_overlap * (loss_pq_space_real.sum() + loss_pq_space_imag.sum()) / self.N_number4
            return tot_loss


class AttributeDict(dict):

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"No such attribute: {name}")

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"No such attribute: {name}")


class L2MAELoss(torch.nn.Module):

    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        assert reduction in ('mean', 'sum')

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        dists = torch.norm((input - target), p=2, dim=(-1))
        if self.reduction == "mean":
            return torch.mean(dists)
        if self.reduction == "sum":
            return torch.sum(dists)


V3_SAMPLE_FILENAMES = ('input_preprocessed_v3.pth.gz', 'input_preprocessed_v3.pth')
WFC_SAMPLE_FILENAMES = ('input_preprocessed_wfc_2x2x1.pth', )
_MASK_REORDER_WARNING_PRINTED = False
_WFC_MASK_REORDER_WARNING_PRINTED = False
_WFC_MASK_REORDER_WARNING_MARKER = ".wfc_mask_reorder_warning_printed"
BOHR_TO_ANG = 0.529177210903

def torch_load_maybe_gzip(path, **kwargs):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return (torch.load)(f, **kwargs)
    return (torch.load)(path, **kwargs)


def _strip_stru_comment(line):
    return line.split("#", 1)[0].strip()


def _stru_floats(line):
    vals = []
    for token in line.replace(",", " ").split():
        try:
            vals.append(float(token))
        except ValueError:
            pass

    return vals


def _find_stru_section(lines, section_name):
    section_name = section_name.upper()
    for (idx, line) in enumerate(lines):
        if line.upper().startswith(section_name):
            return idx
    raise ValueError(f"Missing {section_name} section in STRU")


def _read_abacus_stru_lattice_positions(stru_path):
    lines = [_strip_stru_comment(line) for line in Path(stru_path).read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    lattice_constant = 1.0
    lattice_constant_idx = _find_stru_section(lines, "LATTICE_CONSTANT")
    if lattice_constant_idx + 1 < len(lines):
        lattice_constant = float(lines[lattice_constant_idx + 1].split()[0])

    lattice_vectors_idx = _find_stru_section(lines, "LATTICE_VECTORS")
    lattice_vectors = []
    for line in lines[lattice_vectors_idx + 1:]:
        vals = _stru_floats(line)
        if len(vals) >= 3:
            lattice_vectors.append(vals[:3])
        if len(lattice_vectors) == 3:
            break
    if len(lattice_vectors) != 3:
        raise ValueError(f"Could not parse three LATTICE_VECTORS from {stru_path}")
    lattice_vector = np.asarray(lattice_vectors, dtype=np.float64) * lattice_constant * BOHR_TO_ANG

    atomic_positions_idx = _find_stru_section(lines, "ATOMIC_POSITIONS")
    if atomic_positions_idx + 1 >= len(lines):
        raise ValueError(f"Missing coordinate type after ATOMIC_POSITIONS in {stru_path}")
    coord_type = lines[atomic_positions_idx + 1].lower()
    cursor = atomic_positions_idx + 2
    positions = []
    section_headers = {"ATOMIC_SPECIES", "NUMERICAL_ORBITAL", "LATTICE_CONSTANT",
                       "LATTICE_VECTORS", "ATOMIC_POSITIONS"}
    while cursor < len(lines):
        if lines[cursor].upper() in section_headers:
            break
        species = lines[cursor]
        cursor += 1
        if cursor + 1 >= len(lines):
            raise ValueError(f"Incomplete atomic block for {species!r} in {stru_path}")
        cursor += 1  # magnetization line
        try:
            atom_count = int(float(lines[cursor].split()[0]))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Could not parse atom count near line '{lines[cursor]}' in {stru_path}") from exc
        cursor += 1
        for _ in range(atom_count):
            if cursor >= len(lines):
                raise ValueError(f"Unexpected end of STRU while reading {species} in {stru_path}")
            vals = _stru_floats(lines[cursor])
            if len(vals) < 3:
                raise ValueError(f"Could not parse atomic position line '{lines[cursor]}' in {stru_path}")
            positions.append(vals[:3])
            cursor += 1

    if not positions:
        raise ValueError(f"No atomic positions parsed from {stru_path}")
    positions = np.asarray(positions, dtype=np.float64)
    if coord_type.startswith("direct"):
        positions = (positions - np.floor(positions)) @ lattice_vector
    elif "angstrom" in coord_type:
        pass
    elif "au" in coord_type or "bohr" in coord_type:
        positions = positions * BOHR_TO_ANG
    elif coord_type.startswith("cart"):
        positions = positions * lattice_constant * BOHR_TO_ANG
    else:
        raise ValueError(f"Unsupported ATOMIC_POSITIONS type '{coord_type}' in {stru_path}")
    return (torch.tensor(lattice_vector, dtype=torch.float32),
            torch.tensor(positions, dtype=torch.float32))


def _find_sample_stru(file_path):
    sample_path = Path(file_path).expanduser()
    base_dir = sample_path.parent if sample_path.suffix else sample_path
    source_ids = []
    extra_roots = os.environ.get("NEXTHAM_HK_LOSS_STRU_ROOTS", "")
    root_candidates = [Path(p).expanduser() for p in extra_roots.split(os.pathsep) if p]
    for parent in [base_dir, *list(base_dir.parents)[:5]]:
        for name in ('STRU', 'stru'):
            candidate = parent / name
            if candidate.is_file():
                return candidate
        matches = sorted(parent.glob("*.STRU"))
        if matches:
            return matches[0]

    for parent in [
      base_dir, *list(base_dir.parents)[:5]]:
        source_file = parent / "source_sample.txt"
        if source_file.is_file():
            source_text = source_file.read_text(encoding="utf-8").strip()
            if source_text:
                source_ids.append(source_text)

    for parent in [
      base_dir, *list(base_dir.parents)[:8]]:
        root_candidates.extend([
         parent,
         parent / "hs_data",
         parent / "hs-data-5.20"])

    for source_id in source_ids:
        source_path = Path(source_id).expanduser()
        direct_candidates = []
        if source_path.is_absolute():
            direct_candidates.extend([
             source_path,
             source_path / "STRU",
             source_path.with_name("STRU") if source_path.name != "STRU" else source_path])
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate

        for root in root_candidates:
            for candidate in (root / source_id / "STRU",
             root / source_id / "stru",
             root / source_id):
                if candidate.is_file():
                    return candidate
    return None


def _load_sample_structure_fields(file_path):
    stru_path = _find_sample_stru(file_path)
    if stru_path is None:
        raise FileNotFoundError(f"Could not find STRU beside no-WFC sample {file_path}")
    return _read_abacus_stru_lattice_positions(stru_path)


def get_transform_orb_nspin4_torch(device=None, dtype=torch.float32):
    abacus2deeph = {}
    abacus2deeph[0] = np.eye(1)
    abacus2deeph[1] = np.eye(3)[[1, 2, 0]]
    abacus2deeph[2] = np.eye(5)[[0,3,4,1,2]]
    abacus2deeph[3] = np.eye(7)
    minus_dict = {1:[
      0, 1], 
     2:[
      3, 4], 
     3:[
      1, 2, 5, 6]}
    for (k, v) in minus_dict.items():
        abacus2deeph[k][v] *= -1

    orb_list = [0,0,0,0,1,1,2,2,3,0,0,0,0,1,1,2,2,3]
    mat = block_diag(*[abacus2deeph[l] for l in orb_list])
    return torch.tensor(mat, dtype=dtype, device=device)


def reorder_nspin4_blocks_torch(mask_tensor_raw, transform_matrix=None):
    """
mask_tensor_raw: torch.Tensor, shape (N, 54, 54)
"""
    if transform_matrix is None:
        transform_matrix = get_transform_orb_nspin4_torch(device=(mask_tensor_raw.device),
          dtype=(mask_tensor_raw.dtype))
    x = mask_tensor_raw.reshape(-1, 27, 2, 27, 2)
    x = x.permute(0, 2, 1, 4, 3).reshape(-1, 54, 54)
    return transform_matrix.unsqueeze(0) @ x @ transform_matrix.T.unsqueeze(0)


def _count_mask_h_mismatch(mask_tensor_raw, H_gt, tol=1e-12):
    mask_zero = mask_tensor_raw.real.abs() <= 0.5
    h_nonzero = H_gt.real.abs() > tol
    if torch.is_complex(H_gt):
        h_nonzero = h_nonzero | (H_gt.imag.abs() > tol)
    return torch.count_nonzero(mask_zero & h_nonzero)


def assert_masked_h_overlap_zero(mask_tensor_raw, H_gt, overlap, file_path=None, tol=1e-12):
    """Ensure mask==0 entries are numerically absent from H and S.

The training code treats mask==0 as excluded matrix elements. This is only
equivalent to masking all later H(k)/loss computations if H_gt and overlap
are already zero in those positions.
"""
    mask_zero = mask_tensor_raw.real.abs() <= 0.5
    h_abs = H_gt.abs()
    s_abs = overlap.abs()
    h_bad = mask_zero & (h_abs > tol)
    s_bad = mask_zero & (s_abs > tol)
    h_bad_count = torch.count_nonzero(h_bad)
    s_bad_count = torch.count_nonzero(s_bad)
    if h_bad_count.item() == 0:
        if s_bad_count.item() == 0:
            return
    h_max = h_abs[mask_zero].max().item() if mask_zero.any().item() else 0.0
    s_max = s_abs[mask_zero].max().item() if mask_zero.any().item() else 0.0
    raise ValueError(f"mask==0 entries must have zero H_gt and overlap before loss computation; H_gt_bad={h_bad_count.item()}, overlap_bad={s_bad_count.item()}, max_abs_H_gt_masked={h_max:.6e}, max_abs_overlap_masked={s_max:.6e}, sample={file_path}")


def maybe_reorder_mask_tensor_raw(mask_tensor_raw, H_gt, file_path=None):
    """Use the mask ordering for which mask==0 implies H_gt==0.

Correct mask_tensor_raw has no nonzero H_gt entries in masked-out
positions. If the raw mask violates this but the nspin=4 block-reordered
mask does not, use the reordered mask.
"""
    global _MASK_REORDER_WARNING_PRINTED
    _MASK_REORDER_WARNING_PRINTED = True
    mask_tensor_raw = mask_tensor_raw.real.abs()
    raw_bad = _count_mask_h_mismatch(mask_tensor_raw, H_gt)
    if raw_bad.item() == 0:
        return mask_tensor_raw
    reordered_mask = reorder_nspin4_blocks_torch(mask_tensor_raw).real.abs()
    reordered_bad = _count_mask_h_mismatch(reordered_mask, H_gt)
    if reordered_bad < raw_bad:
        if not _MASK_REORDER_WARNING_PRINTED or reordered_bad.item() != 0:
            print(f"mask_tensor_raw reordered by nspin4 block permutation; raw_bad={raw_bad.item()}, reordered_bad={reordered_bad.item()}, sample={file_path}")
            _MASK_REORDER_WARNING_PRINTED = True
        return reordered_mask
    if not _MASK_REORDER_WARNING_PRINTED:
        print(f"WARNING: mask_tensor_raw appears inconsistent with H_gt and nspin4 block reorder did not improve it; raw_bad={raw_bad.item()}, reordered_bad={reordered_bad.item()}, sample={file_path}")
        _MASK_REORDER_WARNING_PRINTED = True
    return mask_tensor_raw.real.abs()


def reset_wfc_mask_reorder_warning(output_dir, rank):
    global _WFC_MASK_REORDER_WARNING_PRINTED
    _WFC_MASK_REORDER_WARNING_PRINTED = False
    if rank != 0 or not output_dir:
        return
    try:
        os.remove(os.path.join(output_dir, _WFC_MASK_REORDER_WARNING_MARKER))
    except FileNotFoundError:
        pass


def warn_once_wfc_mask_reorder(message, output_dir=None):
    global _WFC_MASK_REORDER_WARNING_PRINTED
    if _WFC_MASK_REORDER_WARNING_PRINTED:
        return
    print(message)
    _WFC_MASK_REORDER_WARNING_PRINTED = True
    if output_dir:
        try:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            Path(output_dir, _WFC_MASK_REORDER_WARNING_MARKER).touch()
        except OSError:
            pass


def maybe_reorder_wfc_mask_tensor_raw(mask_tensor_raw, H_gt, file_path=None, output_dir=None):
    """Warn once and reorder WFC masks whose raw ordering does not match H_gt."""
    mask_tensor_raw = mask_tensor_raw.real.abs()
    raw_bad = _count_mask_h_mismatch(mask_tensor_raw, H_gt)
    if raw_bad.item() == 0:
        return mask_tensor_raw
    reordered_mask = reorder_nspin4_blocks_torch(mask_tensor_raw).real.abs()
    reordered_bad = _count_mask_h_mismatch(reordered_mask, H_gt)
    if reordered_bad < raw_bad:
        warn_once_wfc_mask_reorder(f"WARNING: WFC sample mask_tensor_raw appears to require nspin4 block reorder; reordering automatically. raw_bad={raw_bad.item()}, reordered_bad={reordered_bad.item()}, sample={file_path}",
          output_dir=output_dir)
        return reordered_mask
    return mask_tensor_raw


def _collect_input_paths(dataset_root, mode):
    dataset_root_path = Path(dataset_root).expanduser()
    for dataset_txt in (
     dataset_root_path / f"{mode}_wfc_v3.txt",
     dataset_root_path / "datasets" / f"{mode}_wfc_v3.txt",
     dataset_root_path / f"{mode}_v3.txt",
     dataset_root_path / "datasets" / f"{mode}_v3.txt",
        dataset_root_path / f"{mode}.txt",
        dataset_root_path / "datasets" / f"{mode}.txt"):
        if dataset_txt.is_file():
            return [str(Path(line.strip()).expanduser()) for line in dataset_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    split_dir = dataset_root_path / mode

    if split_dir.is_dir():
        data_dirs = sorted([p for p in split_dir.iterdir() if p.is_dir() and p.name.startswith("data_")],
          key=(lambda p: int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else p.name))
        v3_paths = []
        for data_dir in data_dirs:
            for filename in WFC_SAMPLE_FILENAMES + V3_SAMPLE_FILENAMES:
                candidate = data_dir / filename
                if candidate.is_file():
                    v3_paths.append(str(candidate))
                    break
            else:
                pth_files = sorted(data_dir.glob("*.pth"))
                if pth_files:
                    v3_paths.append(str(pth_files[0]))

        if v3_paths:
            return v3_paths
    raise FileNotFoundError(f"Could not find v3-ready dataset list or files for split '{mode}' under {dataset_root_path}")


def _collect_input_paths_from_roots(dataset_roots, mode):
    if isinstance(dataset_roots, (str, Path)):
        dataset_roots = [
         dataset_roots]
    file_list = []
    for dataset_root in dataset_roots:
        if isinstance(dataset_root, str):
            if "," in dataset_root:
                for split_root in [p.strip() for p in dataset_root.split(",") if p.strip()]:
                    split_files = _collect_input_paths(split_root, mode)
                    print(f"{mode} dataset root {split_root}: {len(split_files)} samples")
                    file_list.extend(split_files)
            else:
                split_files = _collect_input_paths(dataset_root, mode)
                print(f"{mode} dataset root {dataset_root}: {len(split_files)} samples")
                file_list.extend(split_files)
        elif isinstance(dataset_root, Path):
            split_files = _collect_input_paths(dataset_root, mode)
            print(f"{mode} dataset root {dataset_root}: {len(split_files)} samples")
            file_list.extend(split_files)
    return file_list


def _empty_wfc_fields(lattice_vector_torch=None, position_torch=None):
    empty = torch.empty(0)
    empty_long = torch.empty(0, dtype=(torch.long))
    if lattice_vector_torch is None:
        lattice_vector_torch = empty
    if position_torch is None:
        position_torch = empty
    return (
     0,
     lattice_vector_torch,
     position_torch,
     empty_long,
     empty_long,
     empty_long,
     empty,
     empty)


def _collate_variable_samples(samples):
    """Keep variable-size Hamiltonian samples intact for graph batching."""
    return samples


def _source_element_symbol(ele_entry):
    """Read the source-atom symbol from the supported edge-element formats."""
    global ele_dict
    value = ele_entry
    while isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            raise ValueError(f"Empty element entry: {ele_entry!r}")
        else:
            value = value[0]

    symbol = str(value)
    if symbol not in ele_dict:
        raise KeyError(f"Unknown element symbol {symbol!r} in entry {ele_entry!r}")
    return symbol


def _move_tensor_to_device(value, device):
    """Move tensor metadata while preserving scalar Python metadata."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    return value


def _pack_no_wfc_sample(file_path, H0_ds, edge_vec, edge_src, edge_dst, ele_list, H0_raw, overlap_tensor_raw, mask_tensor_raw, delta_H_raw, lattice_vector_torch=None, position_torch=None):
    return (
     
      file_path,
      H0_ds,
      edge_vec,
      edge_src,
      edge_dst,
      ele_list,
      H0_raw,
      overlap_tensor_raw,
      mask_tensor_raw,
      delta_H_raw,
     *_empty_wfc_fields(lattice_vector_torch, position_torch))


def _pack_wfc_sample(sample):
    return (
     sample[0],
     sample[8],
     sample[12],
     sample[13],
     sample[14],
     sample[15],
     sample[18],
     sample[19],
     sample[20],
     sample[21],
     1,
     sample[1],
     sample[2],
     sample[3],
     sample[4],
     sample[5],
     sample[6],
     sample[7])


def _legacy_input_inference_to_v3_sample(file_path, sample, construct_kernel):
    input_data, delta_H = sample[0], sample[1]
    (H0, overlap_tensor, mask_tensor, edge_vec, edge_src, edge_dst, ele_list, _) = input_data
    delta_H = delta_H[0]
    H0_raw = H0 * 13.605698066
    delta_H_raw = delta_H * 13.605698066
    overlap_tensor_raw = overlap_tensor
    mask_tensor_raw = mask_tensor
    H0 = H0_raw.reshape((H0_raw.shape[0], 2, 27, 2, 27))
    ls = [1,1,1,1,3,3,5,5,7]
    H0_convert_list = []
    for d1 in (0, 1):
        for d2 in (0, 1):
            descriptor_list = []
            a = 0
            for i in ls:
                b = 0
                for j in ls:
                    descriptor_list.append(H0[:, d1, a:a + i, d2, b:b + j].reshape(H0.shape[0], -1))
                    b += j

                a += i

            H0_convert_list.append(torch.cat(descriptor_list, dim=(-1)).reshape((-1,
                                                                                 1,
                                                                                 729)))

    H0 = torch.cat(H0_convert_list, dim=1)
    edge_vec = edge_vec.reshape(edge_vec.shape[0], -1)
    edge_src = edge_src.reshape(-1)
    edge_dst = edge_dst.reshape(-1)
    H0_ds = construct_kernel.get_net_out(H0)
    return _pack_no_wfc_sample(file_path, H0_ds, edge_vec, edge_src, edge_dst, ele_list, H0_raw, overlap_tensor_raw, mask_tensor_raw, delta_H_raw)


def _normalize_no_wfc_sample(file_path, sample, construct_kernel=None):
    if isinstance(sample, (tuple, list)):
        if len(sample) == 9:
            return _pack_no_wfc_sample(file_path, *sample)
        if isinstance(sample, (tuple, list)):
            if len(sample) == 22:
                return _pack_wfc_sample(sample)
            if isinstance(sample, (tuple, list)):
                if len(sample) == 18:
                    return sample
        if isinstance(sample, (tuple, list)):
            if len(sample) == 2:
                if construct_kernel is None:
                    raise ValueError(f"construct_kernel is required for legacy input_inference payload in {file_path}")
                return _legacy_input_inference_to_v3_sample(file_path, sample, construct_kernel)
    raise ValueError(f'Unsupported sample payload in {file_path}: type={type(sample).__name__}, len={len(sample) if hasattr(sample, "__len__") else "NA"}')


class Material_Project_Dataset(torch.utils.data.Dataset):

    def __init__(self, mode, construct_kernel, device, dataset_root='datasets/', replay_ratio=None, replay_seed=1):
        super().__init__()
        self.mode = mode
        self.construct_kernel = construct_kernel
        self.samples = []
        self.label_norm_tensor = None
        self.descriptor_norm_tensor = None
        self.norm_mask_tensor = None
        self.replay_pool = None
        self.new_sample_files = None
        self.replay_count = 0
        self.replay_seed = replay_seed
        time1 = time.time()
        if replay_ratio is None:
            self.file_list = _collect_input_paths_from_roots(dataset_root, mode)
        else:
            if replay_ratio <= 0:
                raise ValueError(f"--replay-ratio must be positive, got {replay_ratio}")
            if not isinstance(dataset_root, (list, tuple)) or len(dataset_root) < 2:
                raise ValueError("Replay requires at least two data paths: replay pool first, new data second.")
            self.replay_pool = _collect_input_paths(dataset_root[0], mode)
            self.new_sample_files = _collect_input_paths_from_roots(dataset_root[1:], mode)
            self.replay_count = int(round(replay_ratio * len(self.new_sample_files)))
            if self.replay_count > len(self.replay_pool):
                raise ValueError(f"Requested {self.replay_count} replay samples for {mode}, but the replay pool contains only {len(self.replay_pool)} samples.")
            self.resample_replay(epoch=0)
            print(f"{mode} replay: {self.replay_count} original + {len(self.new_sample_files)} new samples")
        print("total load time: ", time.time() - time1)
        print("len of self.samples: ", len(self.file_list))

    def resample_replay(self, epoch):
        if self.replay_pool is None:
            return
        rng = random.Random(self.replay_seed + epoch)
        replay_files = rng.sample(self.replay_pool, self.replay_count)
        self.file_list = replay_files + self.new_sample_files

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        sample = torch_load_maybe_gzip(file_path, map_location="cpu")
        return _normalize_no_wfc_sample(file_path, sample, self.construct_kernel)


def save_sample(sample, save_dir, sample_name):
    """Save individual sample as a .pth file."""
    os.makedirs(save_dir, exist_ok=True)
    sample_path = os.path.join(save_dir, f"{sample_name}.pth")
    torch.save(sample, sample_path)


def get_material_project_dataset(construct_kernel, device, dataset_root, replay_ratio=None, replay_seed=1):
    """Process and save datasets individually for train, val, test."""
    datasets = {}
    datasets["train"], datasets["val"] = Material_Project_Dataset("train",
      construct_kernel, device, dataset_root=dataset_root, replay_ratio=replay_ratio,
      replay_seed=replay_seed), Material_Project_Dataset("val",
      construct_kernel, device, dataset_root=dataset_root, replay_ratio=replay_ratio,
      replay_seed=replay_seed)
    return (
     datasets["train"], datasets["val"])


def get_hamiltonian_size(args, spinful):
    dataset_info = AttributeDict(spinful=spinful, index_to_Z=(torch.Tensor([idx for idx in range(118)]).long()), Z_to_index=(torch.Tensor([idx for idx in range(118)]).long()), orbital_types=[[0,0,0,0,1,1,2,2,3]])
    (_, _, net_out_irreps, net_out_info) = config_set_target(dataset_info, args, verbose="target.txt")
    irreps_edge = net_out_irreps
    js = net_out_info.js
    spinful = dataset_info.spinful
    no_parity = args.no_parity
    if_sort = args.convert_net_out
    construct_kernel = e3TensorDecomp(irreps_edge, js,
      default_dtype_torch=(torch.get_default_dtype()),
      spinful=spinful,
      no_parity=no_parity,
      if_sort=if_sort,
      device_torch=(torch.device("cuda" if torch.cuda.is_available() else "cpu")))
    construct_kernel_cpu = e3TensorDecomp(irreps_edge, js,
      default_dtype_torch=(torch.get_default_dtype()),
      spinful=spinful,
      no_parity=no_parity,
      if_sort=if_sort,
      device_torch=(torch.device("cpu")))
    return (
     irreps_edge, construct_kernel, construct_kernel_cpu)


def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_ddp():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    return (
     rank, world_size, local_rank, device)


def cleanup_ddp():
    if dist.is_available():
        if dist.is_initialized():
            dist.destroy_process_group()


def _make_batch_scheduler_args(args, updates_per_epoch):
    scheduler_args = copy.copy(args)
    scheduler_args.sched_on_updates = True
    return scheduler_args


def _step_lr_schedulers_per_batch(lr_schedulers, update_idx):
    if lr_schedulers is None:
        return
    for lr_scheduler in lr_schedulers:
        if lr_scheduler is None:
            pass
        elif hasattr(lr_scheduler, "step_update"):
            lr_scheduler.step_update(update_idx)
        else:
            lr_scheduler.step(update_idx)


def main(args):
    if args.with_trace:
        raise ValueError("train_val_no_wfc_v3.py uses the slim no-trace v3 payload and does not support --with-trace.")
    (rank, world_size, local_rank, device) = setup_ddp()
    is_master = rank == 0
    _log = FileLogger(is_master=is_master, is_rank0=is_master, output_dir=(args.output_dir))
    reset_wfc_mask_reorder_warning(args.output_dir, rank)
    if dist.is_available():
        if dist.is_initialized():
            dist.barrier()
        _log.info(args)
        (irreps_edge, construct_kernel, construct_kernel_cpu) = get_hamiltonian_size(args, spinful=True)
        mean = 0.0
        std = 1.0
        set_seed(args.seed + rank)
        create_model = model_entrypoint(args.model_name)
        devices = [
         [
          f"cuda:{local_rank}"]]
        model = create_model(irreps_in=(args.input_irreps),
          irreps_edge=irreps_edge,
          radius=(args.radius),
          num_basis=(args.num_basis),
          task_mean=mean,
          task_std=std,
          atomref=None,
          start_layer=(args.start_layer),
          drop_path_rate=(args.drop_path),
          with_trace=(args.with_trace),
          trace_out_len=(args.trace_out_len),
          use_w2v=False).to(device)
        checkpoint_path = getattr(args, "checkpoint_path1", None)
        if checkpoint_path is not None:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            ckpt_state_dict = state_dict.get("state_dict", state_dict)
            current_model_dict = model.state_dict()
            compatible_state_dict = {k: v for k, v in ckpt_state_dict.items() if v.size() == current_model_dict[k].size()}
            (missing_keys, unexpected_keys) = model.load_state_dict(compatible_state_dict, strict=False)
            _log.info(f"rank: {rank}")
            _log.info(f"  - Successfully loaded keys: {len(compatible_state_dict)}")
            _log.info(f"  - Missing keys (kept original): {len(missing_keys)}")
            if unexpected_keys:
                _log.info(f"  - Unexpected keys in checkpoint: {len(unexpected_keys)}")
        else:
            _log.info(f"rank: {rank} - no pre-trained model")
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        models = [model]
        n_parameters = sum((p.numel() for p in model.module.parameters()))
        if rank == 0:
            _log.info("Number of params: {}".format(n_parameters))
        streams = [None]
        _log.info("Dataset root: {}".format(args.data_path))
        (train_dataset, val_dataset) = get_material_project_dataset(construct_kernel=construct_kernel_cpu,
          device=(devices[0][0]),
          dataset_root=(args.data_path),
          replay_ratio=(args.replay_ratio),
          replay_seed=(args.seed))
        if rank == 0:
            _log.info("")
            _log.info("Training set size:   {}".format(len(train_dataset)))
            _log.info("Validation set size: {}".format(len(val_dataset)))
        from tg_src.graph import Collater
        train_sampler = DistributedSampler(train_dataset,
          num_replicas=world_size,
          rank=rank,
          shuffle=True,
          drop_last=False)
        val_sampler = DistributedSampler(val_dataset,
          num_replicas=world_size,
          rank=rank,
          shuffle=False,
          drop_last=False)
        train_loader_kwargs = dict(
          batch_size=args.batch_size,
          sampler=train_sampler,
          num_workers=args.workers,
          pin_memory=args.pin_mem,
          collate_fn=_collate_variable_samples)
        if args.workers > 0:
            train_loader_kwargs["prefetch_factor"] = 1
        train_loader = DataLoader(train_dataset, **train_loader_kwargs)

        # Validation starts immediately after a full training epoch. Avoid
        # multiplying the memory cost of large decompressed v3 samples across
        # every DDP rank and several prefetch workers.
        val_loader_kwargs = dict(
          batch_size=args.eval_batch_size,
          sampler=val_sampler,
          num_workers=args.eval_workers,
          pin_memory=False,
          collate_fn=_collate_variable_samples)
        if args.eval_workers > 0:
            val_loader_kwargs["prefetch_factor"] = 1
        val_loader = DataLoader(val_dataset, **val_loader_kwargs)
        updates_per_epoch = len(train_loader)
        scheduler_args = _make_batch_scheduler_args(args, updates_per_epoch)
        params = list(filter((lambda p: p.requires_grad), model.parameters()))
        optimizer_h = torch.optim.Adam(params, lr=(args.lr), betas=(0.9, 0.999))
        optimizers = [optimizer_h]
        (lr_scheduler_h, _) = create_scheduler(scheduler_args, optimizer_h, updates_per_epoch=updates_per_epoch)
        lr_schedulers = [lr_scheduler_h]
        _step_lr_schedulers_per_batch(lr_schedulers, 0)
        if rank == 0:
            _log.info(f"LR scheduler steps per epoch: {updates_per_epoch}")
        criterion = MaskedMAELosswithGuage().to(device)
        if args.compute_stats:
            if rank == 0:
                compute_stats(train_loader, max_radius=(args.radius), logger=_log, print_freq=(args.print_freq))
            cleanup_ddp()
            return
        best_metrics = {'val_epoch':0, 
         'test_epoch':0,  'val_ham_err':float("inf"), 
         'val_trace_err':float("inf"),  'test_ham_err':float("inf"), 
         'test_trace_err':float("inf")}
        epoch = 0
        best_val_err = float("inf")
        while epoch < args.epochs:
            epoch_start_time = time.perf_counter()
            train_dataset.resample_replay(epoch)
            train_sampler.set_epoch(epoch)
            if rank == 0 and train_dataset.replay_pool is not None:
                _log.info(f"Epoch {epoch} replay resampled: {train_dataset.replay_count} original + {len(train_dataset.new_sample_files)} new samples")

            # Every DDP rank must execute the forward/backward loops so that
            # gradient all-reduces have a matching participant on each rank.
            train_err = train_eval_one_epoch(args=args,
              models=models,
              devices=devices,
              streams=streams,
              criterion=criterion,
              data_loader=train_loader,
              optimizers=optimizers,
              epoch=epoch,
              print_freq=(args.print_freq),
              logger=_log,
              construct_kernel=construct_kernel,
              lr_schedulers=lr_schedulers,
              updates_per_epoch=updates_per_epoch)
            gc.collect()
            torch.cuda.empty_cache()
            with torch.inference_mode():
                val_err = train_eval_one_epoch(args=args, models=models, devices=devices, streams=streams, criterion=criterion, data_loader=val_loader, optimizers=optimizers, epoch=epoch, print_freq=(args.print_freq), logger=_log, construct_kernel=construct_kernel, train=False, print_progress=True)
            if rank == 0:
                torch.save({"state_dict": (models[0].module.state_dict() if hasattr(models[0], "module") else models[0].state_dict())}, os.path.join(args.output_dir, "model_range0_curr.pth.tar"))
                if val_err < best_val_err:
                    best_val_err = val_err
                    net = models[0].module if hasattr(models[0], "module") else models[0]
                    torch.save({"state_dict": net.state_dict(), "epoch": epoch,
                                "validation_mae": float(val_err)},
                               os.path.join(args.output_dir, "best.pth.tar"))
                epoch_time = time.perf_counter() - epoch_start_time
                _log.info(f"Epoch {epoch} finished in {epoch_time:.2f} seconds")
            epoch += 1

    cleanup_ddp()


def _dist_is_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def _reduce_mean(tensor: torch.Tensor):
    if not _dist_is_avail_and_initialized():
        return tensor
    rt = tensor.detach().clone()
    dist.all_reduce(rt, op=(dist.ReduceOp.SUM))
    rt /= dist.get_world_size()
    return rt


def train_eval_one_epoch(args, models: list, devices: list, streams: list,
                        criterion: torch.nn.Module, data_loader: Iterable,
                        optimizers: list, epoch: int, print_freq: int = 100,
                        logger=None, construct_kernel=None, train=True,
                        print_progress=False, lr_schedulers=None,
                        updates_per_epoch=None):
    global ele_dict
    model = models[0]
    optimizer = optimizers[0]
    device = torch.device(devices[0][0]) if isinstance(devices[0][0], str) else devices[0][0]
    rank = dist.get_rank() if _dist_is_avail_and_initialized() else 0
    wfc_criterion = MaskedWALoss_Guage(
        factor_pspace=0.002, factor_qspace=0.001,
        factor_overlap=0.0015, factor_hk=0,
    ).to(device)

    hk_loss_ratio = float(getattr(args, "hk_loss_weight", 1.0))
    if not 0.0 <= hk_loss_ratio <= 1.0:
        raise ValueError(f"--hk-loss-weight must be in [0, 1], got {hk_loss_ratio}")
    hk_train_kpoints = max(1, int(getattr(args, "hk_train_kpoints", 8)))
    band_loss_weight = float(getattr(args, "band_loss_weight", 0.0))
    if not 0.0 <= band_loss_weight <= 1.0:
        raise ValueError(f"--band-loss-weight must be in [0, 1], got {band_loss_weight}")
    band_loss_kpoints = max(1, int(getattr(args, "band_loss_kpoints", 2)))
    band_loss_interval = max(1, int(getattr(args, "band_loss_interval", 4)))
    band_loss_bands = max(1, int(getattr(args, "band_loss_bands", 16)))
    band_loss_max_dim = max(0, int(getattr(args, "band_loss_max_dim", 512)))
    fermi_loss_weight = float(getattr(args, "fermi_loss_weight", 0.0))
    if not 0.0 <= fermi_loss_weight <= 1.0:
        raise ValueError(f"--fermi-loss-weight must be in [0, 1], got {fermi_loss_weight}")
    fermi_window_min = float(getattr(args, "fermi_window_min", -6.0))
    fermi_window_max = float(getattr(args, "fermi_window_max", 4.0))
    if fermi_window_min >= fermi_window_max:
        raise ValueError("--fermi-window-min must be smaller than --fermi-window-max")
    fermi_reference_cutoff = float(getattr(args, "fermi_reference_cutoff", 10.0))

    if train:
        model.train()
        if epoch > 130:
            wfc_criterion._switch_wa_loss_mse()
        criterion.train()
        wfc_criterion.train()
    else:
        model.eval()
        wfc_criterion._switch_wa_loss_mae()
        wfc_criterion.eval()

    loss_metrics = {'ham': AverageMeter(), 'trace': AverageMeter(), 'baseline_ham': AverageMeter()}
    mae_metrics = {
        'ham': AverageMeter(), 'ham_lt_10': AverageMeter(), 'ham_10_100': AverageMeter(),
        'ham_100_1000': AverageMeter(), 'ham_gt_1000': AverageMeter(), 'trace': AverageMeter(),
        'baseline_ham': AverageMeter(), 'baseline_ham_lt_10': AverageMeter(),
        'baseline_ham_10_100': AverageMeter(), 'baseline_ham_l00_1000': AverageMeter(),
        'baseline_ham_gt_1000': AverageMeter(), 'ham_ratio': AverageMeter(),
        'ham_lt_10_ratio': AverageMeter(), 'ham_10_100_ratio': AverageMeter(),
        'ham_100_1000_ratio': AverageMeter(), 'ham_gt_1000_ratio': AverageMeter(),
        'ham_on_site': AverageMeter(), 'ham_1_2': AverageMeter(), 'ham_2_4': AverageMeter(),
        'ham_4_6': AverageMeter(), 'hk': AverageMeter(), 'band': AverageMeter(),
        'fermi': AverageMeter(),
    }
    sample_num = 0
    previous_sample_num = 0
    MAE_metric = MaskedMAELosswithGuage()
    ls = [1, 1, 1, 1, 3, 3, 5, 5, 7]
    range_dis = [0.0, 6.0]
    ham_loss_mode = getattr(args, "ham_loss_mode", "original")

    for step, data_batch in enumerate(data_loader):
        if isinstance(data_batch, tuple):
            data_batch = [data_batch]
        if train:
            optimizer.zero_grad(set_to_none=True)

        records = []
        h0_parts, edge_vec_parts, edge_src_parts, edge_dst_parts = [], [], [], []
        node_atom_parts, batch_parts = [], []
        node_offset = 0
        edge_counts = []
        for sample in data_batch:
            (file_path, H0_ds, edge_vec, edge_src, edge_dst, ele_list,
             H0_raw, overlap_tensor_raw, mask_tensor_raw, delta_H_raw,
             has_wfc, lattice_vector_torch, position_torch, tot_basis_num_torch,
             band_cut_index_torch, tot_kunm_torch, kpt_torch,
             eigenvectors_enlager_torch) = sample
            edge_vec = edge_vec.to(device, non_blocking=True)
            edge_src = edge_src.to(torch.int64).to(device, non_blocking=True)
            edge_dst = edge_dst.to(torch.int64).to(device, non_blocking=True)
            H0_ds = H0_ds.to(device, non_blocking=True)
            H0_raw = H0_raw.to(device, non_blocking=True)
            overlap_tensor_raw = overlap_tensor_raw.to(device, non_blocking=True)
            mask_tensor_raw = mask_tensor_raw.to(device, non_blocking=True).real.abs()
            delta_H_raw = delta_H_raw.to(device, non_blocking=True)
            node_num_i = max(int(edge_src.max().item()) + 1, int(edge_dst.max().item()) + 1)
            node_atom_i = [-1 for _ in range(node_num_i)]
            for ele_idx in range(len(ele_list)):
                atom_idx = int(edge_src[ele_idx].item())
                node_atom_i[atom_idx] = ele_dict[_source_element_symbol(ele_list[ele_idx])]
            if any(atom_id < 0 for atom_id in node_atom_i):
                raise ValueError(f"Could not assign all atom types for {file_path}")
            node_atom_i = torch.tensor(node_atom_i, dtype=torch.long, device=device)
            # Crop only the network graph; losses use the full H and S.
            network_edges = torch.where(edge_vec.norm(dim=-1) < 7.0)[0]
            records.append({
                'network_edges': network_edges,
                'file_path': file_path, 'edge_vec': edge_vec, 'edge_src': edge_src,
                'edge_dst': edge_dst, 'H0_raw': H0_raw, 'overlap': overlap_tensor_raw,
                'mask': mask_tensor_raw, 'delta_H_raw': delta_H_raw,
                'has_wfc': bool(has_wfc.item()) if torch.is_tensor(has_wfc) else bool(has_wfc),
                'lattice': lattice_vector_torch, 'position': position_torch,
                'tot_basis_num': tot_basis_num_torch, 'band_cut_index': band_cut_index_torch,
                'tot_kunm': tot_kunm_torch, 'kpt': kpt_torch,
                'eigenvectors': eigenvectors_enlager_torch,
            })
            h0_parts.append(H0_ds[network_edges])
            edge_vec_parts.append(edge_vec[network_edges])
            edge_src_parts.append(edge_src[network_edges] + node_offset)
            edge_dst_parts.append(edge_dst[network_edges] + node_offset)
            node_atom_parts.append(node_atom_i)
            batch_parts.append(torch.full((node_num_i,), len(records) - 1,
                                          dtype=torch.int32, device=device))
            edge_counts.append(network_edges.numel())
            node_offset += node_num_i

        H0_ds_batch = torch.cat(h0_parts, dim=0)
        edge_vec_batch = torch.cat(edge_vec_parts, dim=0)
        edge_src_batch = torch.cat(edge_src_parts, dim=0)
        edge_dst_batch = torch.cat(edge_dst_parts, dim=0)
        node_atom_batch = torch.cat(node_atom_parts, dim=0)
        batch = torch.cat(batch_parts, dim=0)
        pred_h_batch, _, _ = model(
            weak_ham_in=H0_ds_batch, node_num=node_offset,
            edge_src=edge_src_batch, edge_dst=edge_dst_batch, edge_vec=edge_vec_batch,
            batch=batch, node_atom=node_atom_batch, use_sep=True, range_dis=range_dis,
        )
        pred_h_batch = construct_kernel.get_H(pred_h_batch)
        pred_h_parts = torch.split(pred_h_batch, edge_counts, dim=0)
        sample_results = []

        for record, pred_h in zip(records, pred_h_parts):
            file_path = record['file_path']
            edge_vec, edge_src, edge_dst = record['edge_vec'], record['edge_src'], record['edge_dst']
            H0_raw, overlap_tensor_raw = record['H0_raw'], record['overlap']
            mask_tensor_raw, delta_H_raw = record['mask'], record['delta_H_raw']
            H_gt = delta_H_raw + H0_raw
            delta_H_pred_real = reverse_transform_matrix(pred_h[:, 0, :].real, ls)
            H_pred = H0_raw.clone().reshape(-1, 2, 27, 2, 27)
            network_edges = record['network_edges']
            delta_H_pred_real = delta_H_pred_real.to(H_pred.real.dtype)
            H_pred[:, 0, :, 0, :].real[network_edges] += delta_H_pred_real
            H_pred[:, 1, :, 1, :].real[network_edges] += delta_H_pred_real
            if not record['has_wfc']:
                mask_tensor_raw = maybe_reorder_mask_tensor_raw(mask_tensor_raw, H_gt, file_path=file_path)
            else:
                mask_tensor_raw = maybe_reorder_wfc_mask_tensor_raw(
                    mask_tensor_raw, H_gt, file_path=file_path, output_dir=args.output_dir)
            assert_masked_h_overlap_zero(mask_tensor_raw, H_gt, overlap_tensor_raw, file_path=file_path)
            H_pred = H_pred.reshape(-1, 54, 54) * mask_tensor_raw
            mae_band = None
            loss_fermi = None

            if ham_loss_mode == 'full_hk':
                loss_hk = None
                loss_hr = None
                loss_band = None
                compute_band = band_loss_weight > 0.0 and (not train or step % band_loss_interval == 0)
                if hk_loss_ratio > 0.0 or compute_band:
                    lattice = _move_tensor_to_device(record['lattice'], device)
                    position = _move_tensor_to_device(record['position'], device)
                    tot_kunm = _move_tensor_to_device(record['tot_kunm'], device)
                    kpt_data = _move_tensor_to_device(record['kpt'], device)
                    if lattice.numel() == 0 or position.numel() == 0:
                        lattice, position = _load_sample_structure_fields(file_path)
                        lattice = lattice.to(device, non_blocking=True)
                        position = position.to(device, non_blocking=True)
                    wfc_criterion.get_R_list(edge_vec, edge_src, edge_dst, lattice, position,
                                             file_path=file_path)
                    kpt_coord = wfc_criterion.select_train_kpoints(
                        kpt_data=kpt_data, tot_kunm_torch=tot_kunm,
                        num_kpoints=hk_train_kpoints, device=device)
                    hk_diff = wfc_criterion.cal_hk_vectorized(
                        edge_src, edge_dst, H_pred - H_gt, kpt_coord)
                    overlap_k = wfc_criterion.cal_hk_vectorized(
                        edge_src, edge_dst, overlap_tensor_raw, kpt_coord)
                    if hk_loss_ratio > 0.0:
                        wfc_criterion.grep_min_mu_hk_from_diff(hk_diff, overlap_k, gauge_correct=True)
                        loss_hk = wfc_criterion.cal_hk_loss_from_diff(hk_diff, overlap_k).real
                    if compute_band:
                        band_kpt_coord = kpt_coord[:band_loss_kpoints]
                        hk_pred_band = wfc_criterion.cal_hk_vectorized(
                            edge_src, edge_dst, H_pred, band_kpt_coord)
                        hk_gt_band = wfc_criterion.cal_hk_vectorized(
                            edge_src, edge_dst, H_gt, band_kpt_coord)
                        overlap_band = wfc_criterion.cal_hk_vectorized(
                            edge_src, edge_dst, overlap_tensor_raw, band_kpt_coord)
                        loss_band, mae_band = wfc_criterion.cal_band_loss(
                            hk_pred_band, hk_gt_band, overlap_band,
                            band_cut_index=record['band_cut_index'],
                            num_bands=band_loss_bands, max_dim=band_loss_max_dim,
                            file_path=file_path, return_mae=True, gauge_correct=True)
                        if loss_band is not None:
                            loss_band = loss_band.real
                if hk_loss_ratio < 1.0:
                    _, loss_hr = criterion(H_pred, H_gt, overlap_tensor_raw, mask_tensor_raw,
                                           gauge_correct=True)
                if hk_loss_ratio == 1.0:
                    base_loss = loss_hk
                elif hk_loss_ratio == 0.0:
                    base_loss = loss_hr
                else:
                    base_loss = hk_loss_ratio * loss_hk + (1.0 - hk_loss_ratio) * loss_hr
                if band_loss_weight > 0.0 and loss_band is not None:
                    loss_h = (1.0 - band_loss_weight) * base_loss + band_loss_weight * loss_band
                else:
                    loss_h = base_loss
            elif record['has_wfc']:
                lattice = _move_tensor_to_device(record['lattice'], device)
                position = _move_tensor_to_device(record['position'], device)
                tot_basis_num = _move_tensor_to_device(record['tot_basis_num'], device)
                band_cut_index = _move_tensor_to_device(record['band_cut_index'], device)
                tot_kunm = _move_tensor_to_device(record['tot_kunm'], device)
                kpt_data = _move_tensor_to_device(record['kpt'], device)
                eigenvectors = _move_tensor_to_device(record['eigenvectors'], device)
                wfc_criterion.get_R_list(edge_vec, edge_src, edge_dst, lattice, position,
                                         file_path=file_path)
                kpt_coord, eigenvectors_p, eigenvectors_q = wfc_criterion.divide_space(
                    tot_kunm, tot_basis_num, kpt_data, band_cut_index, eigenvectors)
                p1, q1, pq1 = wfc_criterion.cal_wfc_hk_vectorized(
                    edge_src, edge_dst, H_gt, kpt_coord, eigenvectors_p, eigenvectors_q)
                wfc_criterion.grep_min_mu(p1, q1, p1, q1, H_gt, H_gt,
                                          overlap_tensor_raw, mask_tensor_raw, gauge_correct=True)
                same_loss = wfc_criterion.cal_loss(p1, q1, pq1, p1, q1, pq1,
                                                    H_gt, H_gt, overlap_tensor_raw).real
                assert same_loss.detach().item() == 0.0
                p2, q2, pq2 = wfc_criterion.cal_wfc_hk_vectorized(
                    edge_src, edge_dst, H_pred, kpt_coord, eigenvectors_p, eigenvectors_q)
                wfc_criterion.grep_min_mu(p1, q1, p2, q2, H_gt, H_pred,
                                          overlap_tensor_raw, mask_tensor_raw, gauge_correct=True)
                loss_h = wfc_criterion.cal_loss(p1, q1, pq1, p2, q2, pq2,
                                                 H_gt, H_pred, overlap_tensor_raw).real
                if fermi_loss_weight > 0.0:
                    loss_fermi = wfc_criterion.cal_fermi_loss(
                        p1, q1, pq1, p2, q2, pq2, band_cut_index,
                        window_min=fermi_window_min,
                        window_max=fermi_window_max,
                        reference_cutoff=fermi_reference_cutoff)
                    if loss_fermi is not None:
                        loss_fermi = loss_fermi.real
                        loss_h = ((1.0 - fermi_loss_weight) * loss_h
                                  + fermi_loss_weight * loss_fermi)
            else:
                _, loss_h = criterion(H_pred, H_gt, overlap_tensor_raw, mask_tensor_raw,
                                      gauge_correct=True)

            if torch.isnan(loss_h).any() or torch.isinf(loss_h).any():
                print(f'nan or inf loss in {file_path}')
                continue
            _, mae_ham = MAE_metric(H_pred.detach(), H_gt.detach(),
                                    overlap_tensor_raw.detach(), mask_tensor_raw.detach())
            _, mae_baseline_ham = MAE_metric(H0_raw.detach(), H_gt.detach(),
                                             overlap_tensor_raw.detach(), mask_tensor_raw.detach())
            mae_hk = None
            if ham_loss_mode == 'full_hk' and hk_loss_ratio > 0.0:
                hk_mae_kpoints = wfc_criterion.select_hk_mae_kpoints(
                    kpt_data=record['kpt'], num_kpoints=64, sample_kpoints=8, device=device)
                with torch.no_grad():
                    mae_hk = wfc_criterion.cal_hk_mae_averaged(
                        edge_src, edge_dst, H_pred.detach() - H_gt.detach(),
                        overlap_tensor_raw.detach(), hk_mae_kpoints)
            sample_results.append({'loss': loss_h, 'mae': mae_ham,
                                   'baseline_mae': mae_baseline_ham, 'mae_hk': mae_hk,
                                   'mae_band': mae_band.detach() if mae_band is not None else None,
                                   'loss_fermi': loss_fermi.detach() if loss_fermi is not None else None})

        if not sample_results:
            continue
        loss_all = torch.stack([result['loss'] for result in sample_results]).mean()
        if train:
            loss_all.backward()
            for optimizer_i in optimizers:
                optimizer_i.step()
            if lr_schedulers is not None and updates_per_epoch is not None:
                _step_lr_schedulers_per_batch(lr_schedulers,
                                              epoch * updates_per_epoch + step + 1)
        previous_sample_num = sample_num
        sample_num += len(sample_results)
        for result in sample_results:
            loss_reduce = _reduce_mean(result['loss'])
            mae_reduce = _reduce_mean(result['mae'])
            baseline_reduce = _reduce_mean(result['baseline_mae'])
            loss_metrics['ham'].update(loss_reduce.item(), n=1)
            mae_metrics['ham'].update(mae_reduce.item(), n=1)
            mae_metrics['baseline_ham'].update(baseline_reduce.item(), n=1)
            mae_metrics['trace'].update(0.0, n=1)
            if result['mae_hk'] is not None:
                mae_metrics['hk'].update(_reduce_mean(result['mae_hk']).item(), n=1)

        band_values = [result['mae_band'] for result in sample_results
                       if result['mae_band'] is not None]
        if band_values:
            local_band_sum = torch.stack(band_values).sum().to(device)
        else:
            local_band_sum = torch.zeros((), device=device)
        band_stats = torch.stack((local_band_sum,
                                  torch.tensor(float(len(band_values)), device=device)))
        if _dist_is_avail_and_initialized():
            dist.all_reduce(band_stats, op=dist.ReduceOp.SUM)
        global_band_count = int(band_stats[1].item())
        if global_band_count > 0:
            mae_metrics['band'].update(
                (band_stats[0] / band_stats[1]).item(), n=global_band_count)

        fermi_values = [result['loss_fermi'] for result in sample_results
                        if result['loss_fermi'] is not None]
        if fermi_values:
            local_fermi_sum = torch.stack(fermi_values).sum().to(device)
        else:
            local_fermi_sum = torch.zeros((), device=device)
        fermi_stats = torch.stack((local_fermi_sum,
                                   torch.tensor(float(len(fermi_values)), device=device)))
        if _dist_is_avail_and_initialized():
            dist.all_reduce(fermi_stats, op=dist.ReduceOp.SUM)
        global_fermi_count = int(fermi_stats[1].item())
        if global_fermi_count > 0:
            mae_metrics['fermi'].update(
                (fermi_stats[0] / fermi_stats[1]).item(), n=global_fermi_count)

        if rank == 0 and (step % print_freq == 0 or step == len(data_loader) - 1):
            current_lr = optimizer.param_groups[0]['lr']
            info = (f'[{step}/{len(data_loader)}] loss_ham: {loss_metrics["ham"].avg:.3g}, '
                    f'ham_MAE: {mae_metrics["ham"].avg:.3g}, '
                    f'baseline_ham_MAE: {mae_metrics["baseline_ham"].avg:.3g}, lr: {current_lr:.3g}')
            if ham_loss_mode == 'full_hk' and hk_loss_ratio > 0.0:
                info += f', hk_MAE: {mae_metrics["hk"].avg:.3g}'
            if band_loss_weight > 0.0:
                band_mae = f'{mae_metrics["band"].avg:.3g}' if mae_metrics['band'].count else 'n/a'
                info += f', band_MAE: {band_mae} eV'
            if fermi_loss_weight > 0.0:
                fermi_loss = (f'{mae_metrics["fermi"].avg:.3g}'
                              if mae_metrics['fermi'].count else 'n/a')
                info += f', fermi_loss: {fermi_loss}'
            if logger is not None:
                logger.info(info)
        if sample_num // 1000 > previous_sample_num // 1000 and rank == 0:
            torch.save({'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict()},
                       os.path.join(args.output_dir, 'model_range0_curr.pth.tar'))

    torch.cuda.empty_cache()
    return mae_metrics['ham'].avg

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Training equivariant networks on Material Project", parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
