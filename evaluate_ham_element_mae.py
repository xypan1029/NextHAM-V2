#!/usr/bin/env python3
"""Inference-only per-structure, aS-aligned Hamiltonian element MAE.

Output (no header): source_path structure_id MAE_eV 0 0 0 elements...
The three zeros are requested runtime placeholders, NOT measurements.
Uses the current train_val_no_wfc data conversion and H reconstruction.
Only load trusted torch checkpoints/datasets (pickle deserialization).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
import torch.distributed as dist

# ================= User configuration: edit here, then run this file =================
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = 'datasets'
# None: discover only the test split under DATASET_ROOT.
# To use a particular list, put its absolute path here (no CLI option needed).
TEST_LIST = None
CHECKPOINT_PATH = 'runs/best.pth.tar'
OUTPUT_DIR = 'results/elements'
RESULT_FILE = 'test_mae.txt'
DEVICE = None  # None: automatic; or 'cpu', 'cuda:0', etc.
MAX_SAMPLES = -1  # -1: all test samples
# ===================================================================================

# Install next to train_val_no_wfc.py in the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_val_no_wfc as trainer

LS = [1, 1, 1, 1, 3, 3, 5, 5, 7]


def load_trusted(path):
    return trainer.torch_load_maybe_gzip(path, map_location='cpu', weights_only=False)


def build_kernel(args, device):
    info = trainer.AttributeDict(
        spinful=True,
        index_to_Z=torch.arange(118), Z_to_index=torch.arange(118),
        orbital_types=[[0, 0, 0, 0, 1, 1, 2, 2, 3]],
    )
    _, _, irreps, net_info = trainer.config_set_target(
        info, args, verbose=str(Path(args.output_dir) / f'target_rank{args.rank}.txt'))

    def kernel(on_device):
        return trainer.e3TensorDecomp(
            irreps, net_info.js, default_dtype_torch=torch.get_default_dtype(),
            spinful=True, no_parity=args.no_parity, if_sort=args.convert_net_out,
            device_torch=on_device)
    return irreps, kernel(device), kernel(torch.device('cpu'))


def build_model(args, irreps, device):
    model = trainer.model_entrypoint(args.model_name)(
        irreps_in=args.input_irreps, irreps_edge=irreps, radius=args.radius,
        num_basis=args.num_basis, task_mean=0.0, task_std=1.0, atomref=None,
        start_layer=args.start_layer, drop_path_rate=args.drop_path,
        with_trace=False, trace_out_len=args.trace_out_len, use_w2v=False).to(device)
    payload = load_trusted(args.checkpoint_path1)
    state = payload.get('state_dict', payload)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    current = model.state_dict()
    compatible = {k: v for k, v in state.items()
                  if k in current and v.shape == current[k].shape}
    # Never silently evaluate randomly initialized learnable weights.
    missing_parameters = [k for k, _ in model.named_parameters() if k not in compatible]
    unexpected_parameters = [k for k, v in state.items()
                             if k not in current and torch.is_tensor(v) and v.numel() > 0]
    if missing_parameters or unexpected_parameters:
        raise RuntimeError('Checkpoint/network mismatch. Missing or wrong-shape parameters: '
                           f'{missing_parameters}; unknown nonempty tensors: {unexpected_parameters}')
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f'[rank {args.rank}] checkpoint: {len(compatible)} tensors; '
          f'unloaded buffers: {missing}; unexpected: {unexpected}', flush=True)
    return model.eval()


def scalar_text(value):
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return str(value)


def sample_identity(list_path, raw, sample):
    source = scalar_text(sample[0])
    explicit_id = None
    if len(raw) == 22:
        explicit_id = scalar_text(raw[16])
    elif len(raw) == 2:
        explicit_id = scalar_text(raw[0][7])
    if not source or source == 'None':
        source = list_path
    if explicit_id and re.fullmatch(r'[^\s/]+', explicit_id):
        structure_id = explicit_id
    else:
        match = re.search(r'mp-\d+', ' '.join([explicit_id or '', source, list_path]))
        structure_id = match.group(0) if match else Path(list_path).stem
    if any(c.isspace() for c in source + structure_id):
        raise ValueError(f'Whitespace in source path/ID cannot fit requested format: {source!r}, {structure_id!r}')
    return source, structure_id


def evaluate(model, kernel, sample, args, device):
    (_, h0_ds, vectors, src, dst, elements, h0, overlap, mask, delta,
     has_wfc, *_) = sample
    src = src.reshape(-1).to(device=device, dtype=torch.long)
    dst = dst.reshape(-1).to(device=device, dtype=torch.long)
    vectors = vectors.reshape(len(src), -1).to(device)
    node_num = max(int(src.max()), int(dst.max())) + 1
    atom_ids = [-1] * node_num
    symbols = set()
    for i, entry in enumerate(elements):
        symbol = trainer._source_element_symbol(entry)
        symbols.add(symbol)
        atom_ids[int(src[i])] = trainer.ele_dict[symbol]
    if min(atom_ids) < 0:
        raise ValueError(f'Cannot assign all atom types: {sample[0]}')
    pred, _, _ = model(
        weak_ham_in=h0_ds.to(device), node_num=node_num, edge_src=src,
        edge_dst=dst, edge_vec=vectors,
        batch=torch.zeros(node_num, dtype=torch.int32, device=device),
        node_atom=torch.tensor(atom_ids, dtype=torch.long, device=device),
        use_sep=True, range_dis=[0.0, 6.0])
    pred = kernel.get_H(pred)
    correction = trainer.reverse_transform_matrix(pred[:, 0, :].real, LS)
    h0, delta, overlap = h0.to(device), delta.to(device), overlap.to(device)
    reference = h0 + delta
    mask = mask.to(device).real.abs()
    if bool(has_wfc):
        mask = trainer.maybe_reorder_wfc_mask_tensor_raw(
            mask, reference, file_path=sample[0], output_dir=args.output_dir)
    else:
        mask = trainer.maybe_reorder_mask_tensor_raw(mask, reference, file_path=sample[0])
    trainer.assert_masked_h_overlap_zero(mask, reference, overlap, file_path=sample[0])
    predicted = h0.clone().reshape(-1, 2, 27, 2, 27)
    predicted[:, 0, :, 0, :].real += correction
    predicted[:, 1, :, 1, :].real += correction
    predicted = predicted.reshape(-1, 54, 54) * mask
    # Exact trainer convention: ONE real least-squares shift per structure,
    # fitted over all its real-space blocks. No separate edge/block shifts.
    # Padded S entries are zero (asserted above). Keep trainer's 1e-6 epsilon.
    denominator = (overlap * overlap.conj()).sum()
    numerator = ((predicted - reference) * overlap.conj()).sum().real
    a = (numerator / (denominator + 1e-6)).real
    aligned_reference = reference + a * overlap
    count = mask.sum()
    if count <= 0:
        raise ValueError(f'No valid Hamiltonian entries: {sample[0]}')
    # Complex modulus, identical to the trainer's complex L1 element metric.
    mae = ((predicted - aligned_reference).abs() * mask).sum() / (count + 1e-7)
    if not torch.isfinite(mae) or not torch.isfinite(a):
        raise ValueError(f'Nonfinite MAE/shift: {sample[0]}')
    return float(mae), float(a), float(count), sorted(symbols)


def collect_paths(args):
    if args.test_list:
        lists = [Path(args.test_list).expanduser()]
        paths = [str(Path(line.strip()).expanduser())
                 for line in lists[0].read_text().splitlines() if line.strip()]
    else:
        paths = trainer._collect_input_paths_from_roots(args.data_path, 'test')
    if args.max_samples > 0:
        paths = paths[:args.max_samples]
    if not paths:
        raise ValueError('Empty test set')
    return paths


def main(args):
    args.rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device(args.device if args.device else
                          (f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    try:
        trainer.set_seed(args.seed)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = Path(args.result_file)
        if not output.is_absolute():
            output = output_dir / output
        output.parent.mkdir(parents=True, exist_ok=True)
        paths = collect_paths(args)
        irreps, kernel, cpu_kernel = build_kernel(args, device)
        model = build_model(args, irreps, device)
        rank_file = Path(str(output) + f'.rank{args.rank}.jsonl')
        with rank_file.open('w') as stream, torch.inference_mode():
            # No DistributedSampler padding: each listed sample is evaluated once.
            for index in range(args.rank, len(paths), world):
                listed = paths[index]
                raw = load_trusted(listed)
                sample = trainer._normalize_no_wfc_sample(listed, raw, cpu_kernel)
                source, structure_id = sample_identity(listed, raw, sample)
                del raw
                mae, a, count, symbols = evaluate(model, kernel, sample, args, device)
                line = f'{source} {structure_id} {mae:.9f} 0 0 0 ' + ' '.join(symbols)
                stream.write(json.dumps(dict(index=index, list_path=listed, source_path=source,
                    structure_id=structure_id, mae_eV=mae, a_eV=a, mask_count=count,
                    elements=symbols, line=line), ensure_ascii=False) + '\n')
                stream.flush()
                del sample
                if index % max(args.print_freq, 1) == 0:
                    print(f'[rank {args.rank}] {index + 1}/{len(paths)} {structure_id}: {mae:.9f} eV', flush=True)
        if world > 1:
            dist.barrier()
        if args.rank == 0:
            rows = []
            for rank in range(world):
                part = Path(str(output) + f'.rank{rank}.jsonl')
                rows.extend(json.loads(line) for line in part.read_text().splitlines())
            rows.sort(key=lambda row: row['index'])
            if [row['index'] for row in rows] != list(range(len(paths))):
                raise RuntimeError('Incomplete or duplicate inference records')
            with output.open('w') as stream:
                for row in rows:
                    stream.write(row['line'] + '\n')
            metadata = dict(columns=['source_path', 'structure_id', 'MAE_eV',
                'runtime_placeholder_1', 'runtime_placeholder_2', 'runtime_placeholder_3', 'elements...'],
                checkpoint=str(Path(args.checkpoint_path1).resolve()),
                dataset_paths=args.data_path, test_list=args.test_list, sample_count=len(rows),
                gauge='a=Re(sum((H_pred-H_ref)*conj(S)))/(sum(abs(S)^2)+1e-6); H_ref_aligned=H_ref+a*S',
                mae='sum(mask*abs(H_pred-H_ref_aligned))/(sum(mask)+1e-7), eV',
                sample_mean_mae_eV=sum(row['mae_eV'] for row in rows)/len(rows),
                runtime_columns='Three literal zeros, not measured timings',
                source_path_note='Stored sample source path when available; otherwise dataset-list path',
                args=vars(args))
            Path(str(output) + '.meta.json').write_text(json.dumps(metadata, indent=2) + '\n')
            print(f'Saved {len(rows)} rows: {output}', flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__, parents=[trainer.get_args_parser()],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.set_defaults(model_name='h_model', input_irreps='64x0e', num_basis=64,
                        trace_out_len=81, is_accurate_label=True,
                        output_dir=OUTPUT_DIR, checkpoint_path1=CHECKPOINT_PATH,
                        data_path=[DATASET_ROOT])
    parser.add_argument('--checkpoint', dest='checkpoint_path1', default=argparse.SUPPRESS,
                        help='Alias of --checkpoint-path1')
    parser.add_argument('--result-file', default=RESULT_FILE)
    parser.add_argument('--device', default=DEVICE, help='Default: local CUDA device, otherwise CPU')
    parser.add_argument('--max-samples', type=int, default=MAX_SAMPLES)
    args = parser.parse_args()
    args.test_list = TEST_LIST
    if not args.checkpoint_path1:
        parser.error('Set CHECKPOINT_PATH at the top of this file')
    if args.with_trace or any([args.checkpoint_path2, args.checkpoint_path3, args.checkpoint_path4]):
        parser.error('This script matches the no-trace, single-model reference configuration')
    main(args)
