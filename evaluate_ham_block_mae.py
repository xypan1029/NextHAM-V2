#!/usr/bin/env python3
"""Inference-only per-structure and spin-block Hamiltonian MAE.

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
# Select train/val/test. This script performs inference only; "train" means one
# read-only pass over the training split, without optimizer/backward/model updates.
DATA_SPLIT = 'test'
# None: discover DATA_SPLIT under DATASET_ROOT.
# To use a particular list, put its absolute path here (no CLI option needed).
SPLIT_LIST = None
CHECKPOINT_PATH = 'runs/best.pth.tar'
OUTPUT_DIR = 'results/blocks'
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
    # Match training: load compatible tensors and keep missing tensors initialized.
    skipped = [k for k in state if k not in compatible]
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f'[rank {args.rank}] checkpoint: {len(compatible)} tensors; '
          f'Missing keys (kept original): {missing}; '
          f'Skipped checkpoint keys (unknown or wrong shape): {skipped}; '
          f'unexpected: {unexpected}', flush=True)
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


SPIN_REGIONS = ('up_up', 'up_down', 'down_up', 'down_down')
CANDIDATES = ('zero', 'h0', 'prediction')


def gauge_aligned_errors(candidate, reference, overlap, mask):
    """Return one-aS-aligned component sums/counts for a complete structure."""
    denominator = (overlap * overlap.conj()).sum()
    numerator = ((candidate - reference) * overlap.conj()).sum().real
    shift = (numerator / (denominator + 1e-6)).real
    diff = candidate - (reference + shift * overlap)
    diff5 = diff.reshape(-1, 2, 27, 2, 27)
    mask5 = mask.reshape(-1, 2, 27, 2, 27)
    blocks = {}
    for name, (row_spin, col_spin) in zip(
            SPIN_REGIONS, ((0, 0), (0, 1), (1, 0), (1, 1))):
        block_mask = mask5[:, row_spin, :, col_spin, :]
        block_diff = diff5[:, row_spin, :, col_spin, :]
        count = block_mask.sum()
        if count <= 0:
            raise ValueError(f'No valid entries in spin block {name}')
        blocks[name] = dict(
            count=float(count),
            real_abs_sum=float((block_diff.real.abs() * block_mask).sum()),
            imag_abs_sum=float((block_diff.imag.abs() * block_mask).sum()),
            complex_abs_sum=float((block_diff.abs() * block_mask).sum()),
        )
    return float(shift), blocks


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
    if getattr(args, 'prediction_path', None):
        # Match NextHAM2Bands: two full spinor Hamiltonians in eV, then H0, S and graph.
        tensors = (reference * mask, predicted, h0, overlap, mask, vectors, src, dst)
        labels = [str(trainer._source_element_symbol(x)) for x in elements]
        torch.save(tuple(x.detach().cpu() for x in tensors) + (labels,), args.prediction_path)
    stats = {}
    for name, candidate in (
            ('zero', torch.zeros_like(reference)), ('h0', h0 * mask),
            ('prediction', predicted)):
        shift, blocks = gauge_aligned_errors(candidate, reference, overlap, mask)
        stats[name] = dict(gauge_shift_eV=shift, blocks=blocks)
    prediction = stats['prediction']['blocks']
    count = sum(block['count'] for block in prediction.values())
    mae = sum(block['complex_abs_sum'] for block in prediction.values()) / (count + 1e-7)
    if not torch.isfinite(torch.tensor(mae)):
        raise ValueError(f'Nonfinite MAE: {sample[0]}')
    return float(mae), stats, sorted(symbols)


def collect_paths(args):
    if args.split_list:
        lists = [Path(args.split_list).expanduser()]
        paths = [str(Path(line.strip()).expanduser())
                 for line in lists[0].read_text().splitlines() if line.strip()]
    else:
        paths = trainer._collect_input_paths_from_roots(args.data_path, args.data_split)
    if args.max_samples > 0:
        paths = paths[:args.max_samples]
    if not paths:
        raise ValueError(f'Empty {args.data_split} split')
    return paths


def summarize(rows):
    """Produce both structure-equal and matrix-element-weighted aggregations."""
    result = {'sample_count': len(rows), 'candidates': {}}
    for candidate in CANDIDATES:
        candidate_out = {}
        for averaging in ('sample_mean', 'element_weighted'):
            regions = {}
            for region in SPIN_REGIONS:
                items = [row['block_stats'][candidate]['blocks'][region] for row in rows]
                if averaging == 'sample_mean':
                    values = {
                        key: sum(item[key + '_abs_sum'] / item['count'] for item in items) / len(items)
                        for key in ('real', 'imag', 'complex')}
                    count = sum(item['count'] for item in items)
                else:
                    count = sum(item['count'] for item in items)
                    values = {
                        key: sum(item[key + '_abs_sum'] for item in items) / count
                        for key in ('real', 'imag', 'complex')}
                regions[region] = dict(count=count, **{key + '_mae_eV': value for key, value in values.items()})
            if averaging == 'sample_mean':
                per_sample_component = []
                per_sample_complex = []
                for row in rows:
                    blocks = row['block_stats'][candidate]['blocks']
                    count = sum(block['count'] for block in blocks.values())
                    per_sample_component.append(sum(block['real_abs_sum'] + block['imag_abs_sum'] for block in blocks.values()) / count)
                    per_sample_complex.append(sum(block['complex_abs_sum'] for block in blocks.values()) / count)
                overall_component = sum(per_sample_component) / len(per_sample_component)
                overall_complex = sum(per_sample_complex) / len(per_sample_complex)
            else:
                blocks = [row['block_stats'][candidate]['blocks'][region]
                          for row in rows for region in SPIN_REGIONS]
                count = sum(block['count'] for block in blocks)
                overall_component = sum(block['real_abs_sum'] + block['imag_abs_sum'] for block in blocks) / count
                overall_complex = sum(block['complex_abs_sum'] for block in blocks) / count
            candidate_out[averaging] = dict(
                regions=regions,
                overall_component_l1_mae_eV=overall_component,
                overall_complex_modulus_mae_eV=overall_complex)
        result['candidates'][candidate] = candidate_out
    return result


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
                if args.save_predictions:
                    dest = Path(args.output_dir) / "predictions"
                    dest.mkdir(exist_ok=True, parents=True)
                    args.prediction_path = str(dest / f"{index:06d}.pth")
                mae, block_stats, symbols = evaluate(model, kernel, sample, args, device)
                line = f'{source} {structure_id} {mae:.9f} 0 0 0 ' + ' '.join(symbols)
                stream.write(json.dumps(dict(index=index, list_path=listed, source_path=source,
                    structure_id=structure_id, mae_eV=mae, block_stats=block_stats,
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
            summary = summarize(rows)
            summary.update(data_split=args.data_split, split_list=args.split_list,
                           checkpoint=str(Path(args.checkpoint_path1).resolve()),
                           units='eV; multiply MAE fields by 1000 for meV',
                           spin_order='matrix reshaped as [edge, row_spin, 27, col_spin, 27]',
                           gauge='one real least-squares aS shift per candidate and structure; no per-block fitting',
                           mask='same cutoff/valid-element mask used for Real, Imag, and complex values')
            Path(str(output) + '.block_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            csv_path = Path(str(output) + '.block_summary.csv')
            with csv_path.open('w') as stream:
                stream.write('candidate,averaging,region,real_MAE_meV,imag_MAE_meV,complex_MAE_meV,count\n')
                for candidate in CANDIDATES:
                    for averaging in ('sample_mean', 'element_weighted'):
                        for region in SPIN_REGIONS:
                            value = summary['candidates'][candidate][averaging]['regions'][region]
                            stream.write(f'{candidate},{averaging},{region},'
                                f'{1000*value["real_mae_eV"]:.9f},{1000*value["imag_mae_eV"]:.9f},'
                                f'{1000*value["complex_mae_eV"]:.9f},{value["count"]:.0f}\n')
                        value = summary['candidates'][candidate][averaging]
                        stream.write(f'{candidate},{averaging},overall_component_l1,,,'
                            f'{1000*value["overall_component_l1_mae_eV"]:.9f},\n')
                        stream.write(f'{candidate},{averaging},overall_complex_modulus,,,'
                            f'{1000*value["overall_complex_modulus_mae_eV"]:.9f},\n')
            metadata = dict(columns=['source_path', 'structure_id', 'MAE_eV',
                'runtime_placeholder_1', 'runtime_placeholder_2', 'runtime_placeholder_3', 'elements...'],
                checkpoint=str(Path(args.checkpoint_path1).resolve()),
                dataset_paths=args.data_path, data_split=args.data_split,
                split_list=args.split_list, sample_count=len(rows),
                gauge='a=Re(sum((H_pred-H_ref)*conj(S)))/(sum(abs(S)^2)+1e-6); H_ref_aligned=H_ref+a*S',
                mae='sum(mask*abs(H_pred-H_ref_aligned))/(sum(mask)+1e-7), eV',
                sample_mean_mae_eV=sum(row['mae_eV'] for row in rows)/len(rows),
                runtime_columns='Three literal zeros, not measured timings',
                source_path_note='Stored sample source path when available; otherwise dataset-list path',
                block_summary_json=str(Path(str(output) + '.block_summary.json')),
                block_summary_csv=str(csv_path), args=vars(args))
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
    parser.add_argument('--save-predictions', action='store_true', help='Export indexed spinor matrices for NextHAM2Bands')
    parser.add_argument('--max-samples', type=int, default=MAX_SAMPLES)
    args = parser.parse_args()
    args.data_split = DATA_SPLIT
    args.split_list = SPLIT_LIST
    if not args.checkpoint_path1:
        parser.error('Set CHECKPOINT_PATH at the top of this file')
    if args.with_trace or any([args.checkpoint_path2, args.checkpoint_path3, args.checkpoint_path4]):
        parser.error('This script matches the no-trace, single-model reference configuration')
    main(args)
