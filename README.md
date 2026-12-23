# NextHAM-V2

Code for **NextHAM-V2: Accurate and Symmetry-Exact Hamiltonian Learning for Quantum Responses across the Periodic Table**.

NextHAM-V2 predicts spin–orbit-coupled real-space Hamiltonians from a zeroth-step Hamiltonian. The network uses parity-preserving SO(2) convolutions. See §2.1 of the paper and [nets/hmodel.py](nets/hmodel.py), [nets/SO2_tools.py](nets/SO2_tools.py) and [nets/SO3_tools.py](nets/SO3_tools.py).

## Installation

Use Linux with Python 3.10. The following commands target PyTorch 2.2 and CUDA 12.1. Run commands from the repository root.

```
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
python train_val_no_wfc.py --help
```

For raw data conversion and band plots, also provide an ABACUS-enabled ASE installation (ase_abacus), PYATB 1.1.2, mpi4py and a compatible MPI runtime. The model alone can use preprocessed data. The repository excludes datasets, pseudopotentials, basis files and trained weights. The small file `nets/Jd.pt` contains fixed rotation matrices. Load only trusted PyTorch files.

## Data availability

[Download NextHAM-V2-Data from SCNet](https://dzefile.hpccube.com:65011/efile/s/w/bmV4dGhhbQ==_46ce637ba881ad40&) with extraction code **OFhv**. The current link expires on **6 May 2028**. If the link expires, please open an issue in this repository.

These are preprocessed training and evaluation samples. Download README.txt, prepare_splits.py and the folders for your experiment. Keep the directory layout. The collection spans tens of terabytes, so download only the subsets you need.

| Experiment | Required folders | Training entries | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| benchmark | Materials-HAM-SOC | 12,000 | 2,000 | 3,000 |
| bulk | Bulk-additional and Materials-HAM-SOC (train and val) | 65,210 | 4,799 | — |
| c2db | C2DB | 10,618 | 2,657 | — |

The original training list contains two repeated IDs (mp-4622 and mp-30031). The released lists preserve both occurrences of each ID and the original ordering. The expanded bulk training list combines the original 12,000 entries with 53,210 additional entries. The C2DB training split includes 3,000 samples with reference Bloch eigenstates.

Run this command from the repository root, adjusting the download path. Replace `benchmark` with `bulk` or `c2db` for the other experiments. The output directory must be new.

```
python /path/to/NextHAM-V2-Data/prepare_splits.py benchmark datasets
```

The script generates local sample lists. You can proceed directly to [training and evaluation](#train-and-evaluate). The raw conversion workflow below is for preparing new structures.

## Prepare samples

1. In `ABACUS2NextHAM/input/` place ABACUS structures in `structures/` and matching pseudopotentials and numerical orbitals in `pseudo/` and `orbital/`. Check the element mappings and set executable paths, environment scripts and Slurm settings in [constant.py](ABACUS2NextHAM/src/abacus2nextham/constant.py). The example uses ABACUS 3.10.0 LTS for SCF and 3.9.0.18 for initial matrices.
2. The first command below **submits Slurm jobs**. Skip it if you have matching `simulate/case-*/abacus_scf` and `abacus_geths` outputs. Wait for both jobs for every structure before converting.

```
(cd ABACUS2NextHAM && mkdir -p simulate && python src/abacus2nextham/main.py)
(cd ABACUS2NextHAM && python run_convert.py)
```

3. Split `ABACUS2NextHAM/processed_data/data.txt` by structure into `datasets/train.txt`, `datasets/val.txt` and `datasets/test.txt`, one absolute sample path per line. Keep the splits disjoint. For the published benchmark, use the original Materials-HAM-SOC splits. The converter writes one sample and one Fermi energy file per case. Keep the raw ABACUS outputs for band calculations.

## Train and evaluate

```
NPROC=4 bash train.sh
python evaluate_ham_block_mae.py --checkpoint runs/best.pth.tar --save-predictions
python evaluate_ham_element_mae.py --checkpoint runs/best.pth.tar
```

The launcher uses one structure per GPU and 30 epochs. Set `NPROC=1` for one GPU. To fine-tune, add `--checkpoint-path1 path/to/weights.pth.tar` to the training command. The trainer supports mixed supervision. Samples with reference eigenstates use the projected reciprocal-space terms as well as real-space supervision. The release saves the lowest validation error checkpoint as `runs/best.pth.tar` and the latest weights as `runs/model_range0_curr.pth.tar`.

For a quick check, append `--max-samples 1 --device cpu` to the block evaluation command. Check the checkpoint loading report for any missing or skipped keys before interpreting metrics. The block evaluator writes per-structure errors in eV and a spin-block summary in meV under `results/blocks/`. Use the structure-averaged values for Table 1. The element evaluator writes per-structure errors and element symbols under `results/elements/`.

## Reconstruct and compare bands

For a test list starting with `case-0.pth`, run the following after evaluation with `--save-predictions`. Prediction numbers follow the zero-based test list order. Match each prediction to the corresponding raw structure and Fermi energy.

```
python NextHAM2Bands/run_bands_compare.py \
  --pth results/blocks/predictions/000000.pth \
  --case-dir ABACUS2NextHAM/simulate/case-0 \
  --efermi-pth ABACUS2NextHAM/processed_data/case-0.efermi.pth \
  --out-dir results/case-0
```

Outputs include the reconstructed Hamiltonian `pred_band/hr_tot`, band energies and `comparison_bands.pdf`. For further electronic response calculations, use the reconstructed Hamiltonian and the ABACUS overlap with PYATB. The external DFT and response solvers are separate dependencies.

## Attribution

This release builds on [NextHAM](https://github.com/DavidYin94/NextHAM) (Yin et al., ICLR 2026), including its ABACUS conversion and band reconstruction tools. See [LICENSE](LICENSE) and the attribution notices in the sources.
