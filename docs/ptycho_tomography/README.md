# Joint ptychographic tomography (`quantem.ptycho_tomography`)

**Status: in development.** The API will still change. It works on simulated tilt series and has
been used on several experimental ones, but expect rough edges.

A tilt series of 4D-STEM datasets is reconstructed directly into one 3D object. Each tilt is
modelled with multislice ptychography, and the slices are read from the 3D object by rotating
the query coordinates. Supported:

- **Object models:** a voxel grid (`ObjectVoxelTomo`), K-Planes fields (`ObjectKPlanesTomo`,
  including the tilted variant with optional per-axis plane resolution), and a stack of 2D
  objects for small tilt ranges (`ObjectStackTomo`). An optional absorption term proportional to
  the phase is available (`obj.absorption_kappa`).
- **Per-tilt corrections learned with the object:** shifts, tilt-axis angles, tilt offset,
  defocus offset, scan positions and intensity scale (see the `set_learn_*` methods of
  `PtychoTomoDatasetRaster`).
- **Preprocessing options:** per-pattern normalisation, and a low-memory mode for large series.
- **Long runs:** checkpoint and resume (`save_checkpoint` / `load_checkpoint`), and multi-GPU
  through the ptychography engine.

## Install

```bash
pip install -e .            # this branch of quantem
```

Optional fast path for tilted K-Planes objects: install `quantem-cuda` from the
`ptycho-tomography` branch of https://github.com/electronmicroscopy/quantem-cuda. That branch
has the kernel for per-axis planes. Follow that repo's README; it needs a CUDA 13 build.
With it installed, `ObjectKPlanesTomo` uses the fused kernel automatically
(`obj.fused_kernel_active`). Without it, the same model runs in plain torch.

## Worked example

`example_joint_recon.py` simulates a small tilt series of three blobs and reconstructs it on
one GPU in a few minutes:

```bash
python docs/ptycho_tomography/example_joint_recon.py --iters 30
```

Read it from top to bottom: comments marked `REAL DATA` show what changes for an experiment.
In short:

```python
dset = PtychoTomoDatasetRaster.from_dataset4dstem_list(per_tilt_4dstem, tilt_angles_deg)
obj = ObjectKPlanesTomo.from_uniform(thickness_A=..., num_slices=..., tilted=True)
pt = PtychoTomography.from_models(dset, obj, probe_model, DetectorPixelated(), device="cuda:0")
pt.preprocess(specimen_box_A=(bz, by, bx), force_com_rotation=rotation_deg)
pt.reconstruct(num_iters=..., optimizer_params={...}, batch_size=...)
```

## Multi-GPU

Training is data-parallel. Every GPU holds the full model, the batches are split across GPUs,
and the gradients are averaged. `batch_size` is the global batch, so results do not depend on
the GPU count.

- **One node, from Python or a notebook:** `pt.reconstruct(..., device=[0, 1, 2, 3])` starts one
  worker process per GPU.
- **Scripts, one or more nodes:** start one process per GPU with `torchrun`, or with your
  scheduler, and set `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`.
  `reconstruct` detects them. Example with Slurm:

  ```bash
  srun --ntasks-per-node=4 --gpus-per-node=4 bash -c '
    export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
    export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n1) MASTER_PORT=29500
    python my_recon.py'
  ```

  Only rank 0 should write files (for example, `save_checkpoint`).
- **Large series:** every process preprocesses the whole series. Use
  `preprocess(..., low_memory=True)`. If host memory is still short, let the processes on a
  node preprocess one after another.
- **HPE Slingshot (e.g. Perlmutter):** the NCCL network settings are set automatically. The
  libfabric plugin is used when it is found.
