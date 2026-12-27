# Environment of track A

Separate from the project's own environment (`requirements.lock` at the root) and from the cluster's `p14`. [requirements.lock](requirements.lock)
holds the versions that produced the local results: Python 3.11.14, torch 2.7.1 with CUDA 11.8, on Windows with an MX450.

```powershell
# laptop
uv venv --python 3.11 D:\Project14\p14-parallel\state-a\venv
uv pip install --python D:\Project14\p14-parallel\state-a\venv\Scripts\python.exe --index-strategy unsafe-best-match -r envs\research\a\requirements.lock
```

[requirements-linux.lock](requirements-linux.lock) holds the same versions resolved for Rocky 8. On Ruche: [RUCHE_RUNBOOK.md](../../../docs/research/a/v4/RUCHE_RUNBOOK.md), section 2.

**Not tested:** the block as written, and the installation on Ruche; the lock lists what is installed on the laptop. The locked torch build has kernels for the V100 (sm_70) and the A100 (sm_80), but the driver and the Python version on Ruche were not checked.

On torch 2.7.1 with CUDA 11.8, compilation (`torch.compile`) is not used. The tests also pass with the CPU build of the project's own environment.
