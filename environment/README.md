`sst_environment_no_builds.yaml`:
Create a close replica with `conda env create -f environment/sst_environment_no_builds.yaml`.

`sst_conda_explicit_linux-64.txt`:
Recreate the conda-managed base packages on a Linux x86_64 machine with
`conda create -n sst --file environment/sst_conda_explicit_linux-64.txt`.

`sst_pip_freeze.txt`:
After activating the target env, install Python packages with
`pip install -r environment/sst_pip_freeze.txt`.

`tools/install_sst_env.sh`:
Project-specific bootstrap script for a fresh `sst` environment on a similar server.
