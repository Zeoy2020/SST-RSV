#!/usr/bin/env bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh

export CONDA_REMOTE_CONNECT_TIMEOUT_SECS=60
export CONDA_REMOTE_READ_TIMEOUT_SECS=1000
export CONDA_REMOTE_MAX_RETRIES=10

if ! conda env list | awk '{print $1}' | grep -qx 'sst'; then
    conda create -y -n sst python=3.8
fi

conda install -y -n sst pytorch=1.8.0 torchvision=0.9.0 cudatoolkit=11.1 -c pytorch -c conda-forge

conda activate sst

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install --default-timeout=1000 --retries 20 \
    mmcv-full==1.3.9 \
    -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.8.0/index.html

pip install --default-timeout=1000 --retries 20 \
    mmdet==2.14.0 \
    mmsegmentation==0.14.1 \
    torch-scatter==2.0.9 \
    spconv-cu113==2.2.3

# These are only needed for Waymo preprocessing / official evaluation.
pip install --default-timeout=1000 --retries 20 \
    tensorflow==2.4.0 \
    waymo-open-dataset-tf-2-4-0

pip install -e /data/SST
