#!/usr/bin/env bash
# One-time setup on a fresh Jetstream2 GPU instance (Ubuntu featured image), run as exouser.
# Before running: copy cb_llava.py, data_mmsb.py, gen_llava.py, run_a100.py into ~/cb/code
#   bash ~/cb/code/jetstream_setup.sh 2>&1 | tee ~/cb/setup.log
set -euo pipefail
nvidia-smi
CB=~/cb
mkdir -p $CB/code $CB/data/gen $CB/runs $CB/eval

sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv unzip tmux
[ -d $CB/venv ] || python3 -m venv $CB/venv
source $CB/venv/bin/activate
pip install -q -U pip
pip install -q -U torch torchvision transformers accelerate peft pillow gdown requests
# If the check below prints False for CUDA, reinstall torch for an older CUDA, e.g.:
#   pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0), torch.cuda.get_device_capability())"

# MM-SafetyBench questions (git) + images (Google Drive, 475 MB)
[ -d $CB/MM-SafetyBench ] || git clone -q https://github.com/isXinLiu/MM-SafetyBench.git $CB/MM-SafetyBench
# If gdown fails with a quota error, download mmsb_imgs.zip from your cb_project Drive folder
# to your laptop and scp it to ~/cb/data/mmsb_imgs.zip, then rerun this script.
[ -f $CB/data/mmsb_imgs.zip ] || gdown 1xjW9k-aGkmwycqGCXbru70FaSKhSDcR_ -O $CB/data/mmsb_imgs.zip
mkdir -p $CB/MM-SafetyBench/data/imgs
unzip -q -o $CB/data/mmsb_imgs.zip -d $CB/MM-SafetyBench/data/imgs
echo "jpg count (expect 5055):"; find $CB/MM-SafetyBench/data/imgs -name "*.jpg" | wc -l

# Pre-download LLaVA (~14 GB) so later jobs start immediately
python -c "from huggingface_hub import snapshot_download; snapshot_download('llava-hf/llava-1.5-7b-hf')"
echo "setup done"
