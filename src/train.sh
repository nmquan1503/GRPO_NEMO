# apt-get update
# apt-get install -y python3-pip
# pip install uv --break-system-packages
# wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
# sudo dpkg -i cuda-keyring_1.1-1_all.deb
# sudo apt update
# sudo apt install cudnn 
# sudo apt-get install libibverbs-dev
export PYTHONPATH="/workspace/RL:$PYTHONPATH"
uv run src/train.py --config /workspace/RL/src/config.yaml

