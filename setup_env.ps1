# Reproducible environment setup for Python 3.11 + NVIDIA RTX 50-series (sm_120)
# Uses "python -m pip" for compatibility with managed Windows Application Control policies.

python -m pip install --upgrade pip
# 1. PyTorch CUDA 12.8 required for Blackwell RTX 5060 (sm_120)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# 2. Core media, ASR, pose, and AU packages
python -m pip install yt-dlp imageio-ffmpeg faster-whisper mediapipe==0.10.14 opencv-python soundfile py-feat requests
# 3. Pin pyannote 4.0.1 (4.0.2+ pins torch==2.8.0 which breaks sm_120) and protobuf for mediapipe
python -m pip install "pyannote.audio==4.0.1" "protobuf==4.25.9"
# 4. Install facenet-pytorch without downgrading torch
python -m pip install --no-deps facenet-pytorch
# 5. Verify GPU + imports
python -c "import torch, mediapipe, faster_whisper, soundfile; from pyannote.audio import Pipeline; from feat import Detectorv2; print('SETUP OK | CUDA:', torch.cuda.is_available())"