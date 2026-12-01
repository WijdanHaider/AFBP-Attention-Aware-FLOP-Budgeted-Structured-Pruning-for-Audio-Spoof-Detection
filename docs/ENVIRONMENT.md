# Recorded environment

The following fields were read from saved revision deployment environment records,
not inferred from the computer preparing this release.

| Item | Recorded value |
|---|---|
| CPU | Intel(R) Core(TM) i9-14900KF |
| Physical cores / logical processors | 24 / 32 |
| CIM MaxClockSpeed | 3200 MHz (reported field, not measured sustained frequency) |
| Deployment PyTorch CPU threads | 8 |
| GPU | NVIDIA GeForce RTX 5090; sm_120 |
| GPU memory reported by NVIDIA-SMI | 32,607 MiB |
| OS platform string | Windows-10-10.0.26200-SP0 |
| Python | 3.11.9, 64-bit AMD64 |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |
| Torch-Pruning | 1.6.0 |
| CUDA build / cuDNN numeric version | 13.0 / 91900 |
| NVIDIA driver | 610.88 |
| NumPy / scikit-learn | 2.2.6 / 1.6.1 |
| librosa / soundfile | 0.11.0 / 0.13.1 |
| SciPy / psutil | 1.15.3 / 7.2.2 |
| matplotlib / PyYAML | 3.11.2 / 6.0.2 |
| Precision | FP32; no AMP or torch.compile |
| TF32 | Matrix multiplication disabled; cuDNN enabled |
| Training loader | 0 workers; no pinned memory; no persistent workers |

`requirements.txt` pins the recorded core versions. Supporting plotting/reporting
packages have lower bounds because their exact historical versions were not
recorded. This is not a complete historical pip lockfile. Capture a new environment
using `tools/capture_environment.py` and preserve it with every new study.

NVIDIA-SMI's driver-supported CUDA version can differ from the PyTorch CUDA build.
Clock speed, thermal state and power policy during individual measurements were
not independently recovered. Do not treat a training-time process list as proof
of deployment isolation.
