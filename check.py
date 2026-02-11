# test gpu
import torch

if torch.cuda.is_available():
    print("GPU is available. Using GPU for computations.")
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")