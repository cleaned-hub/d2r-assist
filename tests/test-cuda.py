'''
Simple test to check if CUDA is available in the current PyTorch installation
'''
import torch

print("CUDA Available? ", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print("PyTorch CUDA:", torch.version.cuda)