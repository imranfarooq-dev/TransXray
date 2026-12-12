"""Environment check: prints the PyTorch and torchvision versions and the device in use."""
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU")
else:
    device = torch.device("cpu")
    print("Using CPU")

x = torch.randn(3, 224, 224).to(device)

print("Tensor shape:", x.shape)
print("Device:", x.device)
