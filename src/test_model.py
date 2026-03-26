import torch
from model import SimpleCNN


model = SimpleCNN()

x = torch.randn(32 , 3 , 28 , 28)

output = model(x)

print("Output shape:" , output.shape) # Output shape: torch.Size([32, 9])