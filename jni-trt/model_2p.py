#!/usr/bin/env python3
import torch
from torch import Tensor
from torch import nn as nn

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.ff1 = nn.Linear(401, 1600)
        self.ff2 = nn.Linear(1600, 401)

    def forward(self, input2d: Tensor, input3d: Tensor):
        # Example forward pass
        for i in range(1):
            x = input3d
            x = self.ff1(x)
            x = self.relu(x)
            x = self.ff2(x)
            x = self.relu(x)
            x = x / x.abs().max() /1000
            x = x.mean(dim=0)
            x = x + input2d
            
        return x


# Expot to onnx
def export_to_onnx(model, input_tensor, output_path):
    torch.onnx.export(
        model,
        input_tensor,
        output_path,
        do_constant_folding=True,
        input_names=['input2d', 'input3d'],
        output_names=['output'],
        dynamic_axes={
            'input3d': {0: 'batch_size'},
        },
    )
    print(f"Model exported to {output_path}")


x2d = torch.randint(3, 8, (401, 401), dtype=torch.float32)
x3d = torch.rand(16, 401, 401, dtype=torch.float32) / 10

model = Model()
y = model(x2d, x3d)
print(f"Model output shape: {y.shape}")
export_to_onnx(Model(), (x2d, x3d), 'model_2p.onnx')
