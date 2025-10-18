import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCIFAR10CNN(nn.Module):
    """
    Input: 3x64x64
    Conv(3->16, k=3, s=1, p=1) -> ReLU -> MaxPool(2,2)
    Conv(16->32, k=3, s=1, p=1) -> ReLU -> MaxPool(2,2)
    Flatten -> FC(32*16*16 -> 100) -> ReLU -> FC(100 -> 10)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1  = nn.Linear(32 * 16 * 16, 100)
        self.fc2  = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
