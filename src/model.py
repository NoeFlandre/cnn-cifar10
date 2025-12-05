import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=128, kernel_size=3) 
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) 
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features=256*6*6, out_features=2048)
        self.fc2 = nn.Linear(in_features=2048, out_features=120)
        self.fc3 = nn.Linear(in_features=120, out_features=10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x) # 128, 30, 30
        x = self.relu(x) # 128, 30, 30
        x = self.pool(x) # 128, 15, 15
        x = self.conv2(x) # 256, 13, 13
        x = self.relu(x) # 256, 13, 13
        x = self.pool(x) # 256, 6, 6
        x = self.flatten(x) # 256*6*6
        x = self.fc1(x) # 2048
        x = self.relu(x) # 2048
        x = self.fc2(x) # 120
        x = self.relu(x) # 120
        x = self.fc3(x) # 10
        return x