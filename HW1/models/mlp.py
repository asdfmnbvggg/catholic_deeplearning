import torch
from torch import nn
import torch.nn.functional as F

class MNIST_model(nn.Module):
    def __init__(self, drop_prob=0):
        super().__init__()

        self.fc1 = nn.Linear(28 * 28, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, 200)
        self.fc4 = nn.Linear(200, 10)

        self.dropout = nn.Dropout(drop_prob)  # dropout
        self._init_he()

    def _init_he(self):  # he weight initalization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        out = F.relu(self.fc1(x))
        out = self.dropout(out)
        out = F.relu(self.fc2(out))
        out = self.dropout(out)
        out = F.relu(self.fc3(out))
        out = self.dropout(out)
        out = self.fc4(out)
        return out
