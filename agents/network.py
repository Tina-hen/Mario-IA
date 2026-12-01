
import torch
import torch.nn as nn


class QNetwork(nn.Module):

    def __init__(self, observation_shape, n_actions):
        super().__init__()

        channels = observation_shape[0]

        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            
            nn.Flatten()
        )

        # Calcular automaticamente el tamaño de salida
        with torch.no_grad():
            dummy = torch.zeros(1, *observation_shape)
            conv_size = self.conv(dummy).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(conv_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):

        # Normalizar pixeles de [0,255] a [0,1]
        x = x.float() / 255.0

        x = self.conv(x)

        return self.fc(x)
