# Neural Network Model
import torch.nn as nn


class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3 , 16 , kernel_size = 3 , padding = 1), # convolutional layers
            nn.ReLU(),
            nn.MaxPool2d(2), # reduce image size -> (28x28)->(14x14)

            nn.Conv2d(16 , 32 , kernel_size = 3 , padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2) # (14x14) -> (7x7)
        )

        self.fc = nn.Sequential( # Fully Connected gives prediction

            nn.Flatten(),
            nn.Linear(32 * 7 * 7 , 128),
            nn.ReLU(),
            nn.Linear(128 , 9) # dataset has 9 classes
        )

    
    def forward(self , x):

        x = self.conv(x)
        x = self.fc(x)

        return x