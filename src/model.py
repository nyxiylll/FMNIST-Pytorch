import torch 
import torch.nn as nn 


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1,32,kernel_size=3,padding=1),#(32,32)
            nn.ReLU(),
            nn.Conv2d(32,32,kernel_size=3,padding=1),#32x32
            nn.ReLU(),
            nn.MaxPool2d(2,2),#16x16


            nn.Conv2d(32,64,kernel_size=3,padding=1),#(16x16)
            nn.ReLU(),
            nn.Conv2d(64,64,kernel_size=3,padding=1),#16x16
            nn.ReLU(),
            nn.MaxPool2d(2,2),#8x8

            nn.Conv2d(64,128,kernel_size=3,padding=1),#8x8
            nn.ReLU(),
            nn.Conv2d(128,128,kernel_size=3,padding=1),#8x8
            nn.ReLU(),
            nn.MaxPool2d(2,2)#4x4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512,10)
        )

    def forward(self,X):
        X = self.conv(X)
        X = self.classifier(X)
        return X
    