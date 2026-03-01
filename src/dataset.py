import pandas as pd 
import torch 
from torch.utils.data import Dataset , DataLoader
import numpy as np
from torchvision import transforms

#Loads the data
def load_(train_path):
    train = pd.read_csv(train_path)
    X = train.iloc[:,1:].values
    y = train.iloc[:,0].values
    return X , y

class Data_config(Dataset):
    def __init__(self,X,y):
        super().__init__()

        self.features = np.array(X,dtype=np.uint8)
        self.labels = np.array(y)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self,idx):
        image = self.features[idx].reshape(28,28)
        label = self.labels[idx]
        img = self.transform(image)
        return img , torch.tensor(label,dtype=torch.long)

def loader(trainset,shuffle=True):
    dataloader = DataLoader(trainset,32,shuffle)
    return dataloader




if __name__ == "__main__":
    pass