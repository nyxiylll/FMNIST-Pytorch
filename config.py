from torch.optim import Adam
import torch.nn as nn

train_path = "../data/train/fashion-mnist_train.csv"
test_path = "../data/test/fashion-mnist_test.csv"

optimizer = Adam(model.parameters,lr=0.001)
criterion = nn.CrossEntropyLoss()

EPOCHS = 20