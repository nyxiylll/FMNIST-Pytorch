import torch
from torch.optim import Adam
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import load_, Data_config, loader
from model import Model


def train_model(model, dataloader, device, optimizer, criterion, epochs=20):

    loss_over_time = []

    model = model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

        for features, labels in loop:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            output = model(features)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            loop.set_postfix(loss=loss.item())

        epoch_loss = running_loss / len(dataloader)
        loss_over_time.append(epoch_loss)

        print(f"Epoch {epoch+1} Loss: {epoch_loss:.4f}")

    torch.save(model.state_dict(), "../Model/model.pth")
    print("Model training Done")

    plt.plot(loss_over_time)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.show()


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    X_train, y_train = load_("../data/train/fashion-mnist_train.csv")
    X_test, y_test = load_("../data/test/fashion-mnist_test.csv")

    train_config = Data_config(X_train, y_train)
    test_config = Data_config(X_test, y_test)

    train_loader = loader(train_config, shuffle=True)
    test_loader = loader(test_config, shuffle=False)

    # Model
    model = Model().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    train_model(model, train_loader, device, optimizer, criterion, epochs=20)


if __name__ == "__main__":
    main()