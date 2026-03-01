import torch 
from model import Model
from dataset import load_ , Data_config , loader

def eval(model,dataset,device):

    with torch.no_grad():
        model.eval()
        correct = 0
        total = 0
        for features , labels in dataset:
            features = features.to(device)
            labels = labels.to(device)

            output = model(features)
            pred = torch.argmax(output,dim=1)

            correct += (pred == labels).sum()
            total += len(labels)
        Accuracy = correct / total
        print(f"Accuracy :{Accuracy}")

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model().to(device)
    model.load_state_dict(torch.load("../Model/model.pth",map_location=device))
    model.eval()
    X_train, y_train = load_("../data/train/fashion-mnist_train.csv")
    X_test, y_test = load_("../data/test/fashion-mnist_test.csv")

    train_config = Data_config(X_train, y_train)
    test_config = Data_config(X_test, y_test)

    train_loader = loader(train_config, shuffle=True)
    test_loader = loader(test_config, shuffle=False)
    eval(model,train_loader,device)

if __name__ == "__main__":
    run()
