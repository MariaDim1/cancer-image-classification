import torch

from dataloader import get_dataloaders
from model import SimpleCNN


def evaluate():

    train_loader , test_loader = get_dataloaders()

    model = SimpleCNN()

    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images , labels in test_loader:

            labels = labels.squeeze()

            outputs = model(images)

            _ , predicted = torch.max(outputs , 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    
    accuracy = 100 * correct / total

    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()