import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix , ConfusionMatrixDisplay

from dataloader import get_dataloaders
from model import SimpleCNN


def plot_confusion_matrix():

    _ , test_loader = get_dataloaders()

    model = SimpleCNN()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images , labels in test_loader:

            labels = labels.squeeze()

            outputs = model(images)

            _ , predicted = torch.max(outputs , 1)

            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels , all_preds)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.savefig("results/plots/confusion_matrix.png")
    plt.show()


if __name__ == "__main__":
    plot_confusion_matrix()
