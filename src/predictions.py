import torch
import matplotlib.pyplot as plt

from dataloader import get_dataloaders
from model import SimpleCNN


def show_predictions():

    _ , test_loader = get_dataloaders()

    model = SimpleCNN()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    images , labels = next(iter(test_loader))
    labels = labels.squeeze()

    outputs = model(images)
    _ , preds = torch.max(outputs , 1)

    plt.figure(figsize=(10,5))


    for i in range(6):

        plt.subplot(2,3,i+1)
        plt.imshow(images[i].permute(1,2,0))
        plt.title(f"P: {preds[i]} | T: {labels[i]}")
        plt.axis("off")

    
    plt.savefig("results/predictions/predictions.png")
    plt.show()


if __name__ == "__main__":
    show_predictions()