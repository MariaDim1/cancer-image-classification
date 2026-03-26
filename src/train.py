import torch
import torch.nn as nn
import torch.optim as optim 

from dataloader import get_dataloaders
from model import SimpleCNN


def train():

    train_loader , test_loader = get_dataloaders()

    model = SimpleCNN()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters() , lr=1e-3)

    epochs = 5

    for epoch in range(epochs):

        total_loss = 0

        for images , labels in train_loader:

            labels = labels.squeeze()

            optimizer.zero_grad()

            outputs = model(images) # prediction

            loss = criterion(outputs , labels)

            loss.backward() # gradients

            optimizer.step() # uodates model

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader) 

        print(f"Epoch {epoch+1} , Loss: {avg_loss:.4f}")

    torch.save(model.state_dict() , "model.pth")
    print("Model saved!")


if __name__ == "__main__":
    train()

