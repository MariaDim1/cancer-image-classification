from dataloader import get_dataloaders
import matplotlib.pyplot as plt


train_loader , test_loader = get_dataloaders()

for images , labels in train_loader:

    print("Images shape:" , images.shape) # Images shape: torch.Size([32, 3, 28, 28]) -> ([batch_size , RGB channels , image resolution])
    print("Labels shape:" , labels.shape) # Labels shape: torch.Size([32, 1]) -> ([labels , per image])

    break


# Plot - batch of images
plt.imshow(images[0].permute(1,2,0))
plt.title(f"Label: {labels[0]}")
plt.axis("off")
plt.savefig("results/plots/test_dataloader.png")
plt.show()