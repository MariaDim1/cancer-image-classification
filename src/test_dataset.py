from dataset import get_datasets
import matplotlib.pyplot as plt


train_dataset , test_dataset = get_datasets()

print("Train size:" , len(train_dataset)) # result: Train size: 89996

img , label = train_dataset[0]

plt.imshow(img.permute(1,2,0))
plt.title(f"Label: {label}")
plt.axis("off")
plt.savefig("results/plots/test_dataset.png")
plt.show()