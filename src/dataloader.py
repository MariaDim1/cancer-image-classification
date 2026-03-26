from torch.utils.data import DataLoader
from dataset import get_datasets


def get_dataloaders():

    train_dataset , test_dataset = get_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size = 32,
        shuffle = True # model needs to see all the different images randomly
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size = 32,
        shuffle = False # for better evaluation
    )

    return train_loader , test_loader