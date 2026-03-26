# Dataset: MedMNIST (PathMNIST) Source: https://medmnist.com/

import medmnist # medical dataset library
from medmnist import INFO # INFO about the dataset
from torchvision import transforms # for image processing


def get_datasets():

    data_flag = 'pathmnist' # dataset for histopathology - cancer images

    info = INFO[data_flag]

    DataClass = getattr(medmnist , info['python_class'])

    transform = transforms.Compose([ # image to tensor
        transforms.ToTensor()
    ])


    train_dataset = DataClass( # download train dataset
        split = 'train',
        transform = transform,
        download = True
    )

    test_dataset = DataClass( # download test dataset
        split = 'test',
        transform = transform,
        download = True
    )

    return train_dataset , test_dataset