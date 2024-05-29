import os
import argparse
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
from torchvision.models import mobilenet_v3_small,resnet18
from tqdm import tqdm
from utils import *

from dataset_fed import FedIsic2019, FedCIFAR10


# NUM_CLIENTS = 50

parser = argparse.ArgumentParser(description="Flower Embedded devices")
parser.add_argument(
    "--server_address",
    type=str,
    default="10.21.3.10:8080",
    help=f"gRPC server address (default '0.0.0.0:8080')",
)
parser.add_argument(
    "--cid",
    type=int,
    required=True,
    help="Client id. Should be an integer between 0 and NUM_CLIENTS",
)

parser.add_argument(
    "--dataset",
    type = str,
    choices = ['CIFAR10', 'ISIC_2019'],
    default = 'ISIC_2019',
    help = "Specify the dataset to use.",
)


parser.add_argument(
    "--model_architecture",
    type = str,
    choices = ['mobilenet', 'resnet'],
    default = 'mobilenet',
    help = "Model used for training.",
)

parser.add_argument(
    "--data_dir",
    type = str,
    default = '/home/accenture/embedded-devices',
    help = "Directory where different datasets are present.",
)

# parser.add_argument(
#     "--rounds",
#     type = int,
#     default = 10,
#     help = "Number of rounds of training",
# )


def train(net, trainloader, optimizer, epochs, device):
    """Train the model on the training set.

    Parameters
    ----------
    net: torchvision.model
        the NN model
    trainloader: torch.utils.data.DataLoader
        The train dataloader
    optimizer: torch.optim
        The optimizer for NN
    epochs: int
        Number of training epochs.
    device: str
        gpu or cpu.
    """

    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for batch in tqdm(trainloader):
            batch = list(batch)
            images, labels = batch[0], batch[1]
            optimizer.zero_grad()
            criterion(net(images.to(device)), labels.to(device)).backward()
            optimizer.step()


def test(net, testloader, device):
    """Validate the model on the test set.
    Parameters
    ----------
    net: torchvision.model
        the NN model
    trainloader: torch.utils.data.DataLoader
        The train dataloader
    optimizer: torch.optim
        The optimizer for NN
    epochs: int
        Number of training epochs.
    device: str
        gpu or cpu.
    """

    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in tqdm(testloader):
            batch = list(batch)
            images, labels = batch[0], batch[1]
            outputs = net(images.to(device))
            labels = labels.to(device)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    return loss, accuracy

# Flower client
class FlowerClient(fl.client.NumPyClient):
    """A FlowerClient that trains a MobileNetV3 model
        Parameters
    ----------
    trainset: torch.dataset
        the train dataset
    valset: torch.dataset
        the validation dataset
    num_classes: int
        number of target classes
    model_architecture: str
        The NN model architecture."""

    def __init__(self, trainset, valset, num_classes,model_architecture):
        self.trainset = trainset
        self.valset = valset
        # Instantiate model
        if model_architecture == "mobilenet":
            self.model = mobilenet_v3_small(num_classes=num_classes)
        elif model_architecture == "resnet":
            self.model = resnet18(weights='IMAGENET1K_V1')
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        # Determine device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)  # send model to device

    def set_parameters(self, params):
        """Set model weights from a list of NumPy ndarrays."""
        params_dict = zip(self.model.state_dict().keys(), params)
        state_dict = OrderedDict(
            {
                k: torch.Tensor(v) if v.shape != torch.Size([]) else torch.Tensor([0])
                for k, v in params_dict
            }
        )
        self.model.load_state_dict(state_dict, strict=True)

    def get_parameters(self, config):
        """
        Get model parameters as a numpy array
        """
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, config):
        """Fit model on the data"""

        print("\nClient sampled for fit \n")

        embeddings_same_model = None

        # Loading the model
        self.set_parameters(parameters)

        # Read hyperparameters from config set by the server
        batch, epochs = config["batch_size"], config["epochs"]
        #current_round = config["server_round"]
        #rounds = config["total_rounds"]



        # Construct dataloader
        trainloader = DataLoader(self.trainset, batch_size=batch, shuffle=True)
        # Define optimizer
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)

        # Train
        train(self.model, trainloader, optimizer, epochs=epochs, device=self.device)

        # Return local model and statistics


        return self.get_parameters({}), len(trainloader.dataset), {}

    def evaluate(self, parameters, config):
        """Evaluate the trained model"""
        print("Client sampled for evaluate")

        # Loading the model
        self.set_parameters(parameters)

        # Construct dataloader
        valloader = DataLoader(self.valset, batch_size=64)

        # Evaluate
        loss, accuracy = test(self.model, valloader, device=self.device)

        # Return statistics
        return float(loss), len(valloader.dataset), {"accuracy": float(accuracy)}

def main():
    args = parser.parse_args()
    print(args)

    # assert args.cid < NUM_CLIENTS

    trainsets, valsets, num_classes = create_datasets(args.data_dir, args.dataset, args.cid)

    fl.client.start_client(
        server_address=args.server_address,
        client=FlowerClient(trainset=trainsets, valset=valsets, num_classes = num_classes, model_architecture = args.model_architecture).to_client())



if __name__ == "__main__":
    pid = os. getpid()
    with open('pid.txt', 'w') as f:
        f.write(str(pid))

    main()
    with open('pid.txt', 'w') as f:
        f.write('')
