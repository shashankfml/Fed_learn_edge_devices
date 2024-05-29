from dataset_fed import FedIsic2019, FedCIFAR10
def create_datasets(data_path, dataset="CIFAR10", cid=0):
    """Create datasets based on dataset name and client id

    Parameters
    ----------
    data_path: str
        If data_path is given it will ignore the config file and look for the
        dataset directly in data_path. Defaults to None.
    dataset: str
        The name of the dataset. Defaults to CIFAR10.
    cid: int
        client id, default to 0.
    """
    """Create train and validation dataset"""
    if dataset == 'CIFAR10':

        trainsets = FedCIFAR10(root=data_path, train=True, download=True,cid= cid,)
        valsets = FedCIFAR10(root=data_path, train=False, download=True,cid= cid, )
        num_classes = 10

        return trainsets, valsets, num_classes

    elif dataset == 'ISIC_2019':
        trainsets = FedIsic2019(train=True, data_path=data_path,cid= cid)
        valsets = FedIsic2019(train=False, data_path=data_path,cid= cid)
        num_classes = 8

        return trainsets, valsets, num_classes

