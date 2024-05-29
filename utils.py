from dataset_fed import FedIsic2019, FedCIFAR10
def create_datasets(data_path, dataset, cid):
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

