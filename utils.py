from dataset_fed import FedIsic2019, FedCIFAR10
def create_datasets(data_path, dataset, rounds, cid):
    trainsets= []
    valsets = []
    if dataset == 'CIFAR10':
        for i in range(1, rounds + 1):
            if i == rounds:
                d_train = FedCIFAR10(root=data_path, train=True, download=True,cid= cid, Drift=True)
                d_val = FedCIFAR10(root=data_path, train=False, download=True,cid= cid, Drift=True)
            else:
                d_train = FedCIFAR10(root=data_path, train=True, download=True,cid= cid, Drift=False)
                d_val = FedCIFAR10(root=data_path, train=False, download=True,cid= cid, Drift=False)

            trainsets.append(d_train)
            valsets.append(d_val)
            num_classes = 10

        return trainsets, valsets, num_classes

    elif dataset == 'ISIC_2019':
        for i in range(1, rounds+1):
            if i == rounds:
                d_train = FedIsic2019(train=True, data_path=data_path,cid= cid, Drift=False)
                d_val = FedIsic2019(train=False, data_path=data_path,cid= cid, Drift=False)
            else:
                d_train = FedIsic2019(train=True, data_path=data_path,cid= cid, Drift=False)
                d_val = FedIsic2019(train=False, data_path=data_path,cid= cid, Drift=False)    
            
            trainsets.append(d_train)
            valsets.append(d_val)
            num_classes = 8

        return trainsets, valsets, num_classes

