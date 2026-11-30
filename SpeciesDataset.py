import torch
from torch.utils.data import Dataset


class SpeciesDataset(Dataset):
    # recebe as características e as classes já carregadas (arrays numpy),
    # assim o mesmo dataset serve para qualquer subconjunto de índices
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
