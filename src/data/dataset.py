import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
class GenomicDataset(Dataset):
    def __init__(self, h5_path, indices_path=None, transform=None):
        self.h5_path = h5_path
        self.transform = transform
        
        with h5py.File(h5_path, 'r') as h5_file:
            self.sequences = h5_file['sequences']
            self.labels = h5_file['labels']
            
        if indices_path:
            self.indices = np.load(indices_path)
        else:
            self.indices = np.arange(len(self.sequences))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        sequence = torch.tensor(self.sequences[actual_idx], dtype=torch.long)
        label = self.labels[actual_idx]
        
        if self.transform:
            sequence = self.transform(sequence)
            
        return sequence, label

class DistributedSamplerWrapper:
    def __init__(self, sampler, num_replicas=None, rank=None):
        self.sampler = sampler
        self.num_replicas = num_replicas
        self.rank = rank
        
    def __iter__(self):
        indices = list(self.sampler)
        indices = indices[self.rank::self.num_replicas]
        return iter(indices)
    
    def __len__(self):
        return len(self.sampler) // self.num_replicas