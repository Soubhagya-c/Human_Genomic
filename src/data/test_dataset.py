import torch
from torch.utils.data import DataLoader
from src.data.dataset import GenomicDataset  # adjust name if needed

# Paths to your processed data (from preprocessing step)
h5_path = "processed_sequences.h5"
indices_path = "train_indices.npy"  # or val_indices.npy / test_indices.npy

# Create dataset
dataset = GenomicDataset(h5_path, indices_path)

# Wrap in DataLoader
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

# Iterate through one batch
for batch_idx, (seqs, labels) in enumerate(dataloader):
    print(f"Batch {batch_idx+1}")
    print("Sequences shape:", seqs.shape)
    print("Labels:", labels)
    break  # stop after first batch
