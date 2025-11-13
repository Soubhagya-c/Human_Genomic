import numpy as np
import pandas as pd
from Bio import SeqIO
import h5py
import torch
from torch.utils.data import Dataset
import logging

class GenomicDataPreprocessor:
    def __init__(self, config):
        self.config = config
        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        
    def dna_to_tensor(self, sequence):
        """Convert DNA sequence to tensor"""
        sequence = sequence.upper()
        tokens = [self.vocab.get(base, 4) for base in sequence]
        return torch.tensor(tokens, dtype=torch.long)
    
    def process_fasta_file(self, fasta_path, output_path):
        """Process FASTA file and save as HDF5"""
        sequences = []
        labels = []
        
        with h5py.File(output_path, 'w') as h5_file:
            for i, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
                seq = str(record.seq)
                if len(seq) >= self.config['data']['sequence_length']:
                    # Truncate or pad sequence
                    seq = seq[:self.config['data']['sequence_length']]
                    tensor_seq = self.dna_to_tensor(seq)
                    
                    sequences.append(tensor_seq.numpy())
                    labels.append(record.id)
                    
                    if i % 1000 == 0:
                        logging.info(f"Processed {i} sequences")
            
            # Save to HDF5
            h5_file.create_dataset('sequences', data=np.array(sequences))
            h5_file.create_dataset('labels', data=np.array(labels, dtype='S'))
    
    def create_data_splits(self, h5_path, output_dir):
        """Create train/validation/test splits"""
        with h5py.File(h5_path, 'r') as h5_file:
            sequences = h5_file['sequences'][:]
            labels = h5_file['labels'][:]
            
        n_samples = len(sequences)
        indices = np.random.permutation(n_samples)
        
        val_split = int(self.config['data']['validation_split'] * n_samples)
        test_split = int(self.config['data']['test_split'] * n_samples)
        
        train_idx = indices[val_split + test_split:]
        val_idx = indices[:val_split]
        test_idx = indices[val_split:val_split + test_split]
        
        # Save splits
        np.save(f"{output_dir}/train_indices.npy", train_idx)
        np.save(f"{output_dir}/val_indices.npy", val_idx)
        np.save(f"{output_dir}/test_indices.npy", test_idx)