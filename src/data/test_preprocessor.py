import yaml
import logging
from src.data.preprocessing import GenomicDataPreprocessor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Create a sample config (you can also load from YAML file)
config = {
    'data': {
        'sequence_length': 1000,
        'validation_split': 0.1,
        'test_split': 0.1
    }
}

def main():
    # Initialize preprocessor
    preprocessor = GenomicDataPreprocessor(config)
    
    # Test DNA to tensor conversion
    test_sequence = "ATCGNATCG"
    tensor_result = preprocessor.dna_to_tensor(test_sequence)
    print(f"Test sequence: {test_sequence}")
    print(f"Tensor result: {tensor_result}")
    print(f"Tensor shape: {tensor_result.shape}")
    
    # If you have a FASTA file, process it
    fasta_path = "data/raw/sample.fasta"  # Change this to your FASTA file path
    output_path = "data/processed/genomic_data.h5"
    
    try:
        # Process FASTA file
        print(f"\nProcessing FASTA file: {fasta_path}")
        preprocessor.process_fasta_file(fasta_path, output_path)
        print(f"FASTA processing completed. Output: {output_path}")
        
        # Create data splits
        print("\nCreating data splits...")
        preprocessor.create_data_splits(output_path, "data/splits")
        print("Data splits created in data/splits/")
        
    except FileNotFoundError:
        print(f"FASTA file not found at {fasta_path}")
        print("Please provide a valid FASTA file path")
    except Exception as e:
        print(f"Error during processing: {e}")

if __name__ == "__main__":
    main()