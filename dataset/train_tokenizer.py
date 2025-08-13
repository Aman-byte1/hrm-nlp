import os
import argparse
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def train_tokenizer(data_path: str, output_path: str, vocab_size: int):
    """
    Trains a BPE tokenizer from a directory of text files and saves it.

    Args:
        data_path (str): Path to the directory containing .txt files.
        output_path (str): Path to save the trained tokenizer file (e.g., 'tokenizer.json').
        vocab_size (int): The desired size of the vocabulary.
    """
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    # Find all .txt files in the directory
    files = [os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith(".txt")]
    if not files:
        raise ValueError(f"No .txt files found in {data_path}")

    print(f"Found {len(files)} files for training the tokenizer.")

    # 1. Initialize a new Tokenizer with a BPE model.
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    
    # 2. Set up the trainer with special tokens.
    # These are essential for the model to understand sentence structure and padding.
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    
    # 3. Customize the pre-tokenization step.
    # We'll split the text by whitespace, a common first step.
    tokenizer.pre_tokenizer = Whitespace()

    # 4. Train the tokenizer.
    print("Training tokenizer...")
    tokenizer.train(files, trainer)
    print("Training complete.")

    # 5. Save the tokenizer.
    # The output is a single JSON file that contains the entire tokenizer state.
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    tokenizer.save(output_path)
    print(f"Tokenizer saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer from a text corpus.")
    parser.add_argument("--data-path", type=str, required=True, help="Path to the directory with .txt files.")
    parser.add_argument("--output-path", type=str, required=True, help="Path to save the tokenizer.json file.")
    parser.add_argument("--vocab-size", type=int, default=30000, help="The desired vocabulary size.")
    
    args = parser.parse_args()
    
    # Create a dummy dataset for demonstration if the path doesn't exist
    if not os.path.exists(args.data_path):
        print(f"Creating dummy data at {args.data_path} for demonstration.")
        os.makedirs(args.data_path, exist_ok=True)
        with open(os.path.join(args.data_path, "dummy_text.txt"), "w") as f:
            f.write("This is a sample sentence for the tokenizer training process. ")
            f.write("A good tokenizer learns common subwords. ")
            f.write("Hierarchical reasoning models could benefit from structured tokenization.")

    train_tokenizer(args.data_path, args.output_path, args.vocab_size)