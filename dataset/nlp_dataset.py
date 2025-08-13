import os
import torch
import json
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from pydantic import BaseModel, Field
from typing import List, Optional

# A placeholder for a real tokenizer. In a real scenario, you would train
# a BPE or WordPiece tokenizer on your text corpus or use a pre-trained one.
#DUMMY_TOKENIZER_CONFIG = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": {"type": "nfkc"},
    "pre_tokenizer": {"type": "whitespace"},
    "post_processor": None,
    "decoder": {"type": "whitespace"},
    "model": {
        "type": "WordLevel",
        "vocab": {
            "<UNK>": 0,
            "<PAD>": 1,
            "hello": 2,
            "world": 3,
            "this": 4,
            "is": 5,
            "a": 6,
            "test": 7,
            "story": 8,
            "for": 9,
            "our": 10,
            "new": 11,
            "model": 12,
            ".": 13,
        }
    }
}

class NLPDatasetConfig(BaseModel):
    """Configuration for the NLP Dataset."""
    dataset_path: str
    tokenizer_path: Optional[str] = Field(default=None, description="Path to a trained tokenizer file.")
    max_seq_len: int = 512
    prompt_len: int = 10

class NLPDataset(Dataset):
    """
    A scalable dataset class for NLP tasks.
    It reads file paths from a directory and only loads/tokenizes a file
    when requested. This is highly memory-efficient for large datasets.
    """
    def __init__(self, config: NLPDatasetConfig, split: str = "train"):
        self.config = config
        self.file_paths = []
        
        data_dir = os.path.join(config.dataset_path, split)
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"The specified data directory does not exist: {data_dir}")

        for filename in os.listdir(data_dir):
            if filename.endswith(".txt"):
                self.file_paths.append(os.path.join(data_dir, filename))

        # Always use the tokenizer at data/tokenizer.json
        tokenizer_path = os.path.join("data", "tokenizer.json")
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load and process one file at a time.
        with open(self.file_paths[idx], 'r', encoding='utf-8') as f:
            text = f.read()
        
        encoded = self.tokenizer.encode(text)
        token_ids = torch.tensor(encoded.ids, dtype=torch.long)
        
        # Truncate if the text is longer than max_seq_len
        token_ids = token_ids[:self.config.max_seq_len]
        
        prompt = token_ids[:self.config.prompt_len]
        full_text = token_ids[self.config.prompt_len:]
        
        return {"prompt": prompt, "text": full_text}

def collate_fn(batch: List[dict], pad_token_id: int) -> dict:
    """
    A custom collate function to handle dynamic padding.
    This is essential for efficient training with variable-length sequences.
    """
    prompts = [item['prompt'] for item in batch]
    texts = [item['text'] for item in batch]

    # Pad prompts and texts to the max length in the batch
    max_prompt_len = max(len(p) for p in prompts)
    max_text_len = max(len(t) for t in texts)

    padded_prompts = torch.full((len(batch), max_prompt_len), pad_token_id, dtype=torch.long)
    padded_texts = torch.full((len(batch), max_text_len), pad_token_id, dtype=torch.long)

    for i, (p, t) in enumerate(zip(prompts, texts)):
        padded_prompts[i, :len(p)] = p
        padded_texts[i, :len(t)] = t
        
    return {"prompt": padded_prompts, "text": padded_texts}

# Example of how to use this dataset
if __name__ == '__main__':
    from torch.utils.data import DataLoader

    # Create a dummy dataset directory for demonstration
    os.makedirs("data/dummy_nlp/train", exist_ok=True)
    with open("data/dummy_nlp/train/story1.txt", "w") as f:
        f.write("hello world this is a short story.")
    with open("data/dummy_nlp/train/story2.txt", "w") as f:
        f.write("This is a much longer story for our new model, designed to test dynamic padding.")

    config = NLPDatasetConfig(dataset_path="data/dummy_nlp")
    dataset = NLPDataset(config)
    
    # The collate function is passed to the DataLoader.
    pad_id = dataset.tokenizer.get_vocab().get("<PAD>", 1)
    data_loader = DataLoader(dataset, batch_size=2, collate_fn=lambda b: collate_fn(b, pad_id))
    
    batch = next(iter(data_loader))
    print("Batch after dynamic padding:")
    print("Prompt shape:", batch["prompt"].shape)
    print("Text shape:", batch["text"].shape)