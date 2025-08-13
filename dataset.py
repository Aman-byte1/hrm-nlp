import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer
from pydantic import BaseModel
import os

class TextDatasetConfig(BaseModel):
    dataset_path: str
    tokenizer_name: str = "gpt2"
    max_seq_len: int = 512

class TextDataset(Dataset):
    def __init__(self, config: TextDatasetConfig, split: str = "train"):
        self.config = config
        self.tokenizer = GPT2Tokenizer.from_pretrained(config.tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.file_paths = self._get_file_paths(split)
        self.data = self._load_and_tokenize()

    def _get_file_paths(self, split: str):
        # For now, we'll use a simple split logic.
        # story1.txt for train, story2.txt for validation.
        # This should be improved later.
        if split == "train":
            return [os.path.join(self.config.dataset_path, "story1.txt")]
        else:
            return [os.path.join(self.config.dataset_path, "story2.txt")]

    def _load_and_tokenize(self):
        all_lines = []
        for file_path in self.file_paths:
            with open(file_path, 'r', encoding='utf-8') as f:
                all_lines.extend(f.readlines())
        
        # Simple tokenization for now, each line is a sample.
        tokenized_lines = self.tokenizer(
            all_lines,
            add_special_tokens=True,
            padding="max_length",
            max_length=self.config.max_seq_len,
            truncation=True,
            return_tensors="pt"
        )
        return tokenized_lines

    def __len__(self):
        return len(self.data["input_ids"])

    def __getitem__(self, idx):
        return {
            "input_ids": self.data["input_ids"][idx],
            "attention_mask": self.data["attention_mask"][idx]
        }
