# Hierarchical Reasoning and Generation Framework

![](./assets/hrm.png)

This repository provides a flexible and powerful framework for training hierarchical models on two distinct domains:
1.  **Algorithmic Reasoning**: Using the original **Hierarchical Reasoning Model (HRM)** to solve complex, structured puzzles like Sudoku, Mazes, and the Abstraction and Reasoning Corpus (ARC).
2.  **Natural Language Processing**: Using the new **Digital Author** model, a hierarchical text generator capable of learning from custom text corpora.

The framework is built on PyTorch and Hydra, allowing for easy configuration and extensibility.

---

## 1. Installation

### Prerequisites
Ensure PyTorch and CUDA are installed. The repo may need CUDA extensions to be built for certain functionalities.

```bash
# (Optional) Install a specific CUDA version if needed
# Example for CUDA 12.1
# See NVIDIA's official site for the correct URL for your system
# wget ...
# sudo sh ...

# Install PyTorch (example for CUDA 12.1)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Install Dependencies
The required Python packages are listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

### W&B Integration (Optional)
This project uses [Weights & Biases](https://wandb.ai/) for experiment tracking. If you wish to use it, ensure you're logged in:
```bash
wandb login
```

---

## 2. Training an Algorithmic Reasoning Model (HRM)

This workflow trains the original HRM on puzzle-based datasets.

### Step 1: Prepare the Dataset
The framework includes scripts to generate datasets for Sudoku, Mazes, or ARC.

```bash
# Example: Generate a small Sudoku dataset
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k --subsample-size 1000
```

### Step 2: Configure and Train
The main configuration is in `config/cfg_pretrain.yaml`. For puzzle tasks, ensure the defaults are set correctly:

```yaml
# In config/cfg_pretrain.yaml
defaults:
  - arch: hrm_v1
  - _self_

# ...
data_path: data/sudoku-extreme-1k # Path to your generated dataset
dataset_type: "puzzle"
```

Launch the training. For multi-GPU, use `torchrun`.

```bash
# Single GPU
python pretrain.py

# Multi-GPU (e.g., 8 GPUs)
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py
```
You can override any configuration parameter from the command line, as seen in the original README examples.

---

## 3. Training a Hierarchical Text Generator (Digital Author)

This workflow trains the new `DigitalAuthor` model on your own text data.

### Step 1: Prepare Your Text Corpus
This is the most important step. The model learns from a collection of plain text files.

1.  **Create a directory** for your dataset, e.g., `data/my_corpus`.
2.  **Inside this directory, create a `train` subdirectory.**
3.  **Place all your training text files (`.txt`) inside the `train` directory.** Each `.txt` file should contain a segment of text (e.g., a chapter, an article, a document).

```
data/
└── my_corpus/
    └── train/
        ├── doc1.txt
        ├── doc2.txt
        └── ...
```

### Step 2: Train a Tokenizer
The model needs a vocabulary built from your specific corpus. The `train_tokenizer.py` script does this for you.

```bash
python dataset/train_tokenizer.py \
    --data-path data/my_corpus/train \
    --output-path data/my_corpus/tokenizer.json \
    --vocab-size 30000
```
This command will read all `.txt` files in `data/my_corpus/train`, train a BPE tokenizer with a 30,000-word vocabulary, and save it to `data/my_corpus/tokenizer.json`.

### Step 3: Configure and Train
Modify `config/cfg_pretrain.yaml` to point to your new data and select the correct model architecture.

```yaml
# In config/cfg_pretrain.yaml
defaults:
  - arch: digital_author # Switch to the new model
  - _self_

# ...
data_path: data/my_corpus # Path to your corpus directory
dataset_type: "nlp" # Activate the NLP data pipeline
tokenizer_path: data/my_corpus/tokenizer.json # Path to your trained tokenizer

# Adjust other hyperparameters as needed
global_batch_size: 32
lr: 3e-4
epochs: 100
```

Launch the training:

```bash
# Single GPU
python pretrain.py

# Multi-GPU
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py
```

The script will now use the `NLPDataset`, load your custom tokenizer, build the `DigitalAuthor` model, and begin training on your text data.

## Evaluation
For both model types, evaluation metrics are logged to Weights & Biases if enabled. The `evaluate` function in `pretrain.py` calculates perplexity for the `DigitalAuthor` and accuracy metrics for the `HRM`.