# data_preprocessing.py
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import T5TokenizerFast
import torch

# Initialize tokenizer
tokenizer = T5TokenizerFast.from_pretrained("t5-small")

MAX_INPUT_LENGTH = 512
MAX_OUTPUT_LENGTH = 128

def subset_load(num_samples=10000, seed=42):
    dataset = load_dataset("cnn_dailymail", "3.0.0")
    return dataset["train"].shuffle(seed=seed).select(range(num_samples))
"""
train_data = subset_load(num_samples=5)  # Load just 5 samples for testing
print(train_data[0])
"""

def dataset_split(dataset):
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    train = dataset.select(range(train_size))
    val = dataset.select(range(train_size, train_size + val_size))
    test = dataset.select(range(train_size + val_size, len(dataset)))
    return train, val, test

"""
## Load a small subset of the dataset for testing
# train_data = subset_load(num_samples=10)  # just 10 samples to make it quick
# print("Total samples:", len(train_data))
# train, val, test = dataset_split(train_data)
# print("Train size:", len(train))
# print("Validation size:", len(val))
# print("Test size:", len(test))
"""

def preprocess(example):
    input_text = "summarize: " + example["article"]
    model_inputs = tokenizer(
        input_text,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding="max_length",
        return_attention_mask=True
    )
    labels = tokenizer(
        example["highlights"],
        max_length=MAX_OUTPUT_LENGTH,
        truncation=True,
        padding="max_length"
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs
"""
# # Load just a few samples to test
# train_data = subset_load(num_samples=2)  # small number for quick test
# print("Total examples loaded:", len(train_data))

# example = train_data[0]  # first article-summary pair
# print("Original article:", example["article"][:200], "...")  # first 200 chars
# print("Original summary:", example["highlights"])

# processed_example = preprocess(example)

# # Token IDs for the article
# print("Input IDs (first 20):", processed_example['input_ids'][:20])

# # Attention mask
# print("Attention mask (first 20):", processed_example['attention_mask'][:20])

# # Token IDs for the summary
# print("Labels (first 20):", processed_example['labels'][:20])

# print("Decoded input text:", tokenizer.decode(processed_example['input_ids'], skip_special_tokens=True))
# print("Decoded labels text:", tokenizer.decode(processed_example['labels'], skip_special_tokens=True))
"""

class TransformerDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"]),
            "attention_mask": torch.tensor(item["attention_mask"]),
            "labels": torch.tensor(item["labels"])
        }