# train.py

"""
Training Objective: L=-(∑logpθ​(yt​∣y<t​,x))
"""

import torch
import os
from torch.utils.data import DataLoader
from transformer import Seq2SeqTransformer
import torch.nn as nn
from transformers import T5TokenizerFast
from transformer import EncoderLayer, DecoderLayer
from data_preprocessing import (
    subset_load,
    dataset_split,
    preprocess,
    tokenizer,
    TransformerDataset
)

train_losses = []
val_losses = []
perplexities = []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define causal mask function

def generate_square_subsequent_mask(sz):
    # True for positions to mask
    return torch.triu(torch.ones(sz, sz, dtype=torch.bool), diagonal=1).to(device)
    
# Load dataset
raw_dataset = subset_load(num_samples=10000)
train_data, val_data, test_data = dataset_split(raw_dataset)
train_data = train_data.map(preprocess, remove_columns=train_data.column_names)
val_data = val_data.map(preprocess, remove_columns=val_data.column_names)

train_dataset = TransformerDataset(train_data)
val_dataset = TransformerDataset(val_data)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Model
vocab_size = len(tokenizer)
model = Seq2SeqTransformer(vocab_size=vocab_size).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Training loop
os.makedirs("checkpoints", exist_ok=True)
best_val_loss = float("inf")
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    total_train_loss = 0
    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Prepare decoder input / target
        decoder_input_ids = labels[:, :-1]
        target = labels[:, 1:]

        # Create masks
        # Encoder mask: 1 for real tokens, 0 for padding
        seq_len = input_ids.size(1)
        #src_mask = batch["attention_mask"].unsqueeze(1).repeat(1, seq_len, 1).to(device)
        src_mask = (batch["attention_mask"] == 0).unsqueeze(1).unsqueeze(2).to(device)

        # Decoder causal mask: prevents looking ahead
        tgt_len = decoder_input_ids.size(1)
        tgt_mask = generate_square_subsequent_mask(tgt_len).to(device)
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)  # shape: (1,1,tgt_len,tgt_len)
        
        outputs = model(input_ids, decoder_input_ids, src_mask=src_mask, tgt_mask=tgt_mask)
        loss = criterion(outputs.reshape(-1, outputs.size(-1)), target.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            decoder_input_ids = labels[:, :-1]
            target = labels[:, 1:]

            seq_len = input_ids.size(1)
            #src_mask = batch["attention_mask"].unsqueeze(1).repeat(1, seq_len, 1).to(device)
            src_mask = (batch["attention_mask"] == 0).unsqueeze(1).unsqueeze(2).to(device)
            tgt_len = decoder_input_ids.size(1)
            tgt_mask = generate_square_subsequent_mask(tgt_len).to(device)
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)  # shape: (1,1,tgt_len,tgt_len)

            outputs = model(input_ids, decoder_input_ids, src_mask=src_mask, tgt_mask=tgt_mask)
            val_loss = criterion(outputs.reshape(-1, outputs.size(-1)), target.reshape(-1))
            total_val_loss += val_loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    # Compute perplexity for this epoch
    perplexity = torch.exp(torch.tensor(avg_val_loss))
    perplexities.append(perplexity.item())

    print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Perplexity: {perplexity:.2f}")
   
    sample_out = torch.argmax(outputs[0], dim=-1).tolist()
    print("Sample output tokens:", sample_out[:50])

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "checkpoints/best_model.pt")

# # Display a few sample summaries from validation set
# display_samples(model, val_dataset, num_samples=5, max_len=100)