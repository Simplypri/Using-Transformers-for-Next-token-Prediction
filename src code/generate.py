# generate.py

import torch
from transformer import Seq2SeqTransformer
from data_preprocessing import tokenizer

def greedy_decode(model, input_ids, max_len=100):
    model.eval()
    batch_size = input_ids.size(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generated = torch.full((batch_size, 1), tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id, dtype=torch.long, device=device)

    for _ in range(max_len):
        out = model(input_ids, generated)
        next_token = out[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        if tokenizer.eos_token_id is not None and torch.all(next_token == tokenizer.eos_token_id):
            break
    return generated[:, 1:]

def summarize_article(model, article_text, max_input_length=512, max_output_length=100, device="cpu"):
    model.eval()
    inputs = tokenizer("summarize: " + article_text,
                       max_length=max_input_length,
                       truncation=True,
                       padding="max_length",
                       return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = greedy_decode(model, inputs["input_ids"], max_len=max_output_length, device=device)
    summary = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return summary