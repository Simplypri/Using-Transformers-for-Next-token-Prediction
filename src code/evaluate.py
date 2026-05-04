# evaluate.py
import torch
from torch.utils.data import DataLoader
from rouge_score import rouge_scorer
import matplotlib.pyplot as plt
from data_preprocessing import TransformerDataset, preprocess, tokenizer, subset_load, dataset_split
from transformer import Seq2SeqTransformer
from generate import greedy_decode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## ROUGE evaluation
def evaluate_rouge(references, predictions):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge1, rouge2, rougeL = 0,0,0
    for ref, pred in zip(references, predictions):
        scores = scorer.score(ref, pred)
        rouge1 += scores['rouge1'].fmeasure
        rouge2 += scores['rouge2'].fmeasure
        rougeL += scores['rougeL'].fmeasure
    n = len(references)
    return rouge1/n, rouge2/n, rougeL/n

def extractive_baseline(article):
    sentences = article.split(".")
    return ".".join(sentences[:3])

## Display sample outputs
def display_samples(model, dataset, num_samples=5, max_len=100):
    model.eval()
    for i in range(num_samples):
        input_ids = dataset[i]["input_ids"].unsqueeze(0).to(device)
        labels = dataset[i]["labels"]
        generated_ids = greedy_decode(model, input_ids, max_len=max_len)
        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        reference_text = tokenizer.decode(labels, skip_special_tokens=True)
        input_text = tokenizer.decode(dataset[i]["input_ids"], skip_special_tokens=True)
        
        print(f"\n--- Sample {i+1} ---")
        print(f"Input article: {input_text[:200]}...")  # truncate for readability
        print(f"Reference summary: {reference_text}")
        print(f"Generated summary: {generated_text}")

## Test set evaluation
def evaluate_model(model_path, batch_size=8, test_failure_threshold=0.2):
    vocab_size = len(tokenizer)
    model = Seq2SeqTransformer(vocab_size=vocab_size)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    dataset = subset_load()
    _, _, test_data = dataset_split(dataset)
    test_data = test_data.map(preprocess, remove_columns=test_data.column_names)
    test_dataset = TransformerDataset(test_data)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    references, predictions, baseline_preds = [], [], []
    total_loss = 0
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # Compute metrics on test set
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            decoder_input_ids = labels[:, :-1]
            target = labels[:, 1:]
            outputs = model(input_ids, decoder_input_ids)
            loss = loss_fn(outputs.reshape(-1, outputs.size(-1)), target.reshape(-1))
            total_loss += loss.item()

            generated_ids = greedy_decode(model, input_ids, max_len=100)
            
            for i in range(len(input_ids)):
                predictions.append(tokenizer.decode(generated_ids[i], skip_special_tokens=True))
                references.append(tokenizer.decode(labels[i], skip_special_tokens=True))
                article_text = tokenizer.decode(input_ids[i], skip_special_tokens=True)
                baseline_preds.append(extractive_baseline(article_text))

    r1, r2, rL = evaluate_rouge(references, predictions)
    br1, br2, brL = evaluate_rouge(references, baseline_preds)
    perplexity = torch.exp(torch.tensor(total_loss / len(test_loader)))

    print("\n===== MODEL RESULTS =====")
    print(f"ROUGE-1: {r1:.4f} | ROUGE-2: {r2:.4f} | ROUGE-L: {rL:.4f} | Perplexity: {perplexity:.2f}")
    print("\n===== BASELINE RESULTS =====")
    print(f"ROUGE-1: {br1:.4f} | ROUGE-2: {br2:.4f} | ROUGE-L: {brL:.4f}")

    ## Display sample outputs
    display_samples(model, test_dataset, num_samples=5, max_len=100)

    ## Analyze failure cases
    
    failure_cases = []
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    for i in range(len(test_dataset)):
        input_ids = test_dataset[i]["input_ids"].unsqueeze(0).to(device)
        labels = test_dataset[i]["labels"]
        generated_ids = greedy_decode(model, input_ids, max_len=100)
        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        reference_text = tokenizer.decode(labels, skip_special_tokens=True)
        r1_score = scorer.score(reference_text, generated_text)['rouge1'].fmeasure
        if r1_score < test_failure_threshold:
            failure_cases.append({
                "input": tokenizer.decode(input_ids[0], skip_special_tokens=True),
                "reference": reference_text,
                "generated": generated_text,
                "rouge1": r1_score
            })

    print(f"\nNumber of failure cases: {len(failure_cases)}")
    for case in failure_cases[:5]:
        print("\n--- Failure Case ---")
        print(f"Input: {case['input'][:200]}...")
        print(f"Reference: {case['reference']}")
        print(f"Generated: {case['generated']}")
        print(f"ROUGE-1: {case['rouge1']:.3f}")

if __name__ == "__main__":
    model_path = "checkpoints/best_model.pt"
    
    # Calling function evaluation
    evaluate_model(model_path, batch_size=8, test_failure_threshold=0.2)