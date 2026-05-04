# evaluate.py
import torch
from rouge_score import rouge_scorer
from transformers import T5ForConditionalGeneration, T5Tokenizer
from data_preprocessing import subset_load, dataset_split
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## Loading pretrained T5
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)

## ROUGE evaluation
def evaluate_rouge(references, predictions):
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=True
    )
    rouge1, rouge2, rougeL = 0, 0, 0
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
def display_samples(dataset, num_samples=5, max_len=100):
    model.eval()
    for i in range(num_samples):

        article = dataset[i]["article"]
        reference = dataset[i]["highlights"]
        input_text = "summarize: " + article
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)

        generated_ids = model.generate(**inputs, max_length=max_len, num_beams=4, early_stopping=True)
        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        print(f"Sample {i+1}")
        print(f"Input article: {article[:200]}...")
        print(f"Reference summary: {reference}")
        print(f"Generated summary: {generated_text}")


## Evaluation
def evaluate_model(batch_size=8, test_failure_threshold=0.2):
    dataset = subset_load()
    _, _, test_data = dataset_split(dataset)
    references = []
    predictions = []
    baseline_preds = []
    total_loss = 0

    model.eval()
    with torch.no_grad():
        for sample in test_data:

            article = sample["article"]
            reference = sample["highlights"]
            input_text = "summarize: " + article
            inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            labels = tokenizer(reference, return_tensors="pt", truncation=True, max_length=100).input_ids.to(device)

            # Computing loss
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            # Generating summary
            generated_ids = model.generate(**inputs,max_length=100, num_beams=4, early_stopping=True)
            generated_text = tokenizer.decode(generated_ids[0],  skip_special_tokens=True)

            predictions.append(generated_text)
            references.append(reference)
            baseline_preds.append(extractive_baseline(article))

    ## Metrics
    r1, r2, rL = evaluate_rouge(references, predictions)
    br1, br2, brL = evaluate_rouge(references, baseline_preds)
    perplexity = torch.exp(torch.tensor(total_loss / len(test_data)))

    print("MODEL RESULTS (T5)")
    print(f"ROUGE-1: {r1:.4f} | ROUGE-2: {r2:.4f} | ROUGE-L: {rL:.4f} | Perplexity: {perplexity:.2f}")

    print("BASELINE RESULTS")
    print(f"ROUGE-1: {br1:.4f} | ROUGE-2: {br2:.4f} | ROUGE-L: {brL:.4f}")

    ## Display samples
    display_samples(test_data, num_samples=5)

    ## Failure case analysis
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    failure_cases = []

    for ref, pred, sample in zip(references, predictions, test_data):
        r1_score = scorer.score(ref, pred)['rouge1'].fmeasure
        if r1_score < test_failure_threshold:
            failure_cases.append({
                "input": sample["article"],
                "reference": ref,
                "generated": pred,
                "rouge1": r1_score
            })

    print(f"Number of failure cases: {len(failure_cases)}")
    for case in failure_cases[:5]:
        print("Failure Case")
        print(f"Input: {case['input'][:200]}...")
        print(f"Reference: {case['reference']}")
        print(f"Generated: {case['generated']}")
        print(f"ROUGE-1: {case['rouge1']:.3f}")


if __name__ == "__main__":
    evaluate_model()