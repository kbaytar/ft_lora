import os
import math
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset   
import random
import csv
import argparse
from typing import Sequence, Optional

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, default_data_collator

from peft import PeftModel

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
@torch.no_grad()
def compute_perplexity(model, eval_loader):
    losses = []
    for batch in eval_loader:
        batch = {k: v.to('cuda') for k, v in batch.items()}
        loss = model(**batch).loss
        losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


def tokenize(batch, tokenizer):
    text = [f"### Instruction: \n{instruction}\n### Response: \n{out}"
            for instruction, out in zip(batch["question"], batch["answer"])
    ]
    tokens = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )
    tokens["labels"] = tokens["input_ids"].clone()
    return tokens

def generate(model, instruction, tokenizer):
    token_ids = tokenizer(
        f"### Instruction: \n{instruction}\n### Response: \n",
        return_tensors="pt"
    ).input_ids.to('cuda')

    with torch.no_grad():
        out = model.generate(
            token_ids,
            max_new_tokens=256,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)

def main():
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    adapter_path = "./tinyllama-gsm8k-lora-tuned-adapter-math"

    bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_type=torch.bfloat16
            )

    base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        ).eval()

    tmp_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

    tuned_model = PeftModel.from_pretrained(
            tmp_model,
            adapter_path)
    tuned_model = tuned_model.merge_and_unload().eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    eval_ds = load_dataset("openai/gsm8k", "main", split="test[200:300]")
    eval_ds = eval_ds.map(lambda batch: tokenize(batch, tokenizer), batched=True, remove_columns=["question", "answer"])
    eval_ds = eval_ds.with_format("torch")
    eval_loader = DataLoader(
            eval_ds,
            batch_size=8,
            collate_fn=default_data_collator
        )   

    print(f"Base model perplexity: {compute_perplexity(base_model, eval_loader):.2f}")
    print(f"Tuned model perplexity: {compute_perplexity(tuned_model, eval_loader):.2f}")

    raw_data = load_dataset("openai/gsm8k", "main", split="test[200:300]")

    output_file = "evaluation_results.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["question", "ground_truth", "base_model_answer", "tuned_model_answer"])

        for item in raw_data:
            question = item["question"]
            ground_truth = item["answer"]
            base_answer = generate(base_model, question, tokenizer)
            tuned_answer = generate(tuned_model, question, tokenizer)
            csv_writer.writerow([question, ground_truth, base_answer, tuned_answer])
    print(f"Evaluation results saved to {output_file}")


if __name__ == "__main__":
    main()