import torch 
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig

from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training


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

def main():
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_type=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    # Prepare the quantized model for k-bit training and attach LoRA adapters
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias= "none",
        task_type=TaskType.CAUSAL_LM
    )
    data = load_dataset("openai/gsm8k", "main", split="train[:200]")

    tokenized_data = data.map(lambda batch: tokenize(batch, tokenizer), batched=True, remove_columns=data.column_names)
    training_args = TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        output_dir="tinyllama-gsm8k-lora",
        learning_rate=1e-3,
        num_train_epochs=50,
        fp16=True,
        logging_steps=20,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"]
    )
    # Wrap model with PEFT (LoRA) adapters so adapters are trainable while base
    # quantized weights remain frozen.
    model = get_peft_model(model, lora_config)

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_data,
        args=training_args,
        tokenizer=tokenizer
    )
    trainer.train()
    model.save_pretrained("./tinyllama-gsm8k-lora-tuned-adapter-math")
    tokenizer.save_pretrained("./tinyllama-gsm8k-lora-tuned-adapter-math")

if __name__ == "__main__":
    main()
