"""
LoRA Fine-tuning — Llama 3.2 1B Instruct
Dataset : cybersecurity_lora_dataset.jsonl  {"user": ..., "assistant": ...}
Method  : Low-Rank Adaptation via PEFT. Only A/B matrices trained (~1-2% params).
VRAM    : ~8 GB
"""

import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments, DataCollatorForSeq2Seq,
)
from peft import LoraConfig, TaskType, get_peft_model
from hf_auth import login_huggingface, ensure_model

MODEL_ID   = "meta-llama/Llama-3.2-1B-Instruct"
DATA_PATH  = "cybersecurity_lora_dataset.jsonl"
OUTPUT_DIR = "./outputs/lora"
MAX_LEN    = 512

LORA_CONFIG = LoraConfig(
    task_type      = TaskType.CAUSAL_LM,
    r              = 16,
    lora_alpha     = 32,
    lora_dropout   = 0.05,
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    bias           = "none",
)

TRAIN_ARGS = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = 3,
    per_device_train_batch_size = 4,
    gradient_accumulation_steps = 4,
    learning_rate               = 2e-4,
    lr_scheduler_type           = "cosine",
    warmup_steps                = 10,
    fp16                        = torch.cuda.is_available(),
    logging_steps               = 10,
    save_strategy               = "epoch",
    report_to                   = "none",
    optim                       = "adamw_torch",
)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def tokenize(sample, tokenizer):
    messages_full   = [{"role": "user",      "content": sample["user"]},
                       {"role": "assistant", "content": sample["assistant"]}]
    messages_prompt = [{"role": "user",      "content": sample["user"]}]

    full   = tokenizer.apply_chat_template(messages_full,   tokenize=False, add_generation_prompt=False)
    prompt = tokenizer.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)

    enc        = tokenizer(full,   truncation=True, max_length=MAX_LEN)
    prompt_len = len(tokenizer(prompt, truncation=True, max_length=MAX_LEN)["input_ids"])

    labels = enc["input_ids"].copy()
    labels[:prompt_len] = [-100] * prompt_len  # mask prompt tokens
    enc["labels"] = labels
    return enc


def main():
    login_huggingface()
    ensure_model(MODEL_ID)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_list(load_jsonl(DATA_PATH)).map(
        lambda x: tokenize(x, tokenizer), remove_columns=["user", "assistant"]
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    Trainer(
        model         = model,
        args          = TRAIN_ARGS,
        train_dataset = dataset,
        data_collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    ).train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA adapter saved → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
