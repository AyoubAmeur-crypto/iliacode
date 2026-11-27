"""Fine-tune a BF16 Qwen model on paires.json and export the best PEFT adapter."""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from client_v3 import FIN, messages

SEED, EPOCHS, ACCUM = 42, 5, 4
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DATA = Path(__file__).with_name("paires.json")


def function_group(row):
    # Function-writing examples define the target in the answer. The other
    # two tasks include its implementation in the user message.
    source = row["reponse"] if row["type"] == "fonction" else row["demande"]
    names = re.findall(r"^def\s+(\w+)\s*\(", source, re.MULTILINE)
    if len(names) != 1:
        raise ValueError("Expected exactly one target function in the example")
    return names[0]


def split_examples(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[function_group(row)].append(row)
    names = sorted(groups)
    if len(names) < 2:
        raise ValueError("At least two distinct functions are required")
    random.Random(SEED).shuffle(names)
    cutoff = max(1, round(len(names) * 0.15))
    valid = [row for name in names[:cutoff] for row in groups[name]]
    train = [row for name in names[cutoff:] for row in groups[name]]
    for field in ("demande", "reponse"):
        def keys(partition):
            return {" ".join(row[field].casefold().split()) for row in partition}
        if keys(train) & keys(valid):
            raise ValueError(f"Duplicate {field} across partitions")
    return train, valid


def encode(tokenizer, row):
    prompt = tokenizer.apply_chat_template(messages(row["demande"], row["type"]),
                                           tokenize=True, add_generation_prompt=True)
    answer = tokenizer.encode(row["reponse"].strip(), add_special_tokens=False) + [FIN]
    if len(prompt) + len(answer) > 2048:
        raise ValueError("Example exceeds the 2048-token training context")
    return (torch.tensor([prompt + answer]), torch.tensor([[-100] * len(prompt) + answer]),
            len(answer))


def attach_adapter(model):
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
        task_type="CAUSAL_LM", bias="none",
    ))


def example_loss(model, example):
    ids, labels, _ = example
    return model(input_ids=ids.to(model.device), labels=labels.to(model.device)).loss


@torch.no_grad()
def validation_loss(model, examples):
    model.eval()
    return sum(example_loss(model, ex).item() * ex[2] for ex in examples) / sum(ex[2] for ex in examples)


def train_adapter(model, train, valid, output, epochs=EPOCHS):
    output.mkdir(parents=True, exist_ok=False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, foreach=False)
    steps = math.ceil(len(train) / ACCUM) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(steps * 0.1)), steps)
    rng = random.Random(SEED)
    history = []
    best_loss, best_epoch = math.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        for start in range(0, len(train), ACCUM):
            batch = train[start:start + ACCUM]
            tokens = sum(ex[2] for ex in batch)
            optimizer.zero_grad(set_to_none=True)
            for ex in batch:
                loss = example_loss(model, ex)
                (loss * (ex[2] / tokens)).backward()
                total += loss.detach().item() * ex[2]
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        val = validation_loss(model, valid)
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation loss")
        history.append({"epoch": epoch, "train_loss": total / sum(ex[2] for ex in train), "val_loss": val})
        print(history[-1], flush=True)
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            model.save_pretrained(output / f"epoch-{epoch}", safe_serialization=True, save_embedding_layers=False)
        elif epoch - best_epoch >= 2:
            break
    # Publish the selected adapter path only after a successful run.
    report = {"best_epoch": best_epoch, "adapter": f"epoch-{best_epoch}", "history": history}
    (output / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA GPU is required")
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.eos_token_id != FIN:
        parser.error("Tokenizer EOS differs from the evaluator stop token")
    train, valid = split_examples(json.loads(DATA.read_text(encoding="utf-8")))
    train = [encode(tokenizer, row) for row in train]
    valid = [encode(tokenizer, row) for row in valid]
    print(f"Train {len(train)}, validation {len(valid)}, max tokens {max(ex[0].numel() for ex in train + valid)}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
    )
    model = attach_adapter(model)
    model.print_trainable_parameters()
    report = train_adapter(model, train, valid, args.output)
    print(f"Best epoch {report['best_epoch']}, peak reserved CUDA memory {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
