#COLAB SCRIPT
#make sure colab runtime type is set to T4 or other GPU 
#Written with help from claude: https://claude.ai/share/151855a6-00d2-4221-b5cc-1ca53b9d81a4

#install dependencies
import subprocess, sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "transformers", "peft", "accelerate", "bitsandbytes"],
    check=True,
)

#correct versions of bitsandbytes transformers and accelerate on colab
!pip install -U bitsandbytes transformers accelerate

import os, re, glob, gc, random, inspect

import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    Trainer, TrainingArguments, set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

MODEL_ID = "meta-llama/Meta-Llama-3-8B"        #https://huggingface.co/meta-llama/Meta-Llama-3-8B


#set up to save model on google drive
from google.colab import drive
drive.mount("/content/drive")

ADAPTER_DIR = ("/content/drive/MyDrive/2026_2027/cs156/assignment_3/models/journal_llama3_adapter" if USE_DRIVE
               else "/content/journal_llama3_adapter")

MAX_SEQ_LEN = 2048
MAX_CONTEXT_ENTRIES = 20# number of previous days the model sees at most
INFER_MAX_PROMPT_TOKENS = 4096 

USE_BF16 = torch.cuda.get_device_capability()[0] >= 8
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

#log into hugging face and request access to model of submit varification is model already approved
#only took a few minutes for me
def hf_login():
    from huggingface_hub import login, notebook_login
    token = None
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        pass
    if token:
        login(token=token)
    else:
        notebook_login()

hf_login()


#functions to help fine tune model
DEFAULT_DELIM = r"\n\s*(?:-{3,}|={3,}|\*{3,}|#{3,})\s*\n"   # a line of --- or === or ***

HEADER = ("The following are consecutive daily journal entries written by the same person. "
          "Continue the sequence by writing the next day's entry in their voice.\n\n")


def _natural_key(s):
    # "day2.txt" sorts before "day10.txt"
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def load_entries(path, delimiter=DEFAULT_DELIM, min_chars=20):
    #returns a chronological list of journal entries (strings).
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True),
                       key=_natural_key)
        if not files:
            raise FileNotFoundError(f"No .txt files found in {path}")
        raw = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                raw.append(fh.read())
    else:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        raw = re.split(delimiter, "\n" + text + "\n")
        if len(raw) == 1:
            print("WARNING: no entry delimiter found; the whole file is being treated "
                  "as ONE entry. Check the `delimiter` argument.")
    entries = [e.strip() for e in raw]
    return [e for e in entries if len(e) >= min_chars]


def _build_prompt(context):
    """Prompt = header + previous days (numbered 1..k) + the header for day k+1."""
    parts = [HEADER]
    for n, text in enumerate(context, 1):
        parts.append(f"--- Day {n} ---\n{text.strip()}\n\n")
    parts.append(f"--- Day {len(context) + 1} ---\n")
    return "".join(parts)


_len_cache = {}


def _n_tokens(tokenizer, text):
    if text not in _len_cache:
        _len_cache[text] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return _len_cache[text]


def _fit_context(context, tokenizer, max_prompt_tokens):
    #drop oldest entries until the prompt fits in max_prompt_tokens
    context = list(context)
    base = _n_tokens(tokenizer, _build_prompt([]))
    while context and base + sum(_n_tokens(tokenizer, c) + 8 for c in context) > max_prompt_tokens:
        context.pop(0)
    while context and len(tokenizer(_build_prompt(context))["input_ids"]) > max_prompt_tokens:
        context.pop(0)
    return context


def build_examples(entries, tokenizer, max_seq_len, max_context_entries,
                   examples_per_entry=2, train_on_context=False, seed=42):
    #turns the journal into "previous days -> next day" training examples
    #loss is computed only on the target entry
    MIN_PROMPT_TOKENS = 96
    rng = random.Random(seed)
    examples = []
    for i, target in enumerate(entries):
        t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        room = max_seq_len - MIN_PROMPT_TOKENS
        if len(t_ids) + 1 > room: 
            t_ids = t_ids[:room]
        else:
            t_ids = t_ids + [tokenizer.eos_token_id]   # teaches the model to stop
        max_prompt = max_seq_len - len(t_ids)

        max_w = min(i, max_context_entries)
        widths = {max_w}
        for _ in range(examples_per_entry - 1):
            if max_w >= 1:
                widths.add(rng.randint(1, max_w))

        seen = set()
        for w in sorted(widths):
            ctx = _fit_context(entries[i - w:i], tokenizer, max_prompt)
            if len(ctx) in seen:
                continue
            seen.add(len(ctx))
            prompt_ids = tokenizer(_build_prompt(ctx))["input_ids"] 
            ids = prompt_ids + t_ids
            labels = (prompt_ids if train_on_context else [-100] * len(prompt_ids)) + t_ids
            examples.append({"input_ids": ids, "labels": labels, "target_idx": i})
    
    return examples


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]

def make_collator(pad_id):
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids, att, lab = [], [], []
        for b in batch:
            pad = L - len(b["input_ids"])
            ids.append(b["input_ids"] + [pad_id] * pad)
            att.append([1] * len(b["input_ids"]) + [0] * pad)
            lab.append(b["labels"] + [-100] * pad)
        return {"input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(att),
                "labels": torch.tensor(lab)}
    return collate

def _load_tokenizer(source=MODEL_ID):
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def _load_4bit_base():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    )
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map={"": 0}, torch_dtype=COMPUTE_DTYPE,
    )


#fine tuning
#import dependencies
import math
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

DEVICE = torch.device("cuda:0")
AUTOCAST_DEVICE = "cuda"
LOSS_CHUNK = 512 
MAX_TRAINABLE_PARAMS = 1_000_000


def _chunk_ce(head, h, y):
    return F.cross_entropy(head(h).float(), y, reduction="sum")

def _example_loss(lm, ex):
    """Mean cross-entropy over the target (journal entry) tokens of one example."""
    ids = torch.tensor([ex["input_ids"]], device=DEVICE)
    labels = torch.tensor(ex["labels"], device=DEVICE)
    start = max(1, int((labels != -100).nonzero()[0]))   # first token that is predicted
    targets = labels[start:]
    with torch.autocast(AUTOCAST_DEVICE, dtype=COMPUTE_DTYPE):
        hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state[0, start - 1:-1]
        total = 0.0
        for s in range(0, targets.numel(), LOSS_CHUNK):
            total = total + checkpoint(
                _chunk_ce, lm.lm_head, hidden[s:s + LOSS_CHUNK], targets[s:s + LOSS_CHUNK],
                use_reentrant=False,
            )
    return total / targets.numel()


@torch.no_grad()
def _evaluate(model, lm, eval_ex):
    model.eval()
    tot = sum(_example_loss(lm, ex).item() for ex in eval_ex)
    model.train()
    return tot / len(eval_ex)

def finetune_on_journal(
    entries_path,
    output_dir=ADAPTER_DIR,
    delimiter=DEFAULT_DELIM,
    epochs=2,
    learning_rate=2e-4,
    grad_accum=8,
    examples_per_entry=2,
    eval_fraction=0.1, #what % of journal entries not trained on .1 = 10%
    train_on_context=False,
    lora_r=2, # 2 -> 851,968 trainable params on Llama 3 8B (q_proj + v_proj)
    lora_alpha=8,
    max_seq_len=MAX_SEQ_LEN,
    seed=42,
):
   
    set_seed(seed)
    entries = load_entries(entries_path, delimiter=delimiter)

    #need at least 5 entries
    if len(entries) < 5:
        raise ValueError(f"Only {len(entries)} entries found; need at least ~5 (ideally 50+).")
    print(f"Loaded {len(entries)} entries.")

    tokenizer = _load_tokenizer()
    examples = build_examples(entries, tokenizer, max_seq_len, MAX_CONTEXT_ENTRIES,
                              examples_per_entry, train_on_context, seed)
    n_eval = int(len(entries) * eval_fraction) if len(entries) >= 20 else 0
    split = len(entries) - n_eval
    train_ex = [e for e in examples if e["target_idx"] < split]
    eval_ex = [e for e in examples if e["target_idx"] >= split]
    avg_len = sum(len(e["input_ids"]) for e in train_ex) / max(1, len(train_ex))
    print(f"{len(train_ex)} train examples (avg {avg_len:.0f} tokens), {len(eval_ex)} eval examples.")


    base = _load_4bit_base()
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(base, lora)
    lm = model.get_base_model()

    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    print(f"Trainable parameters: {n_trainable:,}")
    assert n_trainable < MAX_TRAINABLE_PARAMS, "Too many trainable parameters; lower lora_r."

    steps_per_epoch = math.ceil(len(train_ex) / grad_accum)
    total_steps = steps_per_epoch * epochs
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)   # fp16 needs loss scaling
    rng = random.Random(seed)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(1, epochs + 1):
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        running, micro = 0.0, 0
        pbar = tqdm(order, desc=f"epoch {epoch}/{epochs}")
        for k, idx in enumerate(pbar, 1):
            loss = _example_loss(lm, train_ex[idx])
            scaler.scale(loss / grad_accum).backward()
            running += loss.item()
            micro += 1
            if micro == grad_accum or k == len(order):       # optimizer step
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                micro = 0
            pbar.set_postfix(train_loss=f"{running / k:.3f}")
        msg = f"epoch {epoch}: train loss {running / len(order):.3f}"
        if eval_ex:
            ev = _evaluate(model, lm, eval_ex)
            msg += f" | held-out loss {ev:.3f} (perplexity {math.exp(ev):.1f})"
        if torch.cuda.is_available():
            msg += f" | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
        print(msg)

    #save the finetuned model to drive
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved adapter to {output_dir}")

    del opt, sched, scaler, lm, model, base
    gc.collect()
    torch.cuda.empty_cache()
    return output_dir


#run fine-tuning on journal txt files (either folder or one file)
JOURNAL_PATH = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_data_text"
finetune_on_journal(JOURNAL_PATH)

#load model function
def load_finetuned_model(adapter_dir=ADAPTER_DIR):
    tokenizer = _load_tokenizer(adapter_dir)
    base = _load_4bit_base()
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer

@torch.no_grad()
def generate_next_entry(
    past_entries,
    model,
    tokenizer,
    max_new_tokens=600,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.05,
):
    """past_entries: list of strings in chronological order (e.g. the last 20 days)."""
    ctx = _fit_context(past_entries[-MAX_CONTEXT_ENTRIES:], tokenizer, INFER_MAX_PROMPT_TOKENS)
    if len(ctx) < len(past_entries[-MAX_CONTEXT_ENTRIES:]):
        print(f"(Prompt budget: using the most recent {len(ctx)} of "
              f"{len(past_entries[-MAX_CONTEXT_ENTRIES:])} entries.)")
    inputs = tokenizer(_build_prompt(ctx), return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("\n--- Day")[0].strip()      # safety: cut if it starts a "next" day

#load finetuned model from drive
model, tokenizer = load_finetuned_model(ADAPTER_DIR)

#set this to the test entries (20 days before the day you want to predict)
past = load_entries("/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_test_txt") 

#this line can be copied and pasted into a new line to run multiple times without reloading the model
print(generate_next_entry(past, model, tokenizer))
