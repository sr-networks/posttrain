A good fine-tune should teach the model something new while keeping as much of its existing ability as possible. On ToolAlpaca, [MiCA](https://arxiv.org/abs/2604.01694) reached LoRA and full fine-tuning levels of tool-use accuracy while preserving substantially more of the model’s performance on general benchmarks than LoRA. Here’s how to look for that trade-off on your own task.

## What MiCA changes

LoRA learns a low-rank update to a pretrained weight matrix. MiCA uses the same adapter structure and limits where that update can act. It uses singular value decomposition to identify directions the original matrix acts on weakly. MiCA fixes the adapter’s output to those directions and trains the weights that control how much to use each one. The aim is to learn the new behavior while disturbing less of the model’s existing computation.

## Start with two measurements

First, score the unadapted Instruct model on examples reserved for evaluating the new task. Then score it on a separate suite that reflects capabilities you want to keep. In our experiment, released ToolAlpaca accuracy measures performance on tool-use questions held out from training. Retention averages HellaSwag, TruthfulQA-MC1, MMLU, IFEval, and WinoGrande. The unadapted Qwen2.5-7B-Instruct scored **41.24% on ToolAlpaca** and **65.24% on retention**.

Top right is better. A point farther to the right does better on the new task. A higher point keeps more of the baseline’s performance. The open markers show individual runs. The lines show the fitted trade-off as we increase the learning rate at fixed rank and two epochs. Each line ends at its peak fitted accuracy. We tuned full fine-tuning separately over learning rate and epochs, using mean released accuracy across eight seeds. The black diamond marks the best verified setting from that search. At a learning rate of 0.000005 and four epochs, it averaged **67.65% tool accuracy and 61.52% retention**.

We set **alpha equal to rank** for both methods. In this adapter setup, alpha divided by rank multiplies the weight update, so the multiplier stays at one as we change rank. That could help explain why the rank curves for each method roughly trace a common trade-off. We would need to rerun the same grid with a different alpha rule to test that explanation.

## A practical starting recipe

1. **Start with MiCA at rank 32.** For a task like this one, try rank 32, alpha 32, a learning rate of 0.0001, and two epochs. That setting averaged **66.11% tool accuracy and 63.89% retention** in our eight runs. Use it as a starting point for your own data.
2. **Sweep learning rate and check the next rank.** Try a small logarithmic sweep around your starting rate and evaluate both scores. Keep alpha equal to rank in this setup so the adapter scaling factor alpha divided by rank stays at one. Then try the next ranks and check one, two, and four epochs near the better settings. A larger rank or a higher learning rate can move the trade-off, but the effect depends on where you start.
3. **Choose a retention floor and compare methods at that floor.** For a more accuracy-focused example, MiCA at rank 128, alpha 128, and learning rate 0.0004 reached **68.17% tool accuracy and 61.44% retention** after two epochs. The measured LoRA reference at rank 128, alpha 128, and 0.0008 reached **68.43% and 59.42%**. In these runs, MiCA came within 0.26 percentage points of LoRA’s tool accuracy and retained about two more points on the general benchmarks.
4. **Repeat the finalists.** Reuse the same training split and seed list across methods. Compare the mean and standard error for both metrics, then check your chosen setting on a test set that was kept out of the tuning loop. If a method looks better only on one lucky run, that advantage may disappear once you repeat it.

## Automate the retention check

Our five benchmarks give a broad check of general knowledge, commonsense reasoning, truthfulness, and instruction following. The average can hide a drop on one benchmark, and the suite samples only some of the abilities a deployed model may need. Add held-out examples of the work the model already does for you. If you teach a support assistant to call a new tool, for example, check that it can still choose the older tools, fill in their arguments, and answer requests that need no tool. A coding or multilingual assistant needs checks for those capabilities instead.

Run the same suite once on the unadapted model and automatically after training each candidate. Keep the prompts, scoring rules, and decoding settings fixed. Save the change from baseline for each capability alongside the average. For capabilities you must preserve, set a minimum acceptable score before tuning. We use EleutherAI’s [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness), which can evaluate a base checkpoint and its PEFT adapter and supports custom tasks.

## Reproduce the ToolAlpaca training run

The example uses the released ToolAlpaca snapshot from [Self-Distillation Fine-Tuning](https://github.com/idanshen/Self-Distillation/tree/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/data/tooluse_data). It downloads the original training file, checks its checksum, and reconstructs the same 3,932-example split used for the chart. The final training split reserves 12 tool groups for a separate internal test. The 97 released evaluation questions are stored in a separate file and are kept out of training.

Run this on a BF16-capable CUDA GPU. The training job used Python 3.12 and PyTorch 2.11.0 with CUDA 12.8. The cluster ran PEFT revision `afffee4b`. This example uses the standard MiCA implementation available in the [PEFT 0.20.0 release](https://github.com/huggingface/peft/releases/tag/v0.20.0).

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install peft==0.20.0 transformers==5.15.1 trl==0.22.2 \
  datasets==4.3.0 pyarrow==26.0.1 accelerate==1.15.0
```

```python
import hashlib
import unicodedata
from urllib.request import urlopen

import pyarrow as pa
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
DATA_URL = (
    "https://raw.githubusercontent.com/idanshen/Self-Distillation/"
    "d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/"
    "data/tooluse_data/train_data/data-00000-of-00001.arrow"
)
DATA_SHA256 = "4388c30d0c1d9a470b91b40cf554a241aa522315793e0d51422a7436152402c6"
SEED = 1001  # Use 1001 through 1008 for the eight-run comparison.


def tool_group(row):
    return " ".join(unicodedata.normalize("NFKC", row["name"]).split()).casefold()


with urlopen(DATA_URL, timeout=90) as response:
    raw = response.read()
if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
    raise ValueError("The released ToolAlpaca training file has changed.")

released = pa.ipc.open_stream(raw).read_all().to_pylist()
groups = sorted(
    {tool_group(row) for row in released},
    key=lambda name: hashlib.sha256(f"mica-sst-validation-v1/tooluse/{name}".encode()).digest(),
)
test_groups = set(groups[12:24])
training = [row for row in released if tool_group(row) not in test_groups]
assert len(training) == 3932

torch.backends.cuda.enable_cudnn_sdp(False)
set_seed(SEED)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

encoded = []
for row in training:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix = tokenizer(prompt, add_special_tokens=False).input_ids[-1024:]
    reply = tokenizer("\n".join(row["golden_response"]), add_special_tokens=False).input_ids
    reply = (reply + [tokenizer.eos_token_id])[:1024]
    encoded.append({
        "input_ids": prefix + reply,
        "completion_mask": [0] * len(prefix) + [1] * len(reply),
        "length": len(prefix) + len(reply),
    })
assert sum(row["length"] for row in encoded) == 2_741_251

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map={"": 0},
)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    task_type="CAUSAL_LM",
    r=32,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    init_lora_weights="mica",
))
model.print_trainable_parameters()


class RequireFiniteGradients(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        finite = [
            torch.isfinite(param.grad).all()
            for param in model.parameters()
            if param.requires_grad and param.grad is not None
        ]
        if not finite or not torch.stack(finite).all().item():
            raise FloatingPointError(f"Invalid gradients before step {state.global_step + 1}")


trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=Dataset.from_list(encoded),
    callbacks=[RequireFiniteGradients()],
    args=SFTConfig(
        output_dir=f"mica-toolalpaca-{SEED}",
        completion_only_loss=True,
        packing=False,
        padding_free=False,
        max_length=2048,
        train_sampling_strategy="group_by_length",
        length_column_name="length",
        learning_rate=1e-4,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=False,
        warmup_steps=0.1,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=SEED,
        data_seed=SEED,
        bf16=True,
        save_strategy="no",
        logging_steps=20,
        logging_nan_inf_filter=False,
        report_to="none",
    ),
)
trainer.train()
trainer.save_model(f"mica-toolalpaca-{SEED}/adapter")
```

The example trains the rank-32 MiCA setting from the recipe. For the LoRA reference in the chart, set `init_lora_weights=True`, rank and alpha to 128, and the learning rate to 0.0008. Evaluate both adapters on the same tool-use questions and retention suite.

[Explore the individual runs and hyperparameters in the interactive ToolAlpaca chart](../toolalpaca-accuracy-retention/).

## References

- Sten Rüdiger and Sebastian Raschka. [MiCA Learns More Knowledge Than LoRA and Full Fine-Tuning](https://arxiv.org/abs/2604.01694).
- Edward J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Qiaoyu Tang et al. [ToolAlpaca: Generalized Tool Learning for Language Models with 3000 Simulated Cases](https://arxiv.org/abs/2306.05301).
- Idan Shenfeld et al. [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897).
- Hugging Face. [MiCA in PEFT](https://huggingface.co/docs/peft/package_reference/lora).
- EleutherAI. [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
