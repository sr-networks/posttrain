A good fine-tune should teach the model something new while keeping as much of its existing ability as possible. On ToolAlpaca, [MiCA](https://arxiv.org/abs/2604.01694) reached LoRA and full fine-tuning levels of tool-use accuracy while preserving substantially more of the model’s performance on general benchmarks than LoRA. Here’s how to look for that trade-off on your own task.

## What MiCA changes

LoRA learns a low-rank update to a pretrained weight matrix. MiCA uses the same adapter structure and limits where that update can act. It uses singular value decomposition to identify directions the original matrix acts on weakly. MiCA fixes the adapter’s output to those directions and trains the weights that control how much to use each one. The aim is to learn the new behavior while disturbing less of the model’s existing computation.

## Start with two measurements

First, score the unadapted Instruct model on examples reserved for evaluating the new task. Then score it on a separate suite that reflects capabilities you want to keep. In our experiment, released ToolAlpaca accuracy measures performance on tool-use questions held out from training. Retention averages HellaSwag, TruthfulQA-MC1, MMLU, IFEval, and WinoGrande. The unadapted Qwen2.5-7B-Instruct scored **41.24% on ToolAlpaca** and **65.24% on retention**.

Top right is better. A point farther to the right does better on the new task. A higher point keeps more of the baseline’s performance. The open markers show individual runs. The lines show the fitted trade-off as we increase the learning rate at fixed rank and two epochs. Each line ends at its peak fitted accuracy. We tuned full fine-tuning separately over learning rate and epochs, using mean released accuracy across eight seeds. The black diamond marks the best verified setting from that search. At a learning rate of 0.000005 and eight epochs, it averaged **68.43% tool accuracy and 61.88% retention**.

We set **alpha equal to rank** for both methods. In this adapter setup, alpha divided by rank multiplies the weight update, so the multiplier stays at one as we change rank. That could help explain why the rank curves for each method roughly trace a common trade-off. We would need to rerun the same grid with a different alpha rule to test that explanation.

## A practical starting recipe

1. **Start with MiCA at rank 32.** For a task like this one, try rank 32, alpha 32, a learning rate of 0.0001, and two epochs. That setting averaged **66.11% tool accuracy and 63.89% retention** in our eight runs. Use it as a starting point for your own data.
2. **Sweep learning rate and check the next rank.** Try a small logarithmic sweep around your starting rate and evaluate both scores. Keep alpha equal to rank in this setup so the adapter scaling factor alpha divided by rank stays at one. Then try the next ranks and check one, two, and four epochs near the better settings. A larger rank or a higher learning rate can move the trade-off, but the effect depends on where you start.
3. **Choose a retention floor and compare methods at that floor.** For a more accuracy-focused example, MiCA at rank 128, alpha 128, and learning rate 0.0004 reached **68.17% tool accuracy and 61.44% retention** after two epochs. The measured LoRA reference at rank 128, alpha 128, and 0.0008 reached **68.43% and 59.42%**. In these runs, MiCA came within 0.26 percentage points of LoRA’s tool accuracy and retained about two more points on the general benchmarks.
4. **Repeat the finalists.** Reuse the same training split and seed list across methods. Compare the mean and standard error for both metrics, then check your chosen setting on a test set that was kept out of the tuning loop. If a method looks better only on one lucky run, that advantage may disappear once you repeat it.

## Automate the retention check

Our five benchmarks give a broad check of general knowledge, commonsense reasoning, truthfulness, and instruction following. The average can hide a drop on one benchmark, and the suite samples only some of the abilities a deployed model may need. Add held-out examples of the work the model already does for you. If you teach a support assistant to call a new tool, for example, check that it can still choose the older tools, fill in their arguments, and answer requests that need no tool. A coding or multilingual assistant needs checks for those capabilities instead.

Run the same suite once on the unadapted model and automatically after training each candidate. Keep the prompts, scoring rules, and decoding settings fixed. Save the change from baseline for each capability alongside the average. For capabilities you must preserve, set a minimum acceptable score before tuning. We use EleutherAI’s [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness), which can evaluate a base checkpoint and its PEFT adapter and supports custom tasks.

## Train a MiCA adapter with PEFT

This is the training skeleton for the rank-32 MiCA setting. Use PEFT 0.20.0 or later, which supports MiCA through `LoraConfig`. Put your training examples in `train.jsonl`, with a `prompt` and a `completion` in each row. TRL uses the prompt as context and trains on the completion. [TRL dataset formats](https://huggingface.co/docs/trl/sft_trainer#expected-dataset-type-and-format).

```bash
pip install "peft>=0.20.0" transformers trl datasets
```

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

train = load_dataset("json", data_files="train.jsonl", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-7B-Instruct",
    train_dataset=train,
    peft_config=LoraConfig(
        task_type="CAUSAL_LM",
        init_lora_weights="mica",
        target_modules=["q_proj", "v_proj"],
        r=32,
        lora_alpha=32,
        lora_dropout=0.05,
    ),
    args=SFTConfig(
        output_dir="mica-adapter",
        learning_rate=1e-4,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        completion_only_loss=True,
        seed=1001,
    ),
)
trainer.train()
trainer.save_model("mica-adapter")
```

For standard LoRA, set `init_lora_weights=True` and tune its learning rate separately. The chart used Qwen2.5-7B-Instruct at revision `a09a3545`, seeds 1001 through 1008, and 3,932 examples from the SDFT ToolAlpaca snapshot after reserving 12 tool groups for a separate internal test. We capped prompts and completions at 1,024 tokens each. The 97 released evaluation questions were held out. [ToolAlpaca data snapshot](https://github.com/idanshen/Self-Distillation/tree/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/data/tooluse_data).

[Explore the individual runs and hyperparameters in the interactive ToolAlpaca chart](../toolalpaca-accuracy-retention/).

## References

- Sten Rüdiger and Sebastian Raschka. [MiCA Learns More Knowledge Than LoRA and Full Fine-Tuning](https://arxiv.org/abs/2604.01694).
- Edward J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Qiaoyu Tang et al. [ToolAlpaca: Generalized Tool Learning for Language Models with 3000 Simulated Cases](https://arxiv.org/abs/2306.05301).
- Idan Shenfeld et al. [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897).
- Hugging Face. [MiCA in PEFT](https://huggingface.co/docs/peft/package_reference/lora).
- EleutherAI. [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
