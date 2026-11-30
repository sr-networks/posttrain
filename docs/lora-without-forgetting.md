A good fine-tune should teach the model something new while keeping as much of its existing ability as possible. On ToolAlpaca, we found settings where [MiCA](https://arxiv.org/abs/2604.01694) got close to LoRA’s tool-use accuracy and preserved substantially more of the model’s performance on general benchmarks. Here’s how to look for that trade-off on your own task.

## What MiCA changes

LoRA learns a low-rank update to a pretrained weight matrix. MiCA uses the same adapter structure and limits where that update can act. It uses singular value decomposition to identify directions the original matrix acts on weakly. MiCA fixes the adapter’s output to those directions and trains the weights that control how much to use each one. The aim is to learn the new behavior while disturbing less of the model’s existing computation.

## Start with two measurements

First, score the unadapted Instruct model on examples reserved for evaluating the new task. Then score it on a separate suite that reflects capabilities you want to keep. In our experiment, released ToolAlpaca accuracy measures performance on tool-use questions held out from training. Retention is average accuracy across five general benchmarks. The unadapted Qwen2.5-7B-Instruct scored **41.24% on ToolAlpaca** and **65.24% on retention**.

Top right is better. A point farther to the right does better on the new task. A higher point keeps more of the baseline’s performance. The open markers show individual runs. The lines show the fitted trade-off as we increase the learning rate at fixed rank and two epochs. Each line ends at its peak fitted accuracy. The black diamond marks the highest-accuracy full fine-tuning setting measured across eight seeds so far. At a learning rate of 0.000005 and four epochs, it averaged **67.65% tool accuracy and 61.52% retention**.

We set **alpha equal to rank** for both methods. In this adapter setup, alpha divided by rank multiplies the weight update, so the multiplier stays at one as we change rank. That could help explain why the rank curves for each method roughly trace a common trade-off. We would need to rerun the same grid with a different alpha rule to test that explanation.

## A practical starting recipe

1. **Start with MiCA at rank 32.** For a task like this one, try rank 32, alpha 32, a learning rate of 0.0001, and two epochs. That setting averaged **66.11% tool accuracy and 63.89% retention** in our eight runs. Use it as a starting point for your own data.
2. **Sweep learning rate and check the next rank.** Try a small logarithmic sweep around your starting rate and evaluate both scores. Keep alpha equal to rank in this setup so the adapter scaling factor alpha divided by rank stays at one. Then try the next ranks and check one, two, and four epochs near the better settings. A larger rank or a higher learning rate can move the trade-off, but the effect depends on where you start.
3. **Choose a retention floor and compare methods at that floor.** For a more accuracy-focused example, MiCA at rank 128, alpha 128, and learning rate 0.0004 reached **68.17% tool accuracy and 61.44% retention** after two epochs. The measured LoRA reference at rank 128, alpha 128, and 0.0008 reached **68.43% and 59.42%**. In these runs, MiCA came within 0.26 percentage points of LoRA’s tool accuracy and retained about two more points on the general benchmarks.
4. **Repeat the finalists.** Reuse the same training split and seed list across methods. Compare the mean and standard error for both metrics, then check your chosen setting on a test set that was kept out of the tuning loop. If a method looks better only on one lucky run, that advantage may disappear once you repeat it.

## Try it with PEFT

Install the MiCA implementation from our [PEFT fork](https://github.com/sr-networks/peft/tree/mica) together with the training libraries.

```bash
python -m pip install "peft @ git+https://github.com/sr-networks/peft.git@7cda0b3d66b7c8a0fbc631fb71ff1366c1ee8d2a" datasets trl
```

Save your training examples in `train.jsonl`, with one JSON object per line. Each object has a `prompt` list containing the user message and a `completion` list containing the assistant response. TRL applies the model’s chat template and trains on the completion tokens. [TRL dataset formats](https://huggingface.co/docs/trl/sft_trainer#expected-dataset-type-and-format).

```json
{"prompt":[{"role":"user","content":"What is the status of order 123?"}],"completion":[{"role":"assistant","content":"{\"name\":\"get_order\",\"arguments\":{\"id\":123}}"}]}
```

```python
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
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

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=load_dataset("json", data_files="train.jsonl", split="train"),
    args=SFTConfig(
        output_dir="mica-adapter",
        learning_rate=1e-4,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        max_length=2048,
        completion_only_loss=True,
        eos_token="<|im_end|>",
        bf16=True,
        seed=1001,
    ),
)
trainer.train()
trainer.save_model("mica-adapter")
```

This example fine-tunes the Instruct checkpoint with MiCA. Set `init_lora_weights=True` to run a standard LoRA comparison, then tune the learning rate for each method independently. Evaluate the saved adapter on the new task and your retention suite before choosing a setting.

[Explore the individual runs and hyperparameters in the interactive ToolAlpaca chart](../toolalpaca-accuracy-retention/).
