You do not always need frontier teacher traces or a giant LoRA adapter to specialize a reasoning model on a demanding professional domain. Using pure reinforcement learning (GRPO) with a **78 MB attention-only LoRA**—leaving all Mixture-of-Experts (MoE) feed-forward weights frozen—we trained `Inkling-2-Mini` to write German law exams directly from base weights.

On the held-out **BenGER Benchathon** test set (15 unseen exams), this lightweight adapter **doubled the exam pass rate from 20% to 40%** (`42.3 → 45.3` points) while cutting response length by **12%**. Across our full **111-exam evaluation suite**, it matched a **729 MB** teacher-distilled SFT adapter in pass rate (`22.5%` vs. `18.0%` base) using **9.3× fewer adapter parameters** and **17% fewer output tokens**—with zero teacher demonstrations and less than a dollar in RL compute.

Here is how the data, reward design, and attention-only GRPO recipe work in practice.

## The task and the data: German law exams in *Gutachtenstil*

German university and state law exams (*Klausuren*) are a demanding test of structured reasoning. Given a multi-paragraph factual scenario (*Sachverhalt*) in civil, criminal, or public law, the candidate must identify every relevant statutory claim or offense and work through it step by step in **Gutachtenstil** (German legal opinion style):

1. **Obersatz (Hypothesis):** State the legal question neutrally—*"A könnte sich wegen Totschlags gemäß § 212 Abs. 1 StGB strafbar gemacht haben..."* (*A may be liable for manslaughter under § 212(1) StGB...*).
2. **Definition:** Recall the exact statutory elements and doctrinal tests.
3. **Subsumtion (Application):** Apply each element methodically to the concrete facts of the case, resolving doctrinal disputes where scholars or courts disagree.
4. **Ergebnis (Conclusion):** Close with a binding legal result only after the analysis is complete.

For training, we draw on university exam cases and official model solutions (*Musterlösungen*) published in the open-access journal [ZJS (*Zeitschrift für das Juristische Studium*)](https://www.zjs-online.com/). You can browse **28 cleared German law training examples**—including full case prompts, reasoning traces, and *Gutachtenstil* solutions—in our public [ZJS case review viewer](https://sr-networks.github.io/zjs-kimi-review/).

For evaluation, we grade every generated exam on the **BenGER 10-dimension rubric** (`0–100` scale, with `50+` marking a passing exam) from [Nagl et al. (EMNLP 2026)](https://arxiv.org/abs/2605.28183). The rubric scores legal correctness (*Ergebnisrichtigkeit*), statutory citations, doctrinal knowledge, quality of subsumption, focus on key issues, *Gutachtenstil* rigor, structure, language, and formalities. All 15 official Benchathon exams are strictly held out from training.

```text
Example structure of a criminal-law Klausur (from our public ZJS review set):

# A. Strafbarkeit des A
## I. Totschlag durch aktives Tun, § 212 Abs. 1 StGB
A könnte sich wegen Totschlags gemäß § 212 Abs. 1 StGB strafbar gemacht haben,
indem er auf den am Boden liegenden O eintrat.

### 1. Objektiver Tatbestand
A müsste den O getötet haben. Hierfür müsste sein Verhalten für den Eintritt
des Todes kausal und objektiv zurechenbar gewesen sein...
```

## Why attention-only LoRA works so well for MoE RL

The single biggest practical lever in our setup is **where** the LoRA weights go.

A standard LoRA fine-tune adapts both the attention layers and the MLP / MoE expert layers—producing a `729 MB` adapter on `Inkling-2-Mini`. When we apply sparse reinforcement learning updates to all of those MoE experts, the noisy policy gradient quickly overwrites factual legal knowledge stored inside the feed-forward weights, and overall exam quality drops.

Restricting LoRA strictly to the **attention projections** (`train_mlp=False`, `train_unembed=False`, rank `r = 32`) changes the dynamic completely:

- **Factual memory stays intact.** All MoE feed-forward experts and the output head remain frozen, so the model keeps its pretrained knowledge of German statutes and case law.
- **Attention learns how to reason and structure.** Updating only the `288` attention tensors (`78.3 MB`, **9.3× smaller** than a full MLP+attention adapter) is enough to sharpen issue spotting, statutory routing, and *Gutachtenstil* discipline.
- **No SFT warm start required.** Starting GRPO directly from the base model (`lora_B = 0`) avoids fighting the style of an off-policy teacher and consistently produced stronger gains than running RL on top of an SFT checkpoint.

## The working GRPO recipe

To make on-policy reinforcement learning reliable on long-form legal writing, four design details matter alongside attention-only LoRA:

1. **Score with verifiable legal checklists, not vague holistic grades.** Asking a judge for a single `0–100` score during RL produces noisy advantages within a rollout group. Instead, we extract a structured checklist from each training case’s model solution: concrete legal milestones (did the answer identify the right norm, work through the required elements, and address the core dispute?) minus fatal-error penalties (*pitfalls*, such as missing a decisive prerequisite or inverting a legal test). Binary milestone checks give clean, high-contrast learning signal.
2. **Filter the curriculum to medium-difficulty cases.** Out of 449 ZJS training cases, we keep the **224 prompts** where the base model shows real variance across samples—skipping trivial cases it already aces and impossible cases where every rollout scores zero. During training, any group whose reward spread falls below `0.04` is skipped.
3. **Sample wide groups with a generous token ceiling.** We sample **8 rollouts per prompt** (`4` prompts per step = `32` rollouts/step) with a `32,000`-token ceiling so chain-of-thought reasoning finishes cleanly (`< 2%` truncation), and use batch-level advantage scaling (Dr. GRPO).
4. **Use a non-inverting efficiency tie-breaker—and stop early.** Hard length penalties break RL on reasoning tasks because they can rank a short *wrong* answer above a longer *right* one. A small non-inverting tie-breaker (`0.03`) only rewards conciseness among solutions of comparable checklist accuracy. Because we train without a KL penalty (`KL = 0`), we evaluate intermediate checkpoints on held-out exams rather than trusting the training proxy blindly: holistic legal quality peaks cleanly around **step 12** (`~12` optimization steps, under **USD 0.40** in RL compute) before drifting if trained much longer.

## Results: matching a 9.3× larger teacher SFT model with shorter outputs

We compared three policies under identical decoding and grading settings across both the **15 unseen Benchathon exams** and our **full 111-exam evaluation suite** (combining Benchathon with held-out ZJS cases across civil, criminal, and public law):

| Model | Adapter | Benchathon (15 unseen) | Full Suite (111 exams) | Median Length (111) |
|---|---:|---:|---:|---:|
| **Base model** (`Inkling-2-Mini`) | — | `42.3` (`20.0%` pass) | `40.4` (`18.0%` pass) | `11,153` tok |
| **Teacher SFT** (frontier traces) | `729 MB` | `41.0` (`26.7%` pass) | **`41.4`** (**`22.5%`** pass) | `11,646` tok (`+4%`) |
| **Attention-only GRPO** (RL only) | **`78 MB`** | **`45.3`** (**`40.0%`** pass) | `41.0` (**`22.5%`** pass) | **`9,224` tok (`−17%`)** |

Three practical results stand out:

- **Stronger out-of-the-box generalization on official Benchathon.** On the 15 unseen Benchathon exams, attention-only GRPO improved by **+3.1 points** over the base model (`+4.3` over Teacher SFT), doubled the pass rate from `20%` to `40%`, and finished with `12%` fewer tokens (`7.3k` vs. `8.2k` base and `10.1k` SFT).
- **Teacher-free parity across 111 exams at a fraction of the footprint.** Across all 111 paired exams, pure RL raised the pass rate by the exact same `+4.5` percentage points as full teacher-distilled SFT (`18.0% → 22.5%`), without generating a single teacher trace and with a `78 MB` adapter that deploys trivially in multi-LoRA serving.
- **Faster, cheaper inference—with one clear caveat.** Cutting median completion length by **17%** (`11.2k → 9.2k` tokens) directly lowers latency and serving cost. On concise single-issue exams like Benchathon, trimming meandering chain-of-thought improved accuracy. On unusually dense, multi-claim exams (`12k+` baseline tokens), the same brevity habit compressed answers by `25%` and occasionally left secondary claims underdeveloped.

## Best practices to take away

If you are post-training a compact MoE reasoning model for complex domain work—legal analysis, compliance, medicine, or technical writing—this setup gives a clean, low-cost starting point:

1. **Start with attention-only LoRA (`train_mlp=False`, `r = 32`) for RL.** Keeping MoE experts frozen protects domain knowledge, stabilizes GRPO, and shrinks the adapter by an order of magnitude.
2. **Invest in checklist verifiers over holistic LLM judges.** Decomposing expert model solutions into concrete binary milestones and fatal pitfalls gives GRPO far sharper within-group signal than an overall rubric score.
3. **Skip SFT if your base reasoning model already knows the domain.** Pure on-policy RL from base weights avoids teacher style mismatch and requires no synthetic dataset pipeline.
4. **Audit on unseen exams and watch length compression.** Evaluate intermediate checkpoints on a strictly held-out test set, and dial the efficiency tie-breaker down to `0.0` if your hardest tasks require exhaustive multi-issue coverage.

## References

- Nagl et al. (EMNLP 2026). [BenGER: A Benchmark for German Legal Exam Solutions](https://arxiv.org/abs/2605.28183).
- [Public ZJS German Law Training Examples Viewer](https://sr-networks.github.io/zjs-kimi-review/) (28 cleared *Klausuren* with reasoning traces and *Gutachtenstil* solutions) and [ZJS (*Zeitschrift für das Juristische Studium*)](https://www.zjs-online.com/).
- Shao et al. (2024). [DeepSeekMath / GRPO: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
- Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Hugging Face TRL. [Inkling-2-Mini Harness Adapter Recipe](https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Inkling-2-Mini).
