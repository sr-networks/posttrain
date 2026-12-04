A 78.3 MB attention-only LoRA trained with **USD 0.38** of pure on-policy GRPO directly from base weights—no teacher traces and no supervised warm start—matched our strongest 729.3 MB DeepSeek-V4.1-Flash teacher SFT adapter across **111 paired German law exams** (`22.5%` pass rate vs. `18.0%` untrained base) while cutting median completion length by **17.3%**. On the untouched 15-case official Benchathon split, it reached **45.33** and doubled the pass rate from `20.0%` to `40.0%`.

Those gains came with an equally important scientific caveat. Evaluating both champions on **60 completely untouched blind exams** exposed roughly **2 points of dev-set selection bias** on our 51-case development panel for *both* SFT and RL, and revealed that even a mild efficiency tie-breaker can over-compress long, multi-issue exams by `25%`.

This note documents the full eight-experiment ablation sequence on `thinkingmachines/Inkling-2-Mini` (Tinker `:free`), what broke in naive GRPO, which parts of Hugging Face’s attention-only TRL recipe fixed it, and what the 111-case blind audit actually shows.

## The task and the SFT baseline

German law state-style exams (*Klausuren*) require structured legal subsumption (*Gutachtenstil*): identifying the governing statutory norms, working through claim elements step by step, resolving doctrinal disputes, and reaching a legally defensible result across civil, criminal, and public law.

We grade generated solutions on the **BenGER 10-dimension rubric** (`0–100` scale, `>= 50` passing) using a fixed deterministic judge (`meta/muse-spark-1.3-contributor`, `T = 0.0`). Every checkpoint below was evaluated under the exact same generation protocol: `T = 1.0`, `top_p = 1.0`, reasoning `effort = 0.1`, `max_tokens = 48,000`, and fixed per-case seeds (`seed_base = 3407`).

Our starting baseline was **DS-97 SFT**: a rank-16 LoRA (`729.3 MB`, MLP + attention adapters, `train_unembed=False`) trained for one epoch (`28` steps, `ans_w = 3.0`) on compact German-law solutions generated with English reasoning traces by DeepSeek-V4.1-Flash. On our 51-case development panel (`confirmation51`), DS-97 improved over the untrained base from **39.33** (`17.6%` pass) to **42.40** (`+3.07 ± 1.28`, 95% bootstrap CI `[+0.57, +5.53]`, `36W/3T/12L`, `23.5%` pass).

When we tried to push past `42.40` with more SFT data or a second epoch, gains flattened or regressed. That raised the core question: could on-policy reinforcement learning improve legal reasoning on top of—or instead of—teacher SFT?

## Why naive GRPO degraded the model

Our first RL attempt (`v3`) initialized GRPO from the `42.40` DS-97 checkpoint (`train_mlp=True`, `r = 16`, `729.3 MB`), sampled `G = 4` rollouts per prompt capped at `24,000` tokens, and scored completions against item-level legal checklists (binary statutory/doctrinal milestones minus fatal-error penalties) with a `-0.15` length penalty.

After 15 steps, `confirmation51` dropped from **42.40 to 39.92** (`-2.48 ± 1.07` vs. init, 95% CI `[-4.55, -0.38]`). Every single one of the ten BenGER dimensions fell, led by legal correctness (`ergebnisrichtigkeit -1.22`).

Inspecting the saved adapters and rollout logs isolated two concrete failure mechanisms:

1. **Unfrozen MoE experts drifted rapidly.** Across just 15 RL steps, the LoRA `B` matrices moved by **52.7%** in relative L2 norm (`cos = 0.884` against init). Because `Inkling-2-Mini` stores domain facts largely inside its sparse MoE MLP experts, noisy sparse-reward policy gradients overwrote legal knowledge far faster than they improved reasoning structure.
2. **The length penalty inverted rollout rankings.** The `-0.15` penalty fired on `94 / 435` (`21.6%`) completed rollouts and caused **34 / 524 (`6.5%`) direct pairwise ranking inversions** inside groups—assigning a higher advantage to a shorter, legally worse answer than to a longer, legally better one.

## Borrowing Hugging Face’s attention-only GRPO recipe

Rather than tuning around those symptoms, we adapted Hugging Face’s TRL recipe for [Inkling-2-Mini-codex-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted) and ported five specific changes to Tinker `:free`:

1. **Attention-only LoRA (`train_mlp=False, train_unembed=False, r = 32`).** Updating only the `288` `.attn.*` projection tensors cuts adapter size by **9.3×** (`729.3 MB → 78.3 MB`) and keeps every MoE expert FFN and the unembedding head completely frozen. We verified on Tinker that `create_training_client_from_state` on `external_weights/` preserves this exact attention-only layout on resume.
2. **Pure-base initialization (`lora_B = 0`).** Initializing RL from the unadapted base checkpoint instead of an off-policy SFT adapter avoids subspace conflict between teacher imitation and on-policy exploration.
3. **Larger rollout groups and a higher token cap (`G = 8`, `4` prompts/step = `32` rollouts/step, `32k` cap).** Doubling group size lowered advantage noise and raising the rollout cap cut truncation below `2%`.
4. **Non-inverting efficiency tie-breaker (`0.03`).** Instead of penalizing length across the board, a tiny `0.03` efficiency bonus only separates rollouts that already achieve comparable checklist accuracy; it cannot rank a worse legal analysis above a better one.
5. **Curriculum-filtered checklist verifier with Dr. GRPO scaling.** We filtered our `449` German law training cases to `224` high-variance prompts where the base model neither solved everything nor scored zero, scored rollouts on item-level legal milestones and pitfalls (fatal dogmatic errors or missed statutory prerequisites), scaled advantages at batch level (Dr. GRPO), and skipped zero-signal groups with reward spread below `0.04`.

## Eight controlled experiments on confirmation51

To separate the effect of each design choice, we ran eight controlled SFT, GRPO, and Rejection Fine-Tuning (RFT) experiments under the same `confirmation51` evaluation harness.

![Forest plot comparing all eight controlled SFT, GRPO, and RFT experiments against untrained base on confirmation51](inkling2-grpo-ablations.png)

| Experiment / Checkpoint | Adapter Layout | Init | Mean (`n=51`) | Paired Δ vs. Base | 95% CI | Pass (`≥50`) | Med Tokens |
|---|---|---|---:|---:|---:|---:|---:|
| Untrained Base | — | — | `39.33` | `0.00` | — | `17.6%` | `11,153` |
| `DS-97` SFT (1 ep, DeepSeek traces) | `729.3 MB` MLP+Attn (`r=16`) | Base | **`42.40`** | **`+3.07 ± 1.28`** | `[+0.57, +5.53]` | `23.5%` | `11,928` |
| `Pure-Base HF-GRPO` Step 12 (USD 0.38) | **`78.3 MB` Attn-only (`r=32`)** | Base | **`42.09`** | **`+2.75 ± 1.04`** | `[+0.76, +4.84]` | `21.6%` | **`10,701`** |
| `v4` SFT→HF-GRPO Step 10 | `78.3 MB` Attn-only (`r=32`) | `AttnOnly-DS97` | `41.74` | `+2.40 ± 0.96` | `[+0.58, +4.23]` | `21.6%` | `13,760` |
| `AttnOnly-DS97` SFT (1 ep) | `78.3 MB` Attn-only (`r=32`) | Base | `41.23` | `+1.89 ± 1.35` | `[-0.77, +4.54]` | `21.6%` | `14,286` |
| `v4` SFT→HF-GRPO Step 15 | `78.3 MB` Attn-only (`r=32`) | `AttnOnly-DS97` | `41.16` | `+1.82 ± 1.36` | `[-0.75, +4.52]` | **`29.4%`** | `11,945` |
| `RL12 → DS-97` SFT Polish | `78.3 MB` Attn-only (`r=32`) | `Pure-RL s12` | `41.06` | `+1.73 ± 1.24` | `[-0.66, +4.19]` | `17.6%` | `10,982` |
| `Pure-Base 6×8` Full-Decay Step 15 | `78.3 MB` Attn-only (`r=32`) | Base | `40.55` | `+1.22 ± 1.40` | `[-1.48, +4.02]` | `17.6%` | `11,288` |
| `v3` Naive GRPO Step 15 | `729.3 MB` MLP+Attn (`r=16`) | `DS-97` | `39.92` | `+0.59 ± 1.35` | `[-2.09, +3.23]` | `19.6%` | `13,309` |
| Stage-2 On-Policy RFT (`71` passing) | `729.3 MB` MLP+Attn (`r=16`) | `DS-97` | `39.69` | `+0.35 ± 1.47` | `[-2.46, +3.30]` | `17.6%` | `13,949` |
| `v5` KL-Anchored BenGER10 GRPO s10 | `78.3 MB` Attn-only (`r=32`) | `AttnOnly-DS97` | `39.44` | `+0.11 ± 1.28` | `[-2.38, +2.62]` | `15.7%` | `13,519` |
| `Pure-Base HF-GRPO` Step 24 (overshoot) | `78.3 MB` Attn-only (`r=32`) | Base | `39.31` | `-0.02 ± 1.43` | `[-2.79, +2.79]` | `17.6%` | `10,984` |

Four diagnostic findings stood out from the negative results:

- **Pure-Base RL beat SFT→RL by a wide margin in delta.** Starting from `AttnOnly-DS97` (`41.23`), `v4` GRPO added `+0.51` at Step 10 (`41.74`) and hit the highest `confirmation51` pass rate (`29.4%` at Step 15). Starting from zero-initialized attention LoRA on Base (`39.33`), `Pure-Base HF-GRPO` added **`+2.75 ± 1.04`** at Step 12 (`42.09`), improving all **10/10** BenGER dimensions (`ergebnisrichtigkeit +0.90`, `rechtsgrundlagen +0.38`, `rechtskenntnis +0.35`, `subsumtion +0.26`) and beating `DS-97` on the 38 matched ZJS checklist cases inside `confirmation51` (`41.62` vs. `41.25`).
- **`KL = 0` still has a sharp overshoot cliff.** On our held-out 11-case checklist monitor (`val11`), `Pure-Base HF-GRPO` climbed `+83%` from `0.093` (Step 0) to `0.160` (Step 10, cutting pitfalls in half from `0.73` to `0.36`) and `0.170` (Step 20). Yet holistic BenGER peaked at Step 12 (`42.09`, `||lora_B|| = 0.2155`) and fell all the way back to `39.31` by Step 24 (`||lora_B|| = 0.2375`). Surface polish kept rising (`sprache 1.961`, `formalia 0.971`—all-time highs) while legal correctness collapsed (`ergebnisrichtigkeit -1.26`). Without a KL anchor, checklist optimization quietly Goodharts past Step 12–15.
- **Holistic LLM-judge rewards + per-token KL underperformed checklists (`v5`).** We verified Tinker’s `compute_logprobs()` matches rollout log-probabilities to `0.000000` max absolute difference and trained `v5` directly on holistic 10-dimension BenGER scores with `kl_coef = 0.08`. That held `kl_k3` flat at `0.010–0.012` (`cos = 0.9835`), but `confirmation51` dropped to `39.44` (`-1.78` vs. init). Noisy holistic scores gave weaker within-group contrast than binary legal milestones.
- **Both Stage-2 RFT and Stage-3 RL→SFT diluted the champion.** Harvesting `1,337` on-policy rollouts yielded `71` verified passing solutions (`BenGER ≥ 50`, mean `56.29`), but one epoch of RFT on top of `DS-97` fell from `42.40` to `39.69`: high-entropy `T = 1.0` self-samples (`val_nll = 1.251` vs. DeepSeek `1.066`) and public-law skew (`41/71`) degraded the teacher SFT distribution. Conversely, running one epoch of `DS-97` SFT on top of `Pure-Base s12` pulled `42.09` down to `41.06`.

## The 60-case blind showdown and 111-case audit

After evaluating eleven checkpoints on `confirmation51`, we knew the top two candidates—`DS-97` SFT (`42.40`) and `Pure-Base HF-GRPO` Step 12 (`42.09`)—could carry winner’s-curse selection bias. Before calling anything a win, we locked both checkpoints and ran a **zero-selection-bias showdown on 60 completely untouched exams**:

- **`benchathon15`**: `15` untouched official BenGER Benchathon exams (disjoint from all training and dev splits).
- **`lockbox45`**: `45` untouched ZJS exams held out before training (`15` public law, `15` criminal law, `15` civil law; `sha256: 6192e34f36f3cb68`).

Combined with `confirmation51`, this gives **111 paired German law exams** across three splits under identical decoding and judge settings.

| Policy | `confirmation51` (51 dev) | **Blind `benchathon15`** (15) | **Blind `lockbox45`** (45) | **Combined Blind 60** | **All 111 Paired Exams** | Pass Rate (`≥50`, All 111) | Med Tokens (All 111) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Untrained Base** | `39.33` (`17.6%`) | `42.27` (`20.0%`, `8.2k` tok) | **`40.92`** (`17.8%`, `12.1k` tok) | **`41.26`** (`18.3%`, `11.1k` tok) | `40.37` | `18.0%` (`20/111`) | `11,153` |
| **`DS-97` SFT (`729.3 MB`)** | **`42.40`** (`+3.07 ± 1.28`) | `41.00` (`-1.27 ± 3.91`, `10.1k` tok) | `40.31` (`-0.61 ± 1.41`, `13.5k` tok) | `40.48` (`-0.78 ± 1.42`, `21.7%` pass) | **`41.36`** (`+0.99 ± 0.98`, `CI [-0.89, +2.90]`) | **`22.5%`** (`25/111`) | `11,646` (`+4.4%`) |
| **`Pure-Base HF-GRPO s12` (`78.3 MB`)** | **`42.09`** (`+2.75 ± 1.04`) | **`45.33`** (`+3.07 ± 2.61`, **`40.0%` pass**, `7.3k` tok) | `38.37` (`-2.56 ± 1.22`, `9.1k` tok) | `40.11` (`-1.15 ± 1.15`, **`23.3%` pass**) | **`41.02`** (`+0.64 ± 0.80`, `CI [-0.86, +2.18]`) | **`22.5%`** (`25/111`) | **`9,224`** (**`-17.3%`**) |

Breaking down `lockbox45` by legal domain makes the mechanism unmistakable:

| `lockbox45` Domain (`n = 15` each) | Untrained Base | `DS-97` SFT | `Pure-Base HF-GRPO s12` |
|---|---:|---:|---:|
| Public Law (*Öffentliches Recht*) | `42.97` (`9,501` tok) | **`44.93`** (`12,859` tok) | `41.23` (`8,603` tok) |
| Criminal Law (*Strafrecht*) | **`39.10`** (`11,806` tok) | `35.83` (`13,571` tok) | `35.70` (`9,133` tok) |
| Civil Law (*Zivilrecht*) | **`40.70`** (`12,120` tok) | `40.17` (`13,459` tok) | `38.17` (`9,830` tok) |

Two lessons jump off the page:

1. **Selection bias on a 51-case `T = 1.0` dev panel is roughly 2 points.** Both `DS-97` (`42.40 → 40.48` blind) and `Pure-RL s12` (`42.09 → 40.11` blind) dropped by about two points once moved out of the checkpoint-selection loop. With paired `SE ≈ 1.1–1.3` on 51 stochastic exams, picking the winner out of a dozen runs will reliably overestimate the true lift unless you audit on a sealed holdout. Across all 111 paired exams, both methods deliver a real `+4.5` percentage-point pass-rate lift (`18.0% → 22.5%`, `20 → 25` passing exams) and a modest `+0.6` to `+1.0` mean gain whose 95% CI still spans zero.
2. **Token compression cuts both ways.** Look at Panel B in the top figure. On concise `benchathon15` exams (`8,235` base median tokens), `Pure-RL s12` trimmed `11.7%` of meandering chain-of-thought (`7,271` tokens) and jumped **`+3.07` points** over Base (`+4.33` over `DS-97`, `9W/0T/6L`, `40.0%` pass). On dense, multi-issue `lockbox45` exams (`12,108` base median tokens), the same learned brevity habit compressed completions by **`24.6%`** (`9,133` tokens), dropping secondary claims and dragging the score down **`-2.56 ± 1.22`**. Meanwhile `DS-97` SFT expanded token usage (`+11%` to `+22%`) across both blind splits.

## Practical takeaways and next levers

If you are post-training a sparse MoE reasoning model on a modest budget for long-form domain analysis, four rules held up across all eight runs:

1. **Freeze the MoE experts first for small-budget RL.** Attention-only LoRA (`train_mlp=False, train_unembed=False, r = 32`) was the single biggest stability lever: `9.3×` smaller adapters, zero catastrophic forgetting of statutory facts, and USD 0.38 of pure RL matched a 729 MB teacher SFT run in pass rate across 111 exams while cutting inference tokens by `17.3%`.
2. **Do not trust a 50-case `T = 1.0` dev panel for final claims.** Keep an untouched lockbox of at least `45–60` cases strictly outside checkpoint selection, and report paired SEs and bootstrap CIs across both splits.
3. **Evaluate intermediate checkpoints whenever `KL = 0`.** In our pure-base run, the checklist proxy kept climbing through Step 20 while holistic legal accuracy peaked at Step 12 (`||lora_B|| ≈ 0.215`) and collapsed by Step 24.
4. **Remove even mild length bonuses on multi-issue exams.** Even a `0.03` non-inverting efficiency tie-breaker created a `−25%` compression habit that helped shorter exams (`+3.07` on `benchathon15`) but hurt dense multi-claim cases (`-2.56` on `lockbox45`).

To break cleanly past the `~41–42` BenGER ceiling on `Inkling-2-Mini`, three concrete levers remain open: setting the length tie-breaker strictly to `0.0` during RL, training and evaluating at higher reasoning effort (`0.3–0.5` instead of `0.1`), and replacing sparse scalar checklist rewards with dense per-token [On-Policy Distillation (OPD)](../../distillation/) from a stronger legal teacher.

## Experiment logs and references

All runs, hyperparameters, and evaluation reports were logged to Weights & Biases:

- **60-Case Blind Showdown (`Base` vs. `DS-97` vs. `Pure-RL s12`)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-blind60-showdown-base-vs-ds97-vs-purerl12-20261204?nw=nwuserstenruediger)
- **Pure-Base Attention-Only HF-GRPO (`4×8`, 25 steps, Step 12 peak)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-grpo-hf-purebase-attnonly-r32-chk-25steps-20261204?nw=nwuserstenruediger)
- **Pure-Base `6×8` Full-Decay GRPO (15 steps)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-grpo-hf-purebase-attnonly-r32-g8x6-15steps-fulldecay-20261204?nw=nwuserstenruediger)
- **`DS-97` SFT Baseline (`r = 16`, MLP+Attn, `no-unembed`)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-deepseek97-rtok13k-answ3-1ep-nounembed-r16-20261203?nw=nwuserstenruediger)
- **`AttnOnly-DS97` SFT (`r = 32`, attention-only)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-deepseek97-rtok13k-answ3-1ep-attnonly-r32-20261203?nw=nwuserstenruediger)
- **`v4` SFT→HF-GRPO (attention-only, Step 10/15)**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-grpo-hf-attnonly-r32-sft4123-45steps-20261203?nw=nwuserstenruediger)
- **`v5` KL-Anchored Direct-BenGER10 GRPO**: [W&B run](https://forge.coreweave.com/wandb/sten-ruediger-capgemini/benger-art/runs/tinker-inkling2-mini-grpo-hf-kl-benger10-attnonly-r32-30steps-20261203?nw=nwuserstenruediger)
- Hugging Face. [Inkling-2-Mini-codex-adapted model card](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted) and [TRL Inkling-2-Mini harness adapter recipe](https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Inkling-2-Mini).
