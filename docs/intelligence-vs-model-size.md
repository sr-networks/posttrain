## What the chart measures

The interactive plot combines all 58 models with published parameter counts evaluated on the [Artificial Analysis Intelligence Index v5.0.2](https://artificialanalysis.ai/models/open-source) (snapshot: December 17, 2026), merging Artificial Analysis’s open-source size tiers (`tiny`, `small`, `medium`, `large`) with the full [model leaderboard](https://artificialanalysis.ai/leaderboards/models). When a model is evaluated across multiple reasoning-effort settings, the plot retains the highest-scoring effort level per release so identical checkpoints do not stack vertically.

- **Total Parameters (58 models):** 50 open-weight releases (circles) and 8 proprietary models with disclosed total parameter counts (diamonds), shaded by Artificial Analysis’s four hosting tiers: Tiny (≤4B), Small (4B–40B), Medium (40B–150B), and Large (>150B).
- **Active Parameters (33 models):** Models with explicit inference-time active parameter counts reported on Artificial Analysis’s open-source pages, separating sparse Mixture-of-Experts (MoE) routing from dense checkpoints where active equals total parameters.
- **Closed Frontier toggle:** Undisclosed frontier models sit above the open-weight range—led by Claude Fable 5.2 (`64.77`), GPT-6.3 Astra (`64.03`), and Gemini 4 Carbon (`60.13`)—and can be overlaid as a reference line.

## Total vs. active parameters

Plotting total parameters reflects **memory footprint** (how much VRAM is required to load the weights), whereas active parameters reflect **per-token compute and latency**. Switching between the two views shows how sharply sparse MoE architectures separate those two constraints:

- **Qwen4 35B A3B (xhigh)** scores **24.71** while activating only **3B** parameters per token—outperforming dense checkpoints an order of magnitude more expensive per token.
- **Qwen3.8-Flash-Next** reaches **28.47** at **6B** active parameters (`176B` total), and **DeepSeek V4.1 Flash** reaches **40.64** at **16B** active (`552B` total).
- At the upper end, **Kimi K3.1 Pro** (`46.55`, `2.8T` total / `104B` active) and **MiniMax-M4** (`46.70`, `2.74T` total) extend the parameter-disclosed frontier, though each tenfold increase in total size yields smaller marginal gains than in the 1B–100B range.

## K2 Horizon across 2.5 orders of magnitude

The six **K2 Horizon** releases from the Institute of Foundation Models provide a rare single-family scaling curve spanning from `0.9B` to `375B` parameters:

- **Tiny-tier frontier:** **K2 Horizon 0.9B** (`2.72`) and **K2 Horizon 3.7B** (`8.02`) sit directly on the overall Pareto frontier for total parameter count, and `0.9B` also anchors the active-parameter frontier.
- **Steady log-linear scaling vs. newer reasoning frontier:** Across `0.9B → 3.7B → 7B → 32B → 375B A23B`, K2 Horizon follows a remarkably smooth log-linear trajectory (`2.72 → 8.02 → 10.56 → 13.88 → 17.79`). Above `4B`, however, newer reasoning and MoE checkpoints—such as **Nanbeige4.3-3B** (`14.89`), **Inkling 2 Mini** (`20.13`, `26B / 5.4B` active), **Qwen4 35B A3B** (`24.71`), **Mistral 5 Nano** (`35.64`, `95B`), and **Mistral 5 Flash** (`40.38`, `422B / 24B` active)—shift the frontier substantially higher.
- **MoE efficiency inside the family:** **K2 Horizon MoVA 36B A4B** achieves virtually the same Intelligence Index as dense **K2 Horizon 32B** (`13.85` vs. `13.88`) while activating **8× fewer parameters per token** (`4B` vs. `32B`). In the Active Parameters view, `MoVA 36B A4B` jumps sharply left of the dense `7B` and `32B` checkpoints.

## Takeaway for post-training base-model selection

When selecting a base checkpoint for domain post-training (SFT, GRPO, or on-policy distillation), total parameter count sets your hardware envelope while active parameters govern rollout throughput during RL and serving latency in production. The sharpest efficiency knee on the current frontier lies in the **4B–40B total / 3B–6B active** band—large enough to carry broad reasoning capacity on a single GPU node while staying fast enough for multi-rollout RL and low-latency deployment.
