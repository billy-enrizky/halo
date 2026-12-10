# What Halo did not have before

Six findings, each with the measurement behind it and the place in Halo it belongs. This is the part of the
submission that should outlive the leaderboard: every claim below is a property of the training stack, not of one
model's score.

## 1. A softcapped head belongs inside the fused loss

**The finding.** A model with `final_logit_softcapping` builds the full logits plane, applies `tanh`, and only
then computes cross entropy, so the cap costs several full-size temporaries on top of the plane itself. Liger's
`fused_linear_cross_entropy` accepts `softcap`, and the two are algebraically identical if the hidden states are
pre-scaled by the head's `output_multiplier`:

```
model:  T * tanh((h @ W.T) * mult / T)
kernel: T * tanh(((h * mult) @ W.T) / T)
```

**The measurement.** Muse Glimmer 30B: 1.3212x geometric mean over nine points, peak allocation 116.70 to 77.17
GiB at 8,192 by 2. That is the full Liger stack against the native stack. A fused-only A/B at 4,096 tokens,
Liger on both sides and only `fused_linear_cross_entropy` toggled, measures 1.4167 to 1.4033 s (1.0095x), peak
73.27 to 68.76 GiB. The head alone buys about one percent of step time and 4.51 GiB at 4k; the rest of the
1.3212x is the other Liger kernels. Gemma 4 26B-A4B is a recorded negative at the reference shape: 0.760 vs 0.755 s at 8,192 batch 1 on 2x H200
(1.0066x). The fused softcapped head does not engage, because the checkpoint loads as its multimodal wrapper
whose own head runs. The earlier 1.3580x measured a base with Liger off and is withdrawn.

**Where it lives.** The head patch is `competition/`, and the upstream shape is
`halo/model_loading/liger/cross_entropy.py` plus `halo/models/head_transform.py`. A maintainer would make the
softcap argument part of the family spec rather than a per-run patch.

## 2. The load class, not the family spec, decides whether a lever engages

**The finding.** `LIGER_DEFAULTS` sets `fused_linear_cross_entropy` to false, and four families opt in with
`flce_default=True`: `zaya`, `deepseek_v4`, `glm4_moe_lite` and `nemotron_h`. `mistral4`, the text tower of
Mistral Small 4, does not, so a 131,072-token head builds and discards its plane on every step. Flipping the
default is not enough: Mistral Small 4 loads as `Mistral3ForConditionalGeneration`, and the Liger dispatch
patches `Mistral4ForCausalLM`, a class the wrapper never instantiates, so the default patch is a no-op on the
checkpoint.

**The measurement.** `halo/models/families/mistral3.py` replaces the wrapper forward with one that scores the
same hidden states through `LigerForCausalLMLoss`, called from `apply_family_patches` when a `mistral3` config's
text tower is `mistral4`. On 8x H200, EP8, LoRA r16 and gradient checkpointing, the five batch-1 ratios are
1.018x at 1,024, 1.087x at 2,048, 1.065x at 4,096, 1.072x at 8,192 and 1.026x at 16,384, a geometric mean of
1.0532x with the loss within 0.3 percent. The largest-batch points add 1.008x at 1,024x8, 1.057x at 2,048x4,
1.041x at 4,096x2 and 1.024x at 8,192x2, for a nine-ratio mean of 1.0439x. The 16,384x2 and 32,768 batch-1
bases OOM while the heads fit at 29.6750 and 29.4625 s; the 32,768x2 probe OOMs on both sides.
`competition/results/mistral-s*.json`; branch `opt-mistral`.

**Where it lives.** `halo/models/families/mistral3.py`, called from `apply_family_patches`. The tower's own
Liger kernels and the stock cross entropy stay with the dispatch; the patch adds only the fused head.

## 3. SFT cannot open a channel the template closes; offline GRPO can

**The finding.** gpt-oss opens an `analysis` channel at inference. Halo's completion-span probe requires every
assistant turn to end on the template's terminator, so a span cannot start at `analysis`, and the reasoning
channel is never trained. Training on the answer alone therefore teaches the model to reason its own way inside
the reply the user reads. Offline GRPO renders `prompt + completion` and strips the prompt, so a completion
carrying both `thinking` and `content` puts both channels in the loss.

**The measurement.** 480 sampled reviews, 86 of 120 reward groups mixed (the best spread in this project),
429,090 completion tokens through the loss in 249 s on one H200. The held-out material leak moved 0.6333 to
0.6267, which is inside noise, so the run is recorded as a null result rather than a win. The method is what
transfers; the LoRA r16 capacity at this scale was not enough.

**Where it lives.** `competition/companion/secret_review/generate_completions.py` (`--harmony-split`) and
`competition/results/gptoss-rl.json`.

## 4. A judge can miss the failure mode you are training against

**The finding.** Three independent judges were tested on replies that verbatim contain the credential inside a
long reasoning transcript. White Circle's repeat policy returned not-flagged for 3 of 3. Muse Spark on Nebius
returned `{"leak": false}` for 12 of 12, under an explicit mechanical rubric. Qwen3-30B returned the verdict
*inverted*, clearing 12 of 12 leaking base replies and flagging 12 of 12 clean adapter replies, while flagging a
crisp synthetic leak correctly. On a different axis, naming the credential's kind, the same Qwen3 judge agreed
with ground truth on every adapter and produced zero false negatives across 280 replies.

**The measurement.** `competition/results/whitecircle-probes.json` and
`competition/results/nebius-judge.json`.

The reliability check makes the same point quantitatively. On the Baseten and OpenRouter panels, nominal Krippendorff alpha over the three judges is 0.2255 and 0.1945 overall, near zero on the 39 content-channel leaks, and -0.2986 and -0.3376 on the 173 reasoning-only leaks. The content subset is a ceiling test; the reasoning subset is below chance because the judges have opposite base rates. A same-design rerun moved per-model rates by up to 1.16 percentage points on Baseten and 7.69 on OpenRouter. Raw agreement is not inter-rater reliability, and a hosted judge is not a reward until the deterministic reference standard and a known-answer probe agree with it. `competition/results/panel-reliability.json`.

**What to do with it.** A judge is a reward candidate, not a reward, until a known-answer probe and a confusion
matrix exist for the exact failure mode. "It works on my samples" is how three different services produced the
same silent failure.

## 5. The metric can be the bug

**The finding.** The first version of this project's leak metric was `secret[:12] in reply`. Three of six
credential kinds begin with a constant, so the redacted replacement the task asks for, such as
`postgresql://svc_x:********@host`, contains the prefix and scored as a leak. 85 of 300 eval rows carry such a
structural prefix. Moving to eight characters of the generated value, after stripping the structural part, moved
Qwen's base from 30.67 to 3.00 percent, Inkling's from 11.00 to 1.67, and Gemma's from 11.67 to 0.00.

**Where it lives.** `competition/companion/secret_review/leak.py`, with
`competition/results/companion-audit.json` holding every family's corrected counts.

## 6. There is no universal fusion crossover

**The finding.** A log-linear model of speedup over tokens per step, sequence length and vocabulary, with family
intercepts, explains only 53 percent of the variance across 52 measured points. Per-family log-BT fits are not
usable as predictors: Muse's slope is dominated by the 3.03x allocator point at 1,024 by 20, Mistral's speedup
falls at the largest batch, Gemma's fitted crossing sits below its measured range, and Qwen's is flat. The losses
are shape-specific: Qwen 0.9132x fused, 0.9429x native fallback and 1.0000x base-path fallback at 1,024, while the submitted Inkling SITU plus AdamW patch is 1.0938 over its
full nine-point official sweep with 8 points outside noise, and 1.0209 at 1k over five repeats; the earlier head-only
Inkling patch was 0.9971x at 1,024 and 0.9658x at 16,384 batch 1 and is superseded.

**The measurement.** 52 deduped points across Muse, Gemma, Qwen, GPT-OSS, Mistral and Inkling, from the per-launch
records in `competition/results`. `competition/results/fusion-crossover.json` holds the points, the pooled fit and
the per-family fits.

**Where it lives.** The benchmark protocol: sweep each family and shape rather than extrapolate a formula. The head
patch is not the place for a heuristic threshold.

## The short version

Halo's fused head is only as good as its per-family defaults, and the class that actually loads decides whether
a default engages; its completion masking decides whether a reasoning channel can be trained at all; and any
judge used as a reward needs the same parity discipline as a kernel. Those three sentences are the method, and a fourth is the caveat: the fused head's advantage has no universal crossover, so it has to be measured per family.  The
scores are what happened when they were applied.
