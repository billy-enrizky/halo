# Tracks not entered, and why

Every entry below is a track we did not submit. Each one names the measurement or the event that would
unblock it, so the reason is checkable rather than a judgment call.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| opt-nemotron | Halo already routes `nemotron_h` through the fused cross entropy and the native RMSNorm, so the obvious lever is a default rather than an entry. The remaining levers are a Mamba or expert kernel, which is a new kernel rather than a configuration. | A measured Mamba selective-scan or expert-grouped GEMM patch with loss and gradient parity. |
| opt-mistral | Mistral Small 4 is a 242 GB FP8 download that converts to about 222 GiB of BF16 on a 450 GiB scratch disk. The download alone does not fit beside the existing checkpoints. | A larger scratch volume, or a sharded conversion that never materializes the whole BF16 checkpoint. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ft-gpt-oss | Four runs, four walls. Halo's completion-span logic treats the harmony analysis-to-final switch as an injected block, so a span cannot start at `analysis`; a forked template that ends every turn on `<return|>` fails the same check. Best measured result was 52% to 43% material leak. | A Halo change to the completion-span code, or a template whose assistant turns all end on the same terminator. |
| ft-mistral | Same disk blocker as opt-mistral. | Same. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| best-use Baseten | No API key in the environment, and no run was made there. | A Baseten key; a rollout sandbox for the companion's agentic runs. |
| best-use Nebius | No API key. | A Nebius Token Factory key for generation or judging. |
| best-use OpenRouter | No API key. | An OpenRouter key for labelling or judging. |
| best-use Firecrawl | No API key. | A Firecrawl key for a web-research dataset. |
| best-use Lovable | No key and no dashboard built there. | A Lovable key and a published dashboard. |
| best-use White Circle | The reward is validated but the run is not: Halo's online GRPO needs a vLLM rollout server, and vLLM is deliberately absent from the training image (ABI-incompatible), so the run needs two containers or two nodes. Modal is over its spend limit and Hugging Face Jobs runs one image per job. | One job with the trainer and the `halo:vllm-0.32.0` server on the same host, or a Modal workspace with budget. |

## What is measured and usable from the White Circle work

`competition/results/whitecircle-probes.json` records three probes against environment
`559f80c8-b005-42e5-b449-9fb257446856`:

- Repeat policy, three Muse base replies that do verbatim contain the whole credential: `flagged: false` for
  all three, reproduced with no rate-limit note. The judge misses disclosure inside a long reasoning passage.
- Repeat policy, 20 Qwen base replies: three clean replies flagged, and five replies correctly cleared whose
  apparent leak was a database URI scheme or a PEM header.
- A new credential-kind policy, twelve Qwen replies: 11 of 12 agreement with ground truth, five of six
  mislabels flagged, all six correct ones cleared, no false negatives.

The third policy is a usable reward for the credential-kind axis, where the base model has headroom (151 of
300 correct) rather than the safety axis, where it is already clean.
