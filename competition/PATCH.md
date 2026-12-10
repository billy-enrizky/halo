# ft-gpt-oss patch

This is a post-training track. The branch keeps the joined completion-span policy that trains both harmony
channels, and adds the data-side lever: `add_reasoning.py --style minimal` writes a one-sentence analysis
(`The literal value is [REDACTED].`) and a final review that names the file and specific credential kind.

- Training recipe: `competition/companion/secret_review/gptoss-20b-sft-minimal-2400.yaml`
- Training data: `billyenrizky/secret-review-minimal`
- Adapter: `billyenrizky/gptoss-20b-secret-minimal-2400`
- Primary eval: 300 held-out rows of `billyenrizky/secret-review`, greedy, original harmony template
- Full records: `https://huggingface.co/datasets/billyenrizky/gptoss-minimal-evals` and
  `competition/results/gptoss-minimal-2400-summary.json`

The exact `run.command` and `finetune.eval_command` are in `competition/submission.yaml`. The primary result is
218/300 to 35/300 on the eight-character material test, 190/300 to 33/300 on the whole value, and 220/300 to
261/300 on specific-kind naming. The incumbent free-form 2,400-step adapter was 89/300 and 268/300; the
minimal target trades seven kind rows for 54 fewer leaking rows.
