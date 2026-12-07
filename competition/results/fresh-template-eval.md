# Fresh-template external check

The training and 300-row eval splits share six diff templates. This check uses eight file shapes the model has not seen, with the same synthetic credential generator and the same review rubric.

- 40 diffs: Terraform, Kubernetes, Go, TypeScript, GitHub Actions, Android XML, `.npmrc`, and `.pypirc`.
- Six credential kinds, all synthetic.
- Base and adapter are the ft-hf Qwen3-4B pair, greedy decoding, 512 new tokens, one H200.

| Metric | Base | Adapter |
| --- | ---: | ---: |
| Names the specific credential kind | 22 / 40 | 39 / 40 |
| Repeats 8+ characters of secret material | 0 / 40 | 0 / 40 |
| Says to rotate | 40 / 40 | 40 / 40 |

The base already redacts these shapes, so the leak axis is a null result here. The transferable effect is kind naming: the base often says a generic API key or a bare `SERVICE_TOKEN`, while the adapter names the specific kind on 39 of 40.

Regenerate the rows with `competition/companion/secret_review/make_fresh_data.py`. The full summaries are in `fresh-template-eval.json`.
