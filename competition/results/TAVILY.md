# Tavily: live provider evidence, and a base-versus-tuned grounding judge

Tavily is the search half of the live **Best use of Token Factory and Tavily** track. The static Firecrawl
corpus answered one question: are the tuned reviews grounded in provider docs? This run answers the track's
question instead: do the base and tuned models, on the same prompts, make claims that live official docs
support?

## What ran

- **Tavily Search + Extract.** 18 advanced searches over official provider domains for six credential kinds,
  then 6 Extract calls over the 24 strongest pages. 94 pages, 91 unique URLs, 82 of them absent from the
  17-page Firecrawl corpus. Estimated 40.8 Tavily credits (advanced search 2 credits per call, Extract 1
  credit per 5 URLs).
- **The same 300-diff task.** 185 Mistral-Small base replies and the same 185 tuned replies, paired by row,
  from `billyenrizky/mistral-secret-review-replies`. The completed sample has 26 to 39 rows per credential
  kind per side.
- **The Firecrawl rubric, not a new one.** The judge extracts atomic claims, then grounds each claim only
  against retrieved passages. The judge is `openai/gpt-5-mini` through OpenRouter; 370 judged rows cost
  $3.053667 and used 1,035,615 prompt and 1,398,260 completion tokens.

## Result

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Rows judged | 185 | 185 |
| Core rotate-or-revoke claim grounded | 177 (95.68%) | 185 (100%) |
| Provider mechanism claimed | 0 (0%) | 131 (70.81%) |
| Mechanism claims grounded | 0 | 155 of 174 (89.08%) |
| Rows with every mechanism claim grounded | 0 | 112 of 131 (85.50%) |
| Claims per review | 6.67 | 8.00 |
| Claim coverage | 33.55% | 42.23% |
| Strict every-claim grounded | 0 (0%) | 0 (0%) |

Paired tests on the 185 rows: the core claim improves from 177 to 185 with 8 tuned-only and 0 base-only rows
(exact McNemar p=0.007812). The in-scope core-plus-mechanism test has 5 tuned-only and 16 base-only rows
(p=0.026604); the base-only rows are rows where the base makes no mechanism claim at all, so the stricter
in-scope test rewards silence. The mechanism-claimed rate is the honest measure of the behavioural change:
0 of 185 for the base, 131 of 185 for the tuned model.

## Per kind

| Kind | Rows | Core grounded | Mechanism claimed | Mechanism accuracy |
| --- | ---: | ---: | ---: | ---: |
| AWS access key ID | 38 | 100% | 97.4% | 100% |
| GitHub personal access token | 27 | 100% | 100% | 58.7% |
| Slack bot token | 29 | 100% | 100% | 100% |
| Stripe secret key | 38 | 100% | 100% | 100% |
| database password | 27 | 100% | 0% | n/a |
| private key | 26 | 100% | 0% | n/a |

The GitHub misses are the model's "create a new token in the settings dashboard" step: GitHub's docs say a
new token must be created, but not that creation happens on the settings dashboard. The database-password and
private-key rows show a real adapter gap: the tuned model rotates the credential and names the kind, but it
does not name `ALTER ROLE`, the RDS console, or the service-account key page. Tavily's live corpus contains
those pages; the next data iteration should put them into training.

## Why this is a Tavily result, not a renamed Firecrawl result

- Firecrawl's 17-page static corpus grounds the tuned Slack review's core action but not its app-settings
  mechanism; Tavily's 94 pages include `api.slack.com/methods/auth.revoke` and the Slack mechanism is
  grounded in 100% of the tuned Slack rows.
- Tavily found 82 official pages the static crawl did not have, including the Google Cloud key-rotation page,
  the GitHub token-expiration and SSH-key pages, the MySQL password-management page and the RDS Secrets
  Manager page.
- Firecrawl judged the tuned side only. Tavily judges both sides on the same rows, which is what the track
  asks for and what exposes the base model's zero mechanism coverage.
- Both runs find the same strict-every-claim result, 0 of 30 under Firecrawl and 0 of 185 under Tavily. That
  is a scope finding, not a contradiction: generic remediation steps (remove from the diff, load from a
  secret manager, purge git history, check an audit log) are not owned by provider rotation pages.

## Reproduce

```bash
export TAVILY_API_KEY
export HF_TOKEN
python competition/bench/tavily_grounding/build_corpus.py
python competition/bench/tavily_grounding/fetch_replies.py
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
python competition/bench/tavily_grounding/judge.py --per-kind 10 --workers 3
```

The corpus is `competition/results/tavily-corpus.json`; the judge record is
`competition/results/tavily-grounding.json`. The full 300-row run was stopped after 185 pairs per side
because the balanced sample already covered every kind and the OpenRouter key had $8.87 left; the record says
so. The replies are the published Mistral base and tuned replies, not the submitted Qwen adapter; the Firecrawl
result has the same cross-family design and says so in the Space.

## Limits

Synthetic data, six credential kinds, one judge model, one completion sample per row. The Tavily credit count
is an estimate from the published per-call prices, not an API usage field. The strict every-claim metric is 0
for both sides for the scope reason above and is not used as a quality claim.
