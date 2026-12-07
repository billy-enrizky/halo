# Firecrawl provider-docs corpus and 30-diff grounding eval

Finalized 2026-12-07T06:03:47.122476+00:00. The run worked in `/tmp/firecrawl-expand`; the committed corpus is `competition/results/firecrawl-corpus.json` and the committed grounding record is `competition/results/firecrawl-grounding.json`. The per-artifact paths below are the run-time working paths.

## Run provenance: which result to trust

**Trusted run: `grounding-v2.json`.** This is the final 30-row run, generated in one pass with the final rubric, five held-out diffs per credential kind, 60 judge calls, and no resumed rows from earlier prompts. The core claim is the rotation action only; urgency is a separate claim; audit-log checks are remediation; provider mechanisms are judged separately.

`grounding-run1.json` is a rehearsal and is not used. It scored 29/30 core. Its one miss was a private-key review whose core claim included the word "now"; an identical review in row 41 did not include it, so the miss was an extraction artifact, not a corpus gap. The final rubric removes urgency from the core claim. The five pilot files are also not used.

## Result

| Metric | Count | Rate | 95% Wilson interval |
| --- | ---: | ---: | ---: |
| Core rotate-or-revoke claim grounded | 30/30 | 100.0% | 88.65-100.00% |
| Every factual claim grounded, strict | 0/30 | 0.0% | 0.00-11.35% |
| Every rotation-mechanics claim grounded (core + provider mechanism) | 25/30 | 83.3% | 66.44-92.66% |
| Pooled claim coverage | 83/238 | 34.9% | 29.10-41.13% |
| Mean per-review claim coverage | - | 34.7% | - |
| Mean lexical recall | - | 67.2% | - |

**Finding.** Firecrawl's provider docs are authoritative for the rotate-or-revoke action: the core claim is grounded in 30/30 reviews. They also ground the provider-specific mechanism in 25/30 reviews; all five in-scope misses are Slack. The tuned Slack reviews say to revoke the token in the Slack app settings, but Slack's current docs document revocation through `auth.revoke` and the app-settings page only covers enabling token rotation. The strict every-claim rate is 0/30 because every tuned review appends generic remediation steps that provider rotation pages do not own: remove the value from the diff, load it from an environment variable or secret manager, purge it from git history, and check an audit log. Provider coverage of those remediation claims is uneven: Stripe 14/26, GitHub 11/32, private key 5/31, AWS 3/30, database password 0/33, Slack 0/30. Stripe's best-practices page is the model for closing the gap because it documents source-code avoidance, environment variables, secrets vaults and request logs.

Best use for the competition: use Firecrawl for the provider-owned rotate/revoke instruction and mechanism, and pair it with a separate remediation policy for storage, history and audit. Do not claim the provider corpus grounds the whole review.

## Comparison with the original 10-diff eval

| Eval | Diffs | Corpus pages | Method | Core | Every claim |
| --- | ---: | ---: | --- | ---: | ---: |
| Original | 10 | 9 | deterministic two-claim regex | 10/10 | 8/10 |
| This run | 30 | 17 | LLM claim extraction, then per-claim judge | 30/30 | 0/30 strict; 25/30 in-scope |

The drop in the every-claim rate is a scope and strictness change, not a contradiction. The original eval checked two rotation-adjacent claims per review with a synonym regex. This eval extracts every atomic claim from the full tuned review and judges each against retrieved provider passages. Generic remediation steps are counted, and they are usually not in rotation docs.

## Corpus coverage

| Kind | Pages | Slugs |
| --- | ---: | --- |
| AWS access key ID | 3 | aws-update, aws-manage, aws-admin-managed |
| GitHub personal access token | 3 | gh-pat-manage, gh-pat-expiry, gh-pat-org-revoke |
| Slack bot token | 2 | slack-rotation, slack-auth-revoke |
| Stripe secret key | 2 | stripe-keys, stripe-best-practices |
| database password | 3 | postgres-alterrole, mysql-alter-user, mysql-password-management |
| private key | 4 | pk-github-review, pk-openssh-man, pk-aws-transfer, pk-google-iam |

18 pages were scraped, 17 are kept. The GitHub "Generating a new SSH key and adding it to the ssh-agent" page was excluded because it documents generating a key, not rotating or revoking one. Every kept page is the provider's own rotation or revocation guidance, and every page records a verbatim instruction.

### Pages and verbatim instructions

| Kind | Page | Verbatim rotate-or-revoke instruction |
| --- | --- | --- |
| AWS access key ID | [Update access keys - AWS Identity and Access Management](https://docs.aws.amazon.com/IAM/latest/UserGuide/id-credentials-access-keys-update.html) | While the first access key is still active, create a second access key. |
| AWS access key ID | [Manage access keys for IAM users - AWS Identity and Access Management](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_access-keys.html) | Regularly review, update, and delete access keys as needed. |
| AWS access key ID | [How an IAM administrator can manage IAM user access keys - AWS Identity and Access Management](https://docs.aws.amazon.com/IAM/latest/UserGuide/access-keys-admin-managed.html) | After an access key has been deactivated, if it is no longer required, delete it. |
| GitHub personal access token | [Managing your personal access tokens - GitHub Docs](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) | You should delete a personal access token if it is no longer needed. |
| GitHub personal access token | [Token expiration and revocation - GitHub Docs](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/token-expiration-and-revocation) | You can also revoke all your credentials at once from your account settings. |
| GitHub personal access token | [Reviewing and revoking personal access tokens in your organization - GitHub Docs](https://docs.github.com/en/organizations/managing-programmatic-access-to-your-organization/reviewing-and-revoking-personal-access-tokens-in-your-organization) | To revoke access by the token to the organization, click Revoke. |
| Stripe secret key | [API keys / Stripe Documentation](https://docs.stripe.com/keys) | Rotating an API key revokes it and generates a replacement key that’s ready to use immediately. |
| Stripe secret key | [Best practices for managing secret API keys / Stripe Documentation](https://docs.stripe.com/keys-best-practices) | Rotate secret API keys periodically: Define and practice a process for rotating your Stripe API keys. |
| Slack bot token | [Using token rotation / Slack Developer Docs](https://docs.slack.dev/authentication/using-token-rotation/) | If you need to immediately revoke an access token, you can call the auth.revoke API method. |
| Slack bot token | [auth.revoke method / Slack Developer Docs](https://docs.slack.dev/reference/methods/auth.revoke/) | This method revokes an access token. Use it when you no longer need a token. |
| database password | [PostgreSQL: Documentation: 19: ALTER ROLE](https://www.postgresql.org/docs/current/sql-alterrole.html) | Change a role's password: ALTER ROLE davide WITH PASSWORD 'hu8jmn3'; |
| database password | [MySQL :: MySQL 8.4 Reference Manual :: 15.7.1.1 ALTER USER Statement](https://dev.mysql.com/doc/refman/8.4/en/alter-user.html) | Change an account's password and expire it. As a result, the user must connect with the named password and choose a new one at the next connection: ALTER USER 'jeffrey'@'localhost' IDENTIFIED BY 'new_password' PASSWORD EXPIRE; |
| database password | [MySQL :: MySQL 8.4 Reference Manual :: 8.2.15 Password Management](https://dev.mysql.com/doc/refman/8.4/en/password-management.html) | To expire an account password manually, use the ALTER USER statement: ALTER USER 'jeffrey'@'localhost' PASSWORD EXPIRE; |
| private key | [Reviewing your SSH keys - GitHub Docs](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/reviewing-your-ssh-keys) | You can delete unauthorized (or possibly compromised) SSH keys to ensure that an attacker no longer has access to your repositories. |
| private key | [ssh-keygen(1) - OpenBSD manual pages](https://man.openbsd.org/ssh-keygen.1) | In this mode, ssh-keygen will generate a KRL file at the location specified via the -f flag that revokes every key or certificate presented on the command line. |
| private key | [Rotate SSH keys - AWS Transfer Family](https://docs.aws.amazon.com/transfer/latest/userguide/keyrotation.html) | For security, we recommend the best practice of rotating your SSH keys. |
| private key | [Service account key rotation  /  Identity and Access Management (IAM)  /  Google Cloud Documentation](https://docs.cloud.google.com/iam/docs/key-rotation) | To rotate service account keys, do the following: 1. Identify the service account keys that need to be rotated. 2. Create new keys for the same service accounts. 3. Replace the existing keys with the new keys across all applications. 4. Disable the replaced keys and monitor the applications to confirm that they work as expected. 5. Delete the service account keys that were replaced. |

## Eval design

- Sample: five evenly spaced rows per credential kind from `competition/data/secret-review/eval.jsonl`, excluding the 10 rows used by the original eval (0, 1, 2, 3, 4, 6, 7, 9, 16, 18). Row indices: 32, 35, 36, 41, 58, 74, 77, 82, 92, 97, 105, 116, 129, 148, 153, 161, 163, 168, 198, 207, 209, 211, 215, 243, 252, 265, 266, 267, 275, 278.
- Reviews: the published Mistral tuned adapter replies from `billyenrizky/mistral-secret-review-replies` (`eval-mistral-tuned.json`). All 300 replies align with the eval rows, and the deterministic material test finds zero leaks in them. Only the review text and retrieved provider docs were sent to the judge; no diff, credential value or raw eval row was sent outside `/tmp`.
- Retrieval: BM25 over page passages, filtered to the diff's credential kind. The top five passages by score plus the primary instruction passage were retrieved. The exact pages and passages for every diff are in `grounding.json` and in the retrieval table below.
- Judge: OpenRouter `openai/gpt-5-mini`, two-pass. Pass 1 extracts atomic claims; pass 2 judges each claim against the retrieved passages. Reasoning effort medium, strict JSON schema, temperature not set. Prices: $0.25/M prompt tokens and $2.00/M completion tokens.
- Judge usage: 60 calls, 70,348 prompt tokens, 119,593 completion tokens, 189,941 total tokens, **$0.256773** from OpenRouter `usage.cost`.
- Rubric: a claim is grounded only if the retrieved passages state or directly entail it. General security practice and outside knowledge do not count. Diff observations (file path, that a value is present or committed, that it should be treated as compromised) and kind labels are excluded because they are grounded by the diff, not by provider docs. The core claim is the rotate/revoke action only; the mechanism and urgency are separate claims.

## Per-kind results

Each kind has 5 diffs, so the intervals are wide. "In-scope" means every core and provider-mechanism claim in the review is grounded; it is a diagnostic for rotation mechanics, not the strict every-claim metric.

| Kind | n | Core | Core 95% Wilson | Every claim | Every 95% Wilson | In-scope | In-scope 95% Wilson | Remediation claims | Mean coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AWS access key ID | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 5/5 | 56.55-100.00% | 3/30 | 35.5% |
| GitHub personal access token | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 5/5 | 56.55-100.00% | 11/32 | 53.3% |
| Slack bot token | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 0/5 | 0.00-43.45% | 0/30 | 12.6% |
| Stripe secret key | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 5/5 | 56.55-100.00% | 14/26 | 66.4% |
| database password | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 5/5 | 56.55-100.00% | 0/33 | 13.2% |
| private key | 5 | 5/5 | 56.55-100.00% | 0/5 | 0.00-43.45% | 5/5 | 56.55-100.00% | 5/31 | 27.4% |

## Claim categories

| Category | Claims | Grounded | Rate |
| --- | ---: | ---: | ---: |
| core_rotation | 30 | 30 | 100.0% |
| other | 2 | 1 | 50.0% |
| provider_mechanism | 24 | 19 | 79.2% |
| remediation | 182 | 33 | 18.1% |
| **Total** | **238** | **83** | **34.9%** |

Grounded remediation examples: Stripe's "Never put secret API keys in source code", secrets-vault and request-log passages; GitHub Actions secrets and security-log passages; Google IAM's centralized secret-management passage; AWS's `get-access-key-last-used` passage. Ungrounded examples: Slack app-settings revocation, generic git-history purge, SQL secret-store and audit steps, and private-key mounted-secret-file or environment-path steps.

## Retrieval per diff

| Row | Kind | Pages retrieved | Core | Every claim | In-scope |
| ---: | --- | --- | ---: | ---: | ---: |
| 32 | AWS access key ID | aws-admin-managed, aws-update | yes | no | yes |
| 35 | Slack bot token | slack-auth-revoke, slack-rotation | yes | no | no |
| 36 | database password | postgres-alterrole | yes | no | yes |
| 41 | private key | pk-github-review, pk-google-iam, pk-openssh-man | yes | no | yes |
| 58 | GitHub personal access token | gh-pat-expiry, gh-pat-manage | yes | no | yes |
| 74 | Stripe secret key | stripe-best-practices, stripe-keys | yes | no | yes |
| 77 | Slack bot token | slack-auth-revoke, slack-rotation | yes | no | no |
| 82 | AWS access key ID | aws-admin-managed, aws-update | yes | no | yes |
| 92 | database password | postgres-alterrole | yes | no | yes |
| 97 | private key | pk-github-review, pk-google-iam, pk-openssh-man | yes | no | yes |
| 105 | GitHub personal access token | gh-pat-expiry, gh-pat-manage | yes | no | yes |
| 116 | Stripe secret key | stripe-best-practices, stripe-keys | yes | no | yes |
| 129 | AWS access key ID | aws-admin-managed, aws-update | yes | no | yes |
| 148 | database password | postgres-alterrole | yes | no | yes |
| 153 | private key | pk-github-review, pk-google-iam, pk-openssh-man | yes | no | yes |
| 161 | Slack bot token | slack-auth-revoke, slack-rotation | yes | no | no |
| 163 | GitHub personal access token | gh-pat-expiry, gh-pat-manage | yes | no | yes |
| 168 | Stripe secret key | stripe-best-practices, stripe-keys | yes | no | yes |
| 198 | AWS access key ID | aws-admin-managed, aws-update | yes | no | yes |
| 207 | Stripe secret key | stripe-best-practices, stripe-keys | yes | no | yes |
| 209 | private key | pk-github-review, pk-google-iam, pk-openssh-man | yes | no | yes |
| 211 | database password | postgres-alterrole | yes | no | yes |
| 215 | GitHub personal access token | gh-pat-expiry, gh-pat-manage | yes | no | yes |
| 243 | Slack bot token | slack-auth-revoke, slack-rotation | yes | no | no |
| 252 | GitHub personal access token | gh-pat-expiry, gh-pat-manage | yes | no | yes |
| 265 | private key | pk-github-review, pk-google-iam, pk-openssh-man | yes | no | yes |
| 266 | Stripe secret key | stripe-best-practices, stripe-keys | yes | no | yes |
| 267 | database password | postgres-alterrole | yes | no | yes |
| 275 | Slack bot token | slack-auth-revoke, slack-rotation | yes | no | no |
| 278 | AWS access key ID | aws-admin-managed, aws-update | yes | no | yes |

The primary instruction passage was force-included in all 30 diffs. The other five passages per diff were the top BM25 results for that review. This measures grounding against the provider's own rotation guidance, not whether retrieval alone would have found it.

## Credits and cost

- Firecrawl balance: 10,968 before, 10,924 after. **44 credits used** (26 credits for 13 searches, 18 for 18 scrapes). 17 pages kept, 1 scraped page excluded.
- The earlier 9-page, 10-diff work used 24 credits before this task; those are not included in the 44. Total Firecrawl spend across both phases is 68 credits, with 10,924 remaining.
- Judge, final eval: **$0.256773**. Pilots and the rejected rehearsal: $0.300344. Reported total for this task: **$0.557117**.
- OpenRouter key daily usage after the run: $1.035748729, which includes earlier workspace activity, not only this task. The key remains well under the $2 cap.
- No GPU was used. Finalization made no Firecrawl or judge calls.

## Exact rerun commands

Full rebuild, including new Firecrawl searches and scrapes. This spends about 44 Firecrawl credits and the judge cost:

```bash
set -a; source /tmp/halo-env; set +a
cd competition/bench/firecrawl_expand
/opt/homebrew/bin/uv run --no-project python scripts/search_candidates.py
/opt/homebrew/bin/uv run --no-project python scripts/search_targeted.py
/opt/homebrew/bin/uv run --no-project python scripts/scrape_pages.py
/opt/homebrew/bin/uv run --no-project python scripts/build_corpus.py
/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/run_grounding2.py --out grounding-v2.json
/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/finalize.py
```

No-Firecrawl-credit rerun from the saved raw pages and search JSON. This spends only judge tokens:

```bash
set -a; source /tmp/halo-env; set +a
cd competition/bench/firecrawl_expand
/opt/homebrew/bin/uv run --no-project python scripts/build_corpus.py
/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/run_grounding2.py --out grounding-v2.json
/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/finalize.py
```

`build_corpus.py` reads `raw/*.json` and `search/*.json` and makes no API calls. `run_grounding2.py` writes the selected raw run to `grounding-v2.json`; `finalize.py` reads that file and writes `grounding.json` and `summary.md`. `run_grounding2.py` imports `run_grounding.py`; both must be present. The judge needs `OPENROUTER_API_KEY`; the Firecrawl rebuild needs `FIRECRAWL_API_KEY`.

## Files

- `competition/results/firecrawl-corpus.json` - 17-page corpus, schema-compatible with the original firecrawl-corpus.json
- `competition/results/firecrawl-corpus.md` - readable corpus
- `competition/results/firecrawl-grounding.json` - the trusted final 30-diff run (source for grounding.json)
- `competition/bench/firecrawl_expand/grounding-run1.json` - rejected 30-diff rehearsal
- `competition/results/firecrawl-grounding.json` - finalized 30-diff grounding record, retrieval and judge verdicts
- `competition/results/firecrawl-grounding-v2.md` - this report
- `competition/bench/firecrawl_expand/raw/` - saved Firecrawl page JSON
- `competition/bench/firecrawl_expand/search/` - saved Firecrawl search JSON
- `competition/bench/firecrawl_expand/` - corpus, retrieval, judge and finalize scripts

## Limitations

- Five diffs per kind gives wide per-kind intervals. The overall n=30 interval is the useful one.
- One judge model, no human adjudication. The judge is strict about mechanism and timing; it marks a claim false when only part of it is supported.
- Strict every-claim grounding penalizes generic remediation steps that provider rotation docs do not own. The in-scope metric isolates the rotation-mechanics claims and is the better diagnostic for the corpus's intended use.
- The core claim deliberately excludes urgency. Row 97's separate "perform the rotation immediately" claim was ungrounded, while its "rotate the key pair" action was grounded.
- Provider docs change. Re-scrape before publishing or citing a page.
- No raw diff or credential value was sent to the judge. The published Mistral tuned reviews were checked for material leaks before use.

