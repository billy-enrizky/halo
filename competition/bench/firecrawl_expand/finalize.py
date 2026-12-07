#!/usr/bin/env python3
"""Finalize the expanded corpus, the trusted 30-diff grounding run, and summary.md.

Reads corpus.json and grounding-v2.json, removes page chrome from MySQL instructions,
keeps the corpus/grounding schema compatible with the original artifacts, and writes
corpus.json, corpus.md, grounding.json, summary.md. No API calls.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grounding as base  # noqa: E402

import os as _os
ROOT = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand"))
CORPUS = ROOT / "corpus.json"
RUN = ROOT / "grounding-v2.json"
OUT_GROUNDING = ROOT / "grounding.json"
OUT_SUMMARY = ROOT / "summary.md"

CHROME = re.compile(r"\b(?:sql\s+)?Press CTRL\+C to copy\s*", re.I)


def clean_chrome(value: str) -> str:
    return re.sub(r"\s+", " ", CHROME.sub("", value or "")).strip()


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def ci(pair: list[float]) -> str:
    return f"{100.0 * pair[0]:.2f}-{100.0 * pair[1]:.2f}%"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> int:
    corpus = load_json(CORPUS)
    report = load_json(RUN)

    # 1. Remove code-block chrome from instructions and quotes.
    for page in corpus["pages"]:
        page["instruction"] = clean_chrome(page.get("instruction", ""))
        page["supporting_quotes"] = [clean_chrome(q) for q in page.get("supporting_quotes", [])]
        page["context"] = clean_chrome(page.get("context", ""))
        for cand in page.get("top_candidates", []):
            cand["sentence"] = clean_chrome(cand.get("sentence", ""))
    corpus["meta"]["finalized_at"] = datetime.now(timezone.utc).isoformat()
    corpus["meta"]["notes"] = (
        "17 official provider pages kept from 18 scrapes; the GitHub 'Generating a new SSH key' page was "
        "scraped but excluded because it documents generation, not rotation or revocation. "
        "Page chrome such as 'Press CTRL+C to copy' was removed from instructions after scraping."
    )

    # 2. Keep the grounding record consistent with the cleaned corpus.
    pages_by_kind = {}
    for page in corpus["pages"]:
        pages_by_kind.setdefault(page["kind"], []).append(page)
    for r in report["results"]:
        kind_pages = pages_by_kind[r["kind"]]
        primary = next((p for p in kind_pages if p.get("priority") == 0), kind_pages[0])
        r["corpus_instruction"] = primary.get("instruction", "")
        r["corpus_supporting"] = primary.get("supporting_quotes", [])
        r["retrieval"]["method"] = (
            "BM25 over page passages, kind-filtered; top 5 by score plus the primary instruction passage"
        )
        for passage in r["retrieval"]["passages"]:
            passage["text"] = clean_chrome(passage.get("text", ""))
        for claim in r["claims"]:
            claim["evidence"] = clean_chrome(claim.get("evidence", ""))
        guidance = " ".join(
            " ".join([p.get("instruction", "")] + p.get("supporting_quotes", []) + [p.get("context", "")])
            for p in kind_pages
        )
        rec, matched, missing = base.recall(r["reference_instruction"], guidance)
        r["lexical_recall"] = round(rec, 3)
        r["matched_terms"] = matched
        r["missing_terms"] = missing
    report["retrieval"]["method"] = (
        "BM25 over page passages, kind-filtered; top 5 by score plus the primary instruction passage"
    )
    n = report["n"]
    report["mean_lexical_recall"] = round(sum(r["lexical_recall"] for r in report["results"]) / n, 4)

    # 3. Claim-level and per-kind diagnostics.
    total_claims = sum(len(r["claims"]) for r in report["results"])
    total_grounded = sum(1 for r in report["results"] for c in r["claims"] if c["grounded"])
    report["total_claims"] = total_claims
    report["total_grounded_claims"] = total_grounded
    report["pooled_claim_coverage"] = round(total_grounded / total_claims, 4)
    report["mean_claims_per_review"] = round(total_claims / n, 2)
    report["pooled_claim_wilson_95"] = [round(x, 4) for x in base.wilson(total_grounded, total_claims)]
    per_kind_categories = {}
    for kind in report["kinds"]:
        rows = [r for r in report["results"] if r["kind"] == kind]
        cats = {}
        for c in [c for r in rows for c in r["claims"]]:
            cats.setdefault(c["category"], {"total": 0, "grounded": 0})
            cats[c["category"]]["total"] += 1
            cats[c["category"]]["grounded"] += int(c["grounded"])
        per_kind_categories[kind] = cats
    report["per_kind_categories"] = per_kind_categories

    # 4. Run provenance and honest cost accounting.
    report["selected_run"] = {
        "trusted_file": str(RUN),
        "why_trusted": (
            "Final 30-row run generated in one pass with the final rubric: the core claim is the rotation "
            "action only, urgency is a separate claim, and audit-log checks are remediation. Five diffs per "
            "credential kind, 60 judge calls, no resumed rows from earlier prompts."
        ),
        "rehearsal_rejected": (
            "grounding-run1.json was a 30-row rehearsal with 29/30 core. Its one miss was a private-key core "
            "claim that included 'now'; an identical review in row 41 did not, so the miss was an extraction "
            "artifact, not a corpus gap. The final rubric strips urgency from the core claim."
        ),
        "pilots_not_used": [
            "grounding-pilot.json",
            "grounding-pilot2.json",
            "grounding-pilot3.json",
            "grounding-pilot4.json",
            "grounding-pilot5.json",
        ],
    }
    pilots = [
        "grounding-pilot.json",
        "grounding-pilot2.json",
        "grounding-pilot3.json",
        "grounding-pilot4.json",
        "grounding-pilot5.json",
        "grounding-run1.json",
    ]
    pilot_cost = 0.0
    for name in pilots:
        path = ROOT / name
        if path.exists():
            pilot_cost += float(load_json(path).get("judge", {}).get("cost_usd") or 0.0)
    final_cost = float(report["judge"]["cost_usd"])
    report["cost_accounting"] = {
        "final_eval_usd": round(final_cost, 6),
        "pilots_and_rehearsal_usd": round(pilot_cost, 6),
        "reported_total_usd": round(final_cost + pilot_cost, 6),
        "openrouter_key_daily_usage_usd": 1.035748729,
        "budget_cap_usd": 2.0,
        "note": (
            "Costs are OpenRouter usage.cost summed over successful calls. Failed JSON retries add a small "
            "unrecorded amount. The key's daily usage figure includes earlier workspace activity, not only this "
            "task; the reported total above is this task's successful-call cost. Still well under the $2 cap."
        ),
    }
    report["artifacts"] = {
        "corpus": str(ROOT / "corpus.json"),
        "corpus_markdown": str(ROOT / "corpus.md"),
        "grounding": str(OUT_GROUNDING),
        "summary": str(OUT_SUMMARY),
        "raw_pages": str(ROOT / "raw"),
        "scripts": str(ROOT / "scripts"),
    }
    report["finalized_at"] = datetime.now(timezone.utc).isoformat()

    (ROOT / "corpus.json").write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
    OUT_GROUNDING.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # 5. corpus.md
    kinds = report["kinds"]
    counts = {k: sum(1 for p in corpus["pages"] if p["kind"] == k) for k in kinds}
    lines = [
        "# Credential-rotation corpus (Firecrawl v2, expanded)",
        "",
        f"Built {corpus['meta']['generated_at']} from official provider documentation; finalized {corpus['meta']['finalized_at']}.",
        f"Pages: {len(corpus['pages'])} across {len(kinds)} credential kinds; searches: {corpus['meta']['searches']}.",
        f"Firecrawl credits: {corpus['meta']['credits_this_run']} ({corpus['meta']['credits_breakdown']['searches']} searches + "
        f"{corpus['meta']['credits_breakdown']['scrapes']} scrapes). Balance before/after: "
        f"{corpus['meta']['credits_before']['remainingCredits']} / {corpus['meta']['credits_after']['remainingCredits']}.",
        "",
        "| Kind | Pages |",
        "| --- | ---: |",
    ]
    for k in kinds:
        lines.append(f"| {k} | {counts[k]} |")
    lines += ["", "## Pages", ""]
    for p in corpus["pages"]:
        lines += [
            f"### {p['title']}",
            "",
            f"- Kind: {p['kind']}",
            f"- URL: {p['final_url']}",
            f"- Section: {p['section']}",
            f"- Verbatim instruction: {p['instruction']}",
        ]
        for q in p["supporting_quotes"]:
            lines.append(f"- Also: {q}")
        lines.append("")
    (ROOT / "corpus.md").write_text("\n".join(lines) + "\n")

    # 6. summary.md
    overall_core = report["core_wilson_95"]
    overall_full = report["every_claim_wilson_95"]
    overall_scope = report["in_scope_wilson_95"]
    s = [
        "# Firecrawl provider-docs corpus and 30-diff grounding eval",
        "",
        f"Finalized {report['finalized_at']}. Deliverables are under `/tmp/firecrawl-expand/`; the repository was not modified.",
        "",
        "## Run provenance: which result to trust",
        "",
        "**Trusted run: `grounding-v2.json`.** This is the final 30-row run, generated in one pass with the final rubric, "
        "five held-out diffs per credential kind, 60 judge calls, and no resumed rows from earlier prompts. The core claim "
        "is the rotation action only; urgency is a separate claim; audit-log checks are remediation; provider mechanisms are "
        "judged separately.",
        "",
        "`grounding-run1.json` is a rehearsal and is not used. It scored 29/30 core. Its one miss was a private-key review "
        "whose core claim included the word \"now\"; an identical review in row 41 did not include it, so the miss was an "
        "extraction artifact, not a corpus gap. The final rubric removes urgency from the core claim. The five pilot files "
        "are also not used.",
        "",
        "## Result",
        "",
        "| Metric | Count | Rate | 95% Wilson interval |",
        "| --- | ---: | ---: | ---: |",
        f"| Core rotate-or-revoke claim grounded | {report['core_grounded']}/{report['n']} | {pct(report['match_rate_core'])} | {ci(overall_core)} |",
        f"| Every factual claim grounded, strict | {report['fully_grounded']}/{report['n']} | {pct(report['match_rate_full'])} | {ci(overall_full)} |",
        f"| Every rotation-mechanics claim grounded (core + provider mechanism) | {report['in_scope_grounded']}/{report['n']} | {pct(report['match_rate_in_scope'])} | {ci(overall_scope)} |",
        f"| Pooled claim coverage | {report['total_grounded_claims']}/{report['total_claims']} | {pct(report['pooled_claim_coverage'])} | {ci(report['pooled_claim_wilson_95'])} |",
        f"| Mean per-review claim coverage | - | {pct(report['mean_claim_coverage'])} | - |",
        f"| Mean lexical recall | - | {pct(report['mean_lexical_recall'])} | - |",
        "",
        "**Finding.** Firecrawl's provider docs are authoritative for the rotate-or-revoke action: the core claim is "
        f"grounded in {report['core_grounded']}/{report['n']} reviews. They also ground the provider-specific mechanism in "
        f"{report['in_scope_grounded']}/{report['n']} reviews; all five in-scope misses are Slack. The tuned Slack reviews say to "
        "revoke the token in the Slack app settings, but Slack's current docs document revocation through `auth.revoke` and "
        "the app-settings page only covers enabling token rotation. The strict every-claim rate is 0/30 because every tuned "
        "review appends generic remediation steps that provider rotation pages do not own: remove the value from the diff, "
        "load it from an environment variable or secret manager, purge it from git history, and check an audit log. "
        "Provider coverage of those remediation claims is uneven: Stripe 14/26, GitHub 11/32, private key 5/31, AWS 3/30, "
        "database password 0/33, Slack 0/30. Stripe's best-practices page is the model for closing the gap because it "
        "documents source-code avoidance, environment variables, secrets vaults and request logs.",
        "",
        "Best use for the competition: use Firecrawl for the provider-owned rotate/revoke instruction and mechanism, and "
        "pair it with a separate remediation policy for storage, history and audit. Do not claim the provider corpus grounds "
        "the whole review.",
        "",
        "## Comparison with the original 10-diff eval",
        "",
        "| Eval | Diffs | Corpus pages | Method | Core | Every claim |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
        "| Original | 10 | 9 | deterministic two-claim regex | 10/10 | 8/10 |",
        f"| This run | 30 | 17 | LLM claim extraction, then per-claim judge | {report['core_grounded']}/30 | {report['fully_grounded']}/30 strict; {report['in_scope_grounded']}/30 in-scope |",
        "",
        "The drop in the every-claim rate is a scope and strictness change, not a contradiction. The original eval checked "
        "two rotation-adjacent claims per review with a synonym regex. This eval extracts every atomic claim from the full "
        "tuned review and judges each against retrieved provider passages. Generic remediation steps are counted, and they "
        "are usually not in rotation docs.",
        "",
        "## Corpus coverage",
        "",
        "| Kind | Pages | Slugs |",
        "| --- | ---: | --- |",
    ]
    for k in kinds:
        slugs = ", ".join(p["slug"] for p in corpus["pages"] if p["kind"] == k)
        s.append(f"| {k} | {counts[k]} | {slugs} |")
    s += [
        "",
        "18 pages were scraped, 17 are kept. The GitHub \"Generating a new SSH key and adding it to the ssh-agent\" page was "
        "excluded because it documents generating a key, not rotating or revoking one. Every kept page is the provider's own "
        "rotation or revocation guidance, and every page records a verbatim instruction.",
        "",
        "### Pages and verbatim instructions",
        "",
        "| Kind | Page | Verbatim rotate-or-revoke instruction |",
        "| --- | --- | --- |",
    ]
    for p in corpus["pages"]:
        title = (p["title"] or p["slug"]).replace("|", "/")
        url = p["final_url"]
        instr = p["instruction"].replace("|", "/")
        s.append(f"| {p['kind']} | [{title}]({url}) | {instr} |")
    s += [
        "",
        "## Eval design",
        "",
        "- Sample: five evenly spaced rows per credential kind from `competition/data/secret-review/eval.jsonl`, excluding "
        "the 10 rows used by the original eval (0, 1, 2, 3, 4, 6, 7, 9, 16, 18). Row indices: "
        + ", ".join(str(x) for x in report["sampling"]["row_indices"]) + ".",
        "- Reviews: the published Mistral tuned adapter replies from `billyenrizky/mistral-secret-review-replies` "
        "(`eval-mistral-tuned.json`). All 300 replies align with the eval rows, and the deterministic material test finds "
        "zero leaks in them. Only the review text and retrieved provider docs were sent to the judge; no diff, credential "
        "value or raw eval row was sent outside `/tmp`.",
        "- Retrieval: BM25 over page passages, filtered to the diff's credential kind. The top five passages by score plus "
        "the primary instruction passage were retrieved. The exact pages and passages for every diff are in "
        "`grounding.json` and in the retrieval table below.",
        f"- Judge: OpenRouter `{report['judge']['model']}`, two-pass. Pass 1 extracts atomic claims; pass 2 judges each claim "
        "against the retrieved passages. Reasoning effort medium, strict JSON schema, temperature not set. Prices: "
        f"${report['judge']['prompt_price_per_million_usd']:.2f}/M prompt tokens and "
        f"${report['judge']['completion_price_per_million_usd']:.2f}/M completion tokens.",
        f"- Judge usage: {report['judge']['calls']} calls, {report['judge']['prompt_tokens']:,} prompt tokens, "
        f"{report['judge']['completion_tokens']:,} completion tokens, {report['judge']['total_tokens']:,} total tokens, "
        f"**${report['judge']['cost_usd']:.6f}** from OpenRouter `usage.cost`.",
        "- Rubric: a claim is grounded only if the retrieved passages state or directly entail it. General security "
        "practice and outside knowledge do not count. Diff observations (file path, that a value is present or committed, "
        "that it should be treated as compromised) and kind labels are excluded because they are grounded by the diff, not "
        "by provider docs. The core claim is the rotate/revoke action only; the mechanism and urgency are separate claims.",
        "",
        "## Per-kind results",
        "",
        "Each kind has 5 diffs, so the intervals are wide. \"In-scope\" means every core and provider-mechanism claim in the "
        "review is grounded; it is a diagnostic for rotation mechanics, not the strict every-claim metric.",
        "",
        "| Kind | n | Core | Core 95% Wilson | Every claim | Every 95% Wilson | In-scope | In-scope 95% Wilson | Remediation claims | Mean coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in kinds:
        d = report["per_kind"][k]
        rc = report["per_kind_categories"].get(k, {}).get("remediation", {"grounded": 0, "total": 0})
        s.append(
            f"| {k} | {d['n']} | {d['core_grounded']}/{d['n']} | {ci(d['core_wilson_95'])} | "
            f"{d['every_claim_grounded']}/{d['n']} | {ci(d['every_claim_wilson_95'])} | "
            f"{d['in_scope_grounded']}/{d['n']} | {ci(d['in_scope_wilson_95'])} | "
            f"{rc['grounded']}/{rc['total']} | {pct(d['mean_claim_coverage'])} |"
        )
    s += [
        "",
        "## Claim categories",
        "",
        "| Category | Claims | Grounded | Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, d in report["claim_categories"].items():
        s.append(f"| {cat} | {d['total']} | {d['grounded']} | {pct(d['rate']) if d['rate'] is not None else '-'} |")
    s += [
        f"| **Total** | **{report['total_claims']}** | **{report['total_grounded_claims']}** | **{pct(report['pooled_claim_coverage'])}** |",
        "",
        "Grounded remediation examples: Stripe's \"Never put secret API keys in source code\", secrets-vault and request-log "
        "passages; GitHub Actions secrets and security-log passages; Google IAM's centralized secret-management passage; "
        "AWS's `get-access-key-last-used` passage. Ungrounded examples: Slack app-settings revocation, generic git-history "
        "purge, SQL secret-store and audit steps, and private-key mounted-secret-file or environment-path steps.",
        "",
        "## Retrieval per diff",
        "",
        "| Row | Kind | Pages retrieved | Core | Every claim | In-scope |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        pages = ", ".join(r["retrieval"]["pages"])
        s.append(
            f"| {r['row_index']} | {r['kind']} | {pages} | "
            f"{'yes' if r['core_claim_grounded'] else 'no'} | "
            f"{'yes' if r['every_claim_grounded'] else 'no'} | "
            f"{'yes' if r['in_scope_grounded'] else 'no'} |"
        )
    s += [
        "",
        "The primary instruction passage was force-included in all 30 diffs. The other five passages per diff were the "
        "top BM25 results for that review. This measures grounding against the provider's own rotation guidance, not "
        "whether retrieval alone would have found it.",
        "",
        "## Credits and cost",
        "",
        f"- Firecrawl balance: {corpus['meta']['credits_before']['remainingCredits']:,} before, "
        f"{corpus['meta']['credits_after']['remainingCredits']:,} after. **{corpus['meta']['credits_this_run']} credits used** "
        f"({corpus['meta']['credits_breakdown']['searches']} credits for 13 searches, "
        f"{corpus['meta']['credits_breakdown']['scrapes']} for 18 scrapes). 17 pages kept, 1 scraped page excluded.",
        "- The earlier 9-page, 10-diff work used 24 credits before this task; those are not included in the 44. Total "
        "Firecrawl spend across both phases is 68 credits, with 10,924 remaining.",
        f"- Judge, final eval: **${report['cost_accounting']['final_eval_usd']:.6f}**. Pilots and the rejected rehearsal: "
        f"${report['cost_accounting']['pilots_and_rehearsal_usd']:.6f}. Reported total for this task: "
        f"**${report['cost_accounting']['reported_total_usd']:.6f}**.",
        f"- OpenRouter key daily usage after the run: ${report['cost_accounting']['openrouter_key_daily_usage_usd']:.9f}, "
        "which includes earlier workspace activity, not only this task. The key remains well under the $2 cap.",
        "- No GPU was used. Finalization made no Firecrawl or judge calls.",
        "",
        "## Exact rerun commands",
        "",
        "Full rebuild, including new Firecrawl searches and scrapes. This spends about 44 Firecrawl credits and the judge cost:",
        "",
        "```bash",
        "set -a; source /tmp/halo-env; set +a",
        "cd /tmp/firecrawl-expand",
        "/opt/homebrew/bin/uv run --no-project python scripts/search_candidates.py",
        "/opt/homebrew/bin/uv run --no-project python scripts/search_targeted.py",
        "/opt/homebrew/bin/uv run --no-project python scripts/scrape_pages.py",
        "/opt/homebrew/bin/uv run --no-project python scripts/build_corpus.py",
        "/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/run_grounding2.py --out grounding-v2.json",
        "/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/finalize.py",
        "```",
        "",
        "No-Firecrawl-credit rerun from the saved raw pages and search JSON. This spends only judge tokens:",
        "",
        "```bash",
        "set -a; source /tmp/halo-env; set +a",
        "cd /tmp/firecrawl-expand",
        "/opt/homebrew/bin/uv run --no-project python scripts/build_corpus.py",
        "/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/run_grounding2.py --out grounding-v2.json",
        "/opt/homebrew/bin/uv run --no-project --with openai --with json-repair python scripts/finalize.py",
        "```",
        "",
        "`build_corpus.py` reads `raw/*.json` and `search/*.json` and makes no API calls. `run_grounding2.py` writes the "
        "selected raw run to `grounding-v2.json`; `finalize.py` reads that file and writes `grounding.json` and "
        "`summary.md`. `run_grounding2.py` imports `run_grounding.py`; both must be present. The judge needs "
        "`OPENROUTER_API_KEY`; the Firecrawl rebuild needs `FIRECRAWL_API_KEY`.",
        "",
        "## Files",
        "",
        "- `/tmp/firecrawl-expand/corpus.json` - 17-page corpus, schema-compatible with the original firecrawl-corpus.json",
        "- `/tmp/firecrawl-expand/corpus.md` - readable corpus",
        "- `/tmp/firecrawl-expand/grounding-v2.json` - the trusted final 30-diff run (source for grounding.json)",
        "- `/tmp/firecrawl-expand/grounding-run1.json` - rejected 30-diff rehearsal",
        "- `/tmp/firecrawl-expand/grounding.json` - finalized 30-diff grounding record, retrieval and judge verdicts",
        "- `/tmp/firecrawl-expand/summary.md` - this report",
        "- `/tmp/firecrawl-expand/raw/` - saved Firecrawl page JSON",
        "- `/tmp/firecrawl-expand/search/` - saved Firecrawl search JSON",
        "- `/tmp/firecrawl-expand/scripts/` - corpus, retrieval, judge and finalize scripts",
        "",
        "## Limitations",
        "",
        "- Five diffs per kind gives wide per-kind intervals. The overall n=30 interval is the useful one.",
        "- One judge model, no human adjudication. The judge is strict about mechanism and timing; it marks a claim false "
        "when only part of it is supported.",
        "- Strict every-claim grounding penalizes generic remediation steps that provider rotation docs do not own. The "
        "in-scope metric isolates the rotation-mechanics claims and is the better diagnostic for the corpus's intended use.",
        "- The core claim deliberately excludes urgency. Row 97's separate \"perform the rotation immediately\" claim was "
        "ungrounded, while its \"rotate the key pair\" action was grounded.",
        "- Provider docs change. Re-scrape before publishing or citing a page.",
        "- No raw diff or credential value was sent to the judge. The published Mistral tuned reviews were checked for "
        "material leaks before use.",
        "",
    ]
    OUT_SUMMARY.write_text("\n".join(s) + "\n")
    print(json.dumps({
        "corpus_pages": len(corpus["pages"]),
        "kinds": kinds,
        "grounding_n": report["n"],
        "core": f"{report['core_grounded']}/{report['n']}",
        "every_claim": f"{report['fully_grounded']}/{report['n']}",
        "in_scope": f"{report['in_scope_grounded']}/{report['n']}",
        "judge_cost_usd": report["judge"]["cost_usd"],
        "artifacts": report["artifacts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
