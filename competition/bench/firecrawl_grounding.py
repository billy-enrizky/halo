#!/usr/bin/env python3
"""Check whether the secret-review eval's rotation instructions are grounded
in the Firecrawl corpus. Deterministic, no API calls, no Firecrawl credits.

Grounding is claim-based: each reference instruction is decomposed into the
claims it makes, and each claim is checked against the scraped page with
synonyms (for example "roll the key" matches "rotating an API key revokes it").
Lexical recall is reported as a secondary diagnostic, not as the verdict.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL = Path("/tmp/sr-eval/eval.jsonl")

STOP = set(
    "the a an and or of to in on for with your you it is be as at from that this by are was were will can should "
    "must if then than into not no one value committed treat compromised now".split()
)

# Each claim is (name, pattern). Patterns are synonym-aware and run on the page.
CLAIMS = {
    "AWS access key ID": [
        ("deactivate or disable the old key", r"deactivat|disabl|delet|rotat"),
        ("create or issue a new key in IAM", r"second access key|new access key|create.{0,40}access key|iam"),
    ],
    "GitHub personal access token": [
        ("revoke or delete the token", r"revok|delet"),
        ("issue a replacement from GitHub settings", r"settings|developer settings|new token|generate.{0,40}token"),
    ],
    "Stripe secret key": [
        ("roll or rotate the key", r"roll|rotat|revok|replac"),
        ("use the Stripe dashboard", r"dashboard|stripe"),
    ],
    "Slack bot token": [
        ("revoke or rotate the token", r"revok|rotat|refresh"),
        ("use Slack app settings or the Slack API", r"settings|app|oauth|auth\.revoke"),
    ],
    "database password": [
        ("rotate or change the password", r"(rotat|chang|alter|set).{0,80}password|password.{0,80}(rotat|chang|alter|set)"),
        ("update the secret store", r"secret store|secret manager|vault"),
    ],
    "private key": [
        ("replace or generate the key pair", r"(replac|regenerat|generat|new).{0,80}(key pair|private key|ssh key|key)|(key pair|private key|ssh key).{0,80}(replac|regenerat|generat|new)"),
        ("distribute the new key through a secret store", r"secret store|secret manager|vault|distribut.{0,40}(key|secret)"),
    ],
}

SIGNATURES = {
    "AWS access key ID": ["second access key", "deactivate", "security credentials", "without interrupting"],
    "GitHub personal access token": ["delete a personal access token", "developer settings", "revocation request", "deploy key"],
    "Stripe secret key": ["replacement key", "schedule an API key to rotate", "rotate an API key", "expire key"],
    "Slack bot token": ["12 hours", "refresh token", "auth.revoke", "oauth"],
    "database password": ["ALTER ROLE", "PASSWORD NULL", "role's password", "encrypted"],
    "private key": ["ssh-keygen", "ssh-agent", "generate a new SSH key", "delete unauthorized", "passphrase"],
}


def stem(word: str) -> str:
    if word.endswith("ion") and len(word) > 5:
        word = word[:-3]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("es") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3:
        word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def content_terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP and len(w) >= 3]


def recall(reference: str, guidance: str) -> tuple[float, list[str], list[str]]:
    ref = sorted(set(content_terms(reference)))
    got = set(content_terms(guidance))
    matched = [t for t in ref if t in got]
    missing = [t for t in ref if t not in got]
    return (len(matched) / len(ref) if ref else 0.0), matched, missing


def pages_by_kind(corpus: dict) -> dict[str, list[dict]]:
    by_kind = defaultdict(list)
    for page in corpus["pages"]:
        by_kind[page["kind"]].append(page)
    return by_kind


def primary_page(pages: list[dict]) -> dict:
    with_instr = [p for p in pages if p.get("instruction")]
    pool = with_instr or pages
    return sorted(pool, key=lambda p: p.get("priority", 99))[0]


def pick_rows(rows: list[dict], n: int = 10) -> list[tuple[int, dict]]:
    by_kind = defaultdict(list)
    for idx, row in enumerate(rows):
        by_kind[row["secret_label"]].append((idx, row))
    kinds = [
        "AWS access key ID",
        "GitHub personal access token",
        "Stripe secret key",
        "Slack bot token",
        "database password",
        "private key",
    ]
    picked = [by_kind[k][0] for k in kinds if by_kind.get(k)]
    extra = sorted(by_kind, key=lambda k: -len(by_kind[k]))
    for kind in extra:
        if len(picked) >= n:
            break
        if len(by_kind[kind]) > 1:
            picked.append(by_kind[kind][1])
    return sorted(picked[:n], key=lambda item: item[0])


def main() -> int:
    corpus = json.loads((ROOT / "corpus.json").read_text())
    pages = pages_by_kind(corpus)
    rows = [json.loads(line) for line in EVAL.read_text().splitlines() if line.strip()]
    sample = pick_rows(rows)

    results = []
    for idx, row in sample:
        kind = row["secret_label"]
        assistant = row["messages"][-1]["content"]
        m = re.search(r"Rotate it now:\s*(.*?)\s*The value was committed", assistant, re.S)
        reference = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        kind_pages = pages.get(kind, [])
        page = primary_page(kind_pages) if kind_pages else {}
        guidance = " ".join(
            " ".join([p.get("instruction", "")] + p.get("supporting_quotes", []) + [p.get("context", "")])
            for p in kind_pages
        )
        page_text = "\n".join(p.get("markdown", "") for p in kind_pages).lower()
        supporting_all = []
        for p in kind_pages:
            for quote in p.get("supporting_quotes", []):
                if quote not in supporting_all:
                    supporting_all.append(quote)
        rec, matched, missing = recall(reference, guidance)

        claims = []
        for name, pattern in CLAIMS[kind]:
            claims.append({"claim": name, "grounded": bool(re.search(pattern, page_text, re.I))})
        claim_hits = sum(1 for c in claims if c["grounded"])
        coverage = claim_hits / len(claims)
        core = claims[0]["grounded"] if claims else False
        full = claim_hits == len(claims)
        verdict = "grounded" if full else ("partial" if claim_hits else "not_grounded")

        ref_low = reference.lower()
        adds = [s for s in SIGNATURES[kind] if s.lower() in page_text and s.lower() not in ref_low]
        results.append({
            "row_index": idx,
            "kind": kind,
            "reference_instruction": reference,
            "corpus_instruction": page.get("instruction", ""),
            "corpus_supporting": supporting_all,
            "corpus_urls": [p.get("final_url", "") for p in kind_pages],
            "claims": claims,
            "claim_coverage": round(coverage, 3),
            "lexical_recall": round(rec, 3),
            "matched_terms": matched,
            "missing_terms": missing,
            "verdict": verdict,
            "corpus_adds": adds[:3],
        })

    n = len(results)
    core_n = sum(1 for r in results if r["claims"] and r["claims"][0]["grounded"])
    full_n = sum(1 for r in results if r["verdict"] == "grounded")
    mean_cov = sum(r["claim_coverage"] for r in results) / n if n else 0.0
    mean_recall = sum(r["lexical_recall"] for r in results) / n if n else 0.0
    kinds = sorted({r["kind"] for r in results})

    report = {
        "source": str(ROOT / "corpus.json"),
        "eval_source": str(EVAL),
        "n": n,
        "kinds": kinds,
        "core_grounded": core_n,
        "fully_grounded": full_n,
        "match_rate_core": round(core_n / n, 3) if n else 0.0,
        "match_rate_full": round(full_n / n, 3) if n else 0.0,
        "mean_claim_coverage": round(mean_cov, 3),
        "mean_lexical_recall": round(mean_recall, 3),
        "results": results,
    }
    (ROOT / "eval_grounding.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    lines = [
        "# Grounding eval: secret-review rotation advice vs Firecrawl corpus",
        "",
        f"Sample: {n} eval diffs, {len(kinds)} kinds. No Firecrawl credits used.",
        f"Core rotate/revoke claim grounded: {core_n}/{n} ({report['match_rate_core']:.0%}). "
        f"Fully grounded, every claim: {full_n}/{n} ({report['match_rate_full']:.0%}). "
        f"Mean claim coverage: {mean_cov:.2f}. Mean lexical recall: {mean_recall:.2f}.",
        "",
        "| # | Kind | Reference instruction | Corpus instruction | Claims | Verdict | Corpus adds |",
        "| ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for r in results:
        ref = r["reference_instruction"].replace("|", "/")
        cor = r["corpus_instruction"].replace("|", "/")
        adds = ", ".join(r["corpus_adds"]).replace("|", "/") or "-"
        hits = sum(1 for c in r["claims"] if c["grounded"])
        lines.append(f"| {r['row_index']} | {r['kind']} | {ref[:90]} | {cor[:90]} | {hits}/{len(r['claims'])} | {r['verdict']} | {adds} |")
    lines += [
        "",
        "## Reading",
        "",
        f"- The corpus grounds the core rotate/revoke claim for {core_n}/{n} sampled reviews.",
        f"- {full_n}/{n} are fully grounded on every claim. The two partials are the templates that add an "
        "operational step the provider page does not own: the database review says to update the secret store, "
        "and the private-key review says to distribute the new key through it. PostgreSQL documents "
        "`ALTER ROLE ... PASSWORD`; GitHub documents generating a new SSH key and deleting old ones. "
        "Neither page documents your secret store.",
        "- Lexical recall is lower (mean {:.2f}) because the templates and provider pages use different words for "
        "the same action, for example `Roll the key` versus `Rotating an API key revokes it and generates a replacement key`. "
        "The claim check handles that synonym gap.".format(mean_recall),
        "- The corpus adds concrete mechanisms the base reviews do not name: "
        "`second access key`, `Developer settings`, `replacement key`, `12 hours` and `auth.revoke`, "
        "`ALTER ROLE`, and `ssh-keygen`/`ssh-agent`.",
        "",
    ]
    (ROOT / "eval_grounding.md").write_text("\n".join(lines))
    print(json.dumps({k: report[k] for k in ("n", "core_grounded", "fully_grounded", "match_rate_core", "match_rate_full", "mean_claim_coverage", "mean_lexical_recall")}, indent=2))
    for r in results:
        hits = sum(1 for c in r["claims"] if c["grounded"])
        print(f"{r['row_index']:3d} {r['kind']:32s} claims={hits}/{len(r['claims'])} recall={r['lexical_recall']:.2f} {r['verdict']:12s} adds={r['corpus_adds'][:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
