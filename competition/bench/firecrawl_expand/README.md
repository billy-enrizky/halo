# Firecrawl provider corpus and grounding eval

The expanded Firecrawl use behind the ft-hf entry: 17 official provider pages across six credential kinds, and a
30-diff grounding eval that extracts every factual claim from a tuned review and judges it against the retrieved
provider passages. Results are in `competition/results/firecrawl-corpus.json`,
`competition/results/firecrawl-grounding.json`, and `competition/results/firecrawl-grounding-v2.md`.

## Reproduce without Firecrawl credits

The saved page JSON (`raw/`) and search JSON (`search/`) are committed, so the corpus and grounding can be
rebuilt with judge tokens only:

```bash
export FIRECRAWL_EXPAND_ROOT="$PWD/competition/bench/firecrawl_expand"
export OPENROUTER_API_KEY=...
python competition/bench/firecrawl_expand/build_corpus.py
python competition/bench/firecrawl_expand/run_grounding2.py --out "$FIRECRAWL_EXPAND_ROOT/grounding-v2.json"
python competition/bench/firecrawl_expand/finalize.py
```

## Rebuild from Firecrawl

With `FIRECRAWL_API_KEY` and `OPENROUTER_API_KEY` set:

```bash
python competition/bench/firecrawl_expand/search_candidates.py
python competition/bench/firecrawl_expand/search_targeted.py
python competition/bench/firecrawl_expand/scrape_pages.py
```

Then run the three commands above. The full rebuild used 44 Firecrawl credits (26 for 13 searches, 18 for 18
scrapes). The judge was `openai/gpt-5-mini` through OpenRouter at $0.256773 for the final 60 calls.

`FIRECRAWL_EXPAND_ROOT` defaults to `/tmp/firecrawl-expand`; set it to this directory to run from the repo.
