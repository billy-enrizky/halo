# Lovable: the live Secret Review Arena

- Live app: https://secret-review-arena.lovable.app
- Lovable project: https://lovable.dev/projects/8f846235-1d76-4edb-a6c2-62835b60bdc4
- Workspace: Billy's Lovable, Pro plan, 100 monthly credits
- Data bundle: https://billyenrizky-muse-glimmer-fused-head.static.hf.space/dashboard_data.json (74,900 bytes, CORS `*`, refreshed 2026-12-10)
- Bundle source: the submitted `ft-gpt-oss` minimal-analysis adapter pair, 300 held-out diffs, material 218/300 base and 35/300 tuned, kind 220/300 and 261/300; fresh-template 28/40 to 5/40. The free-form incumbent was 89/300 and 268/300, and is kept as the comparison.

## What the app shows

1. Hero with the result line, the track count, the platform count and the out-of-distribution strip.
2. Diff arena: 24 held-out diffs, the base and tuned replies side by side, and the material, kind and rotation badges.
3. Paste-a-reply linter: the same eight-character material test, kind terms and rotation test in the browser.
4. Scorecard: the 14 submitted model-track entries, including the Nemotron fused scan and shape-aware recompute result at 1.5428x.
5. Platforms: the seven partner rows in the app (Modal, White Circle, Nebius, Baseten, OpenRouter,
   Firecrawl and Lovable).
6. Reproduce: the commands and links to the Space, the GitHub repo and the adapter.

The bundle was refreshed on 2026-12-10 for the reference-shape correction. Gemma is a recorded negative at the official full-SFT row and GPT-OSS is now positive on its minimal-analysis adapter; Qwen has a 3.940x official 1,024-token compile point and the full sweep is running; `opt-mistral`
is 1.0507x over nine defined ratios under FlashAttention-3, 1.2252x against the branch's earlier SDPA recipe, with a gradient-parity cosine of 0.999959 on the same wrapper at 24B, and
`opt-nemotron` is 1.5428x over eleven points with the fused scan and the shape-aware recompute policy. The
16,384x2 and 32,768 batch-1 Mistral bases OOM while the heads fit, and the 32,768x2 probe OOMs.

## Verification

- Preview and live URL both 200 with the title "Secret Review Arena — Halo Competition".
- The live page renders the headline, arena, linter, scorecard (`opt-meta`) and the Baseten, OpenRouter and Firecrawl rows.
- 390px viewport: `document.documentElement.scrollWidth` equals `window.innerWidth` (390), no body horizontal scroll.
- The linter matches the bundle on 47 of 48 saved replies; the one miss is a base reply truncated in the bundle at 900 characters, and the app marks truncated replies.

## Publish

Published from the Lovable project page to `secret-review-arena.lovable.app`, visible to anyone with the link.
