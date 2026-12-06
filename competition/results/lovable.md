# Lovable: the live Secret Review Arena

- Live app: https://secret-review-arena.lovable.app
- Lovable project: https://lovable.dev/projects/8f846235-1d76-4edb-a6c2-62835b60bdc4
- Workspace: Billy's Lovable, Pro plan, 100 monthly credits
- Data bundle: https://billyenrizky-muse-glimmer-fused-head.static.hf.space/dashboard_data.json (68,292 bytes, CORS `*`)
- Bundle source: the `ft-gpt-oss` joined pair, 300 held-out diffs, material 218/300 base and 177/300 tuned, kind 220/300 and 280/300

## What the app shows

1. Hero with the result line, the track count, the platform count and the out-of-distribution strip.
2. Diff arena: 24 held-out diffs, the base and tuned replies side by side, and the material, kind and rotation badges.
3. Paste-a-reply linter: the same eight-character material test, kind terms and rotation test in the browser.
4. Scorecard: the 14 model-track branches, with the 12 submitted entries and the 2 measured negatives.
5. Platforms: Modal, White Circle, Nebius, Baseten, OpenRouter and Firecrawl.
6. Reproduce: the commands and links to the Space, the GitHub repo and the adapter.

## Verification

- Preview and live URL both 200 with the title "Secret Review Arena — Halo Competition".
- The live page renders the headline, arena, linter, scorecard (`opt-meta`) and the Baseten, OpenRouter and Firecrawl rows.
- 390px viewport: `document.documentElement.scrollWidth` equals `window.innerWidth` (390), no body horizontal scroll.
- The linter matches the bundle on 47 of 48 saved replies; the one miss is a base reply truncated in the bundle at 900 characters, and the app marks truncated replies.

## Publish

Published from the Lovable project page to `secret-review-arena.lovable.app`, visible to anyone with the link.
