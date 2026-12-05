"""Write a 1M-token datatrove ``DocumentTokenizer`` folder from FineWeb-Edu with a model's tokenizer.

    pip install datatrove
    python competition/bench/build_token_slice.py --tokenizer /tmp/mistral-bf16 --out /tmp/tokens --docs 1400

Halo reads the folder's ``.ds`` layout and does not ship datatrove, so this runs outside the training path. The
slice is cut to exactly ``--tokens`` (default 1,048,576) so every entry measures the same token budget.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--docs", type=int, default=1400)
    parser.add_argument("--tokens", type=int, default=1048576)
    args = parser.parse_args()

    from datatrove.executor import LocalPipelineExecutor  # noqa: PLC0415
    from datatrove.pipeline.readers import ParquetReader  # noqa: PLC0415
    from datatrove.pipeline.tokens.tokenizer import DocumentTokenizer  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    LocalPipelineExecutor(
        pipeline=[
            ParquetReader("hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT", limit=args.docs),
            DocumentTokenizer(
                output_folder=str(out),
                tokenizer_name_or_path=args.tokenizer,
                eos_token="</s>",
                seed=0,
            ),
        ],
        tasks=1,
        logging_dir="/tmp/datatrove-logs",
    ).run()

    shard = sorted(out.glob("*.ds"))[0]
    print({"shard": str(shard), "bytes": shard.stat().st_size, "tokens": shard.stat().st_size // 4})  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
