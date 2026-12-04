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

    # One flat uint32 stream: cut it to the token budget and keep the index rows that start inside the cut.
    shard = sorted(out.glob("*.ds"))[0]
    index = shard.with_suffix(shard.suffix + ".index")
    cut = args.tokens * 4
    data = shard.read_bytes()
    if len(data) > cut:
        shard.write_bytes(data[:cut])
        rows = index.read_bytes()
        kept = 0
        while kept < len(rows) and int.from_bytes(rows[kept + 4 : kept + 8], "little") < args.tokens:
            kept += 8
        index.write_bytes(rows[:kept])
    print({"shard": str(shard), "bytes": shard.stat().st_size, "tokens": shard.stat().st_size // 4})  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
