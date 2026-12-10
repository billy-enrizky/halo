"""Train and evaluate the gpt-oss minimal-analysis adapter on the strict prompt."""

from __future__ import annotations
import os, subprocess
from pathlib import Path
import modal

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV={"PYTHONPATH":"/workspace","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","HF_HOME":"/mnt/halo/hf","HF_DATASETS_CACHE":"/mnt/halo/hf/datasets","TMPDIR":"/mnt/halo/tmp","HALO_DATA_ROOT":"/mnt/halo","TOKENIZERS_PARALLELISM":"false"}
app=modal.App("halo-gptoss-minimal")
if modal.is_local():
    image=(modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV).add_local_dir(str(Path(__file__).resolve().parents[2]),remote_path="/workspace",ignore=["checkpoints","__pycache__",".pytest_cache","profiles"]))
else:
    image=modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume=modal.Volume.from_name("halo-runs",create_if_missing=True,version=2)

@app.function(image=image,gpu="H200:2",volumes={"/mnt/halo":volume},timeout=6*3600)
def train_eval(steps: int=2400, limit: int=300) -> int:
    os.chdir("/workspace"); volume.reload(); os.makedirs("/mnt/halo/tmp",exist_ok=True)
    data_dir = Path("competition/data/secret-review-minimal")
    if not (data_dir / "train.jsonl").is_file():
        source_dir = Path("/tmp/secret-review-base")
        subprocess.run(["python", "competition/companion/secret_review/make_data.py", "--out-dir", str(source_dir)], check=True)
        subprocess.run(["python", "competition/companion/secret_review/add_reasoning.py", "--source", str(source_dir / "train.jsonl"), "--out", str(data_dir / "train.jsonl"), "--field", "thinking", "--style", "minimal"], check=True)
    cfg=f"competition/companion/secret_review/gptoss-20b-sft-minimal-{steps}.yaml"; out=f"/mnt/halo/checkpoints/gptoss-secret-review-minimal-{steps}"
    print("TRAIN",cfg,flush=True); r=subprocess.run(["torchrun","--nproc_per_node=2","scripts/training/sft.py",cfg,"--report_to=none"],check=False); print("TRAIN_RC",r.returncode,flush=True); volume.commit()
    if r.returncode: return r.returncode
    final=Path(out)/f"checkpoint-{steps}"; adapter=str(final if final.is_dir() else out)
    cmd=["python","competition/companion/secret_review/eval.py","--tag",f"gptoss-minimal-{steps}","--limit",str(limit),"--model","unsloth/gpt-oss-20b-BF16","--revision","cc89b3e7fd423253264883a80a4fa5abc619649f","--chat-template","jinja-templates/gpt-oss/gpt-oss-harmony.jinja","--whole-reply","--max-new-tokens","256","--adapter",adapter,"--out-dir","/mnt/halo/bench/companion"]
    print("EVAL"," ".join(cmd),flush=True); e=subprocess.run(cmd,check=False); print("EVAL_RC",e.returncode,flush=True); volume.commit(); return e.returncode

@app.local_entrypoint()
def main(): print(train_eval.remote(2400,300))
