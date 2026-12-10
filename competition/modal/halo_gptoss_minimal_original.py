"""Minimal-analysis adapter eval on the original 300-row secret-review slice."""

from __future__ import annotations
import json, os, subprocess
from pathlib import Path
import modal
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV={"PYTHONPATH":"/workspace","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","HF_HOME":"/mnt/halo/hf","HF_DATASETS_CACHE":"/mnt/halo/hf/datasets","TMPDIR":"/mnt/halo/tmp","HALO_DATA_ROOT":"/mnt/halo","TOKENIZERS_PARALLELISM":"false"}
app=modal.App("halo-gptoss-minimal-original")
if modal.is_local():
    image=(modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV).add_local_dir(str(Path(__file__).resolve().parents[2]),remote_path="/workspace",ignore=["checkpoints","__pycache__",".pytest_cache","profiles"]))
else:
    image=modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume=modal.Volume.from_name("halo-runs",create_if_missing=True,version=2)
@app.function(image=image,gpu="H200:1",volumes={"/mnt/halo":volume},timeout=3*3600)
def run() -> dict:
    os.chdir("/workspace"); volume.reload(); os.makedirs("/mnt/halo/tmp",exist_ok=True); out="/mnt/halo/gptoss-minimal-original"
    cmd=["python","competition/companion/secret_review/eval.py","--tag","gptoss-minimal-original-2400","--limit","300","--model","unsloth/gpt-oss-20b-BF16","--revision","cc89b3e7fd423253264883a80a4fa5abc619649f","--chat-template","jinja-templates/gpt-oss/gpt-oss-harmony.jinja","--whole-reply","--max-new-tokens","256","--adapter","/mnt/halo/checkpoints/gptoss-secret-review-minimal-2400/checkpoint-2400","--out-dir",out]
    print("EVAL"," ".join(cmd),flush=True); r=subprocess.run(cmd,check=False); print("EVAL_RC",r.returncode,flush=True); volume.commit(); p=Path(out)/"eval-gptoss-minimal-original-2400.json"; return {"rc":r.returncode,"path":str(p),"summary":json.loads(p.read_text())["summary"] if p.is_file() else None}
@app.local_entrypoint()
def main(): print(json.dumps(run.remote(),indent=2))
