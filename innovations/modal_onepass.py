"""Run innovations.onepass (train, eval or latency) on a Modal GPU. Any onepass flag passes through.
Model weights are cached on the clm-data volume under /data/hf.

    # zero-shot and latency, one L40S
    modal run innovations/modal_onepass.py --args "eval --model Qwen/Qwen3-1.7B --device cuda --batch 32 \
        --data /data/heldout/choice_test.jsonl --out /data/runs/onepass/zs_1.7b.json"
    modal run innovations/modal_onepass.py --args "latency --model Qwen/Qwen3-0.6B --device cuda \
        --data /data/heldout/choice_test.jsonl --out /data/runs/onepass/lat_0.6b.json"

    # LoRA training on the 233k choice rows, then the held-out test
    modal run --detach innovations/modal_onepass.py --args "train --model Qwen/Qwen3-0.6B --device cuda --batch 16 \
        --data /data/choice/choice_train.jsonl --epochs 1 --out /data/runs/onepass/op_0.6b"
"""
import os
import shlex

import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.57.1", "peft==0.17.1", "accelerate", "numpy==2.1.3",
                      "hf_transfer")
         .env({"HF_HOME": "/data/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
         .add_local_python_source("innovations"))
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("clm-onepass")


@app.function(image=image, volumes={"/data": vol}, gpu=os.environ.get("CLM_GPU", "L40S"), cpu=8, memory=64000,
              timeout=12 * 3600)
def run(argv):
    from innovations import onepass
    vol.reload()
    out = onepass.main(argv)
    vol.commit()
    return out


@app.local_entrypoint()
def main(args: str):
    print(run.remote(shlex.split(args)))
