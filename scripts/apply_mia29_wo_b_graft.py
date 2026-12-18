#!/usr/bin/env python3
"""Splice Mia EAQ-v1 2.9bpw EXL3 L10-35 wo_b sidecar into a NEW pack dest.

Never writes stock. Hardlinks unchanged shards. src and dst must share a
filesystem (one Docker bind of the parent dir) or os.link copies instead.
Sidecar keys: layers.{10-35}.attn.wo_b.{trellis,suh,svh,mul1}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = range(10, 36)
SUFS = ("trellis", "suh", "svh", "mul1")
SIDECAR_NAME = "exl3_wo_b_l10_35_mia29.safetensors"
SKIP_NAMES = {".cache", ".hf-home", ".gitattributes"}
# Jay Zig: ffn.gate.bias Store.f32; confidence_head f32 or bf16.
CAST_F32 = (
    "mtp.0.ffn.gate.bias",
    "mtp.1.ffn.gate.bias",
    "mtp.2.ffn.gate.bias",
    "mtp.2.confidence_head.proj.weight",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="stock Mia EAQ-v1 2.9bpw dir")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--wo-b", type=Path, default=None)
    args = ap.parse_args()
    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("refusing to write through --src")
    wob = args.wo_b or Path(__file__).resolve().parent / SIDECAR_NAME

    graft = {}
    with safe_open(str(wob), framework="pt") as f:
        for k in f.keys():
            graft[k] = f.get_tensor(k)
    wanted = [f"layers.{i}.attn.wo_b.{s}" for i in LAYERS for s in SUFS]
    missing = [k for k in wanted if k not in graft]
    if missing:
        raise SystemExit(f"sidecar missing {missing[:6]}")

    idx_path = args.src / "model.safetensors.index.json"
    wm = json.loads(idx_path.read_text())["weight_map"]
    sample = "layers.20.attn.wo_b.trellis"
    if sample not in wm:
        raise SystemExit(f"{args.src} is not a 39-shard EXL3 1017 pack (no {sample})")

    args.dst.mkdir(parents=True, exist_ok=True)
    by_shard = defaultdict(list)
    for name, shard in wm.items():
        by_shard[shard].append(name)

    for p in args.src.iterdir():
        if p.name.startswith("model-") and p.name.endswith(".safetensors"):
            continue
        if p.name == "model.safetensors.index.json":
            continue
        if p.name in SKIP_NAMES or p.name.startswith("."):
            continue
        dest = args.dst / p.name
        if p.is_dir():
            if not dest.exists():
                shutil.copytree(p, dest, dirs_exist_ok=True)
        elif not dest.exists():
            shutil.copy2(p, dest)

    edit = set(wanted)
    n_edit = 0
    n_cast = 0
    n_link = 0
    unique_bytes = 0
    for shard_name, keys in sorted(by_shard.items()):
        src_path = args.src / shard_name
        dst_path = args.dst / shard_name
        needs = [k for k in keys if k in edit]
        casts = [k for k in keys if k in CAST_F32]
        if not needs and not casts:
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            try:
                os.link(src_path, dst_path)
                n_link += 1
            except OSError:
                shutil.copy2(src_path, dst_path)
            continue
        print(f"edit {shard_name} wo_b={len(needs)} cast={len(casts)}", flush=True)
        tensors = {}
        with safe_open(str(src_path), framework="pt") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        for k in needs:
            tensors[k] = graft[k].contiguous()
            n_edit += 1
        for k in casts:
            t = tensors[k]
            if t.dtype != torch.float32:
                tensors[k] = t.float().contiguous()
                n_cast += 1
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        save_file({k: t.contiguous() if torch.is_tensor(t) else t for k, t in tensors.items()}, str(tmp))
        os.chmod(tmp, 0o644)
        tmp.replace(dst_path)
        unique_bytes += dst_path.stat().st_size

    dst_idx = args.dst / "model.safetensors.index.json"
    if dst_idx.exists() or dst_idx.is_symlink():
        dst_idx.unlink()
    shutil.copy2(idx_path, dst_idx)

    (args.dst / "ABLIT_META.json").write_text(json.dumps({
        "method": "graft-keys-l10-35-wo_b-exl3-mul1-mia-eaq-v1-2.9bpw",
        "n_edited": n_edit,
        "n_cast_f32": n_cast,
        "n_hardlinked_shards": n_link,
        "unique_bytes": unique_bytes,
        "source_stock": str(args.src),
        "sidecar": str(wob),
        "serve": "Jay Zig TP2: MODEL_DIR overlay, clear PREPARED, rank 1 then rank 0",
    }, indent=2) + "\n")
    print("DONE", args.dst, "edited", n_edit, "cast", n_cast, "linked", n_link, "unique_G", round(unique_bytes / 1e9, 1))


if __name__ == "__main__":
    main()
