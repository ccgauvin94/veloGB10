# Managing the engine's TP & local stage caches

The VeloEngine engine manages two automatic local caches under `~/.cache/gb10_tp` (or `--tp-cache <DIR>`):
1. **Multi-node TP shard cache (`blobs/`):** Model weights, presliced per-rank shards, and config files shipped automatically from the head to peer `--node` machines.
2. **Local NVMe stage / PLE / loader cache:** Decoded binary weight stages (e.g. EXL3 / Gemma-4 `bf12` / MiniCPM5 stage files) and NAS/HDD-offloaded PLE n-gram tables (`ple_v1/`) automatically staged onto fast local NVMe so warm boots finish in seconds with zero network or HDD traffic during inference.

After you have used several different models with the engine, the cache directory will contain multiple
model shards and staged blobs. You can inspect and prune either cache cleanly from the CLI.

> **If you accidentally delete something you did not mean to delete, do not try to fix it manually.**
> Just run the node and the head again; any missing files will be copied or re-staged automatically.

`velo_inference` exposes six command-line arguments for managing these cached files:

| Argument | What it does |
|---|---|
| `--cached-models-list` | List cached TP models (name, total size, blob count) |
| `--cached-models-remove <ID>` | Remove **one** cached TP model (name / unique prefix) |
| `--cached-models-remove-all` | Clear the whole TP model cache |
| `--cached-stage-list` | List local NVMe staged model/PLE caches and orphan blobs (with sizes and last-use times) |
| `--cached-stage-remove <MODEL>` | Remove **one** local staged model/PLE cache |
| `--cached-stage-remove-all` | Clear all local staged caches and reclaim orphan blobs |

## List the cache

```bash
./velo_inference --cached-models-list
```

This may return something like:

```
cached models (2):
  3.8-27b-nvfp4-full-all     15.20 GiB  13 blob(s)
  Qwen3.8-27B-DFlash2      3.58 GiB  6 blob(s)
cache ~/.cache/gb10_tp/blobs — 18 blob(s), 18.78 GiB total
```

## Remove one cached model

To delete one of those entries, reference it by name (or a unique prefix):

```bash
./velo_inference --cached-models-remove Qwen3.8-27B-DFlash2
```

This removes only `Qwen3.8-27B-DFlash2` from the cache.

## Clear the whole TP cache

```bash
./velo_inference --cached-models-remove-all
```

This clears the entire TP model cache.

## List & prune local NVMe staged / PLE caches

```bash
# Inspect staged caches and sizes
./velo_inference --cached-stage-list

# Drop one staged cache
./velo_inference --cached-stage-remove Gemma-4-31B-it-VeloQ1-7.83bpw

# Drop all staged caches
./velo_inference --cached-stage-remove-all
```
