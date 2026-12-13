# NNUE Training and Promotion Pipeline

NNUE is Koi's default and production evaluator (a clean hand-crafted classical evaluator is also available via `EvalMode=hce` or `KOI_EVALUATOR=hce` for development and measurement). This guide documents the end-to-end pipeline that turns self-play corpora into a quantized, SPRT-gated `.nnue` network shipped in Koi releases.

```mermaid
flowchart TD
    DATA["Self-play corpus<br/>tools/measurement/gen_training_data.py<br/>or Koi self-play datagen"]
    TEXT["Labeled positions<br/>FEN;cp;best_move;result"]
    BULLET["GPU training (primary)<br/>hm_dataset.py → train_nnue_hm.py (Apple Silicon MPS / CUDA)<br/>HalfKA-HM v9–v14 (10 or 32 buckets, SCReLU / pairwise / PSQT)"]
    TORCH["Legacy / Bullet training<br/>koi_dataset.py → train_nnue_koi.py · to_bullet.py → run_bullet.py<br/>v4 / v5 / v6 / v8 containers"]
    EXPORT["Quantization & export<br/>int16/int8 weights + SHA-256 payload"]
    UNIT["Unit & parity checks<br/>nnue_boundary_tests · koi-bench --nnue"]
    AB["Equal-time SPRT gate<br/>tools/nnue/net_match.ps1<br/>candidate vs incumbent official net"]
    ABS["Absolute anchor check<br/>tools/measurement/elo_estimate.py"]
    GATE{"Promotion gate<br/>Equal-time SPRT accepted"}
    HUB["GitHub Pre-release: koi-nnues<br/>.nnue network files"]
    RELEASE["Official release packages<br/>platform archives + standalone koi.nnue"]

    DATA --> TEXT
    TEXT --> BULLET --> EXPORT
    TEXT --> TORCH --> EXPORT
    EXPORT --> UNIT --> AB --> GATE
    EXPORT --> ABS --> GATE
    GATE -- "accepted" --> HUB --> RELEASE
    GATE -- "rejected" --> DATA
    GATE -- "rejected" --> BULLET
```

## Stages

| Stage | Tool | Output |
| :--- | :--- | :--- |
| Data generation | `tools/measurement/gen_training_data.py` or Koi self-play | `FEN;cp;best_move;result` corpora |
| HalfKA-HM mmap packing | `tools/measurement/hm_dataset.py` | Zero-copy `uint16` mmap dataset (`halfka-hm-v2` / `halfka-hm32-v1`) |
| HalfKA-HM GPU training (primary) | `tools/measurement/train_nnue_hm.py` (Apple Silicon MPS / CUDA) | Quantized `v9`–`v14` `.nnue` container + metadata + optional live engine 0-cp verification |
| Bullet / legacy training | `tools/nnue/to_bullet.py` + `run_bullet.py` or `koi_dataset.py` + `train_nnue_koi.py` | `v4`/`v5`/`v6`/`v8` checkpoint + quantized `.nnue` |
| Unit & throughput check | `nnue_boundary_tests`, `koi nnue`, `koi-bench --nnue` | Scalar/AVX2/NEON parity, checksum verification, and NPS validation |
| Equal-time SPRT gate | `tools/nnue/net_match.ps1` / `uci_match.ps1` | Paired color-reversed match & pentanomial LLR |
| Absolute Elo check | `tools/measurement/elo_estimate.py --koi-eval-file` | Stockfish `UCI_Elo` anchor ladder report |

## Apple Silicon (MPS) HalfKA-HM Workflow

`tools/measurement/hm_dataset.py` and `tools/measurement/train_nnue_hm.py` provide a self-contained Apple Silicon M4 MPS (and CUDA/CPU) pipeline for `v9`–`v14`:

```bash
# 1. Encode text corpora (Koi semicolon or Bullet pipe format) into zero-copy uint16 mmap arrays
python tools/measurement/hm_dataset.py \
  --input corpus.txt --out-dir artifacts/training/hm10-mmap \
  --feature-set halfka-hm-v2 --mirror-h --workers 8

# 2. Train on Apple Silicon MPS (pre-folded factorizer, dense Metal GEMM bucket heads, optional bf16 AMP)
python tools/measurement/train_nnue_hm.py \
  --mmap-dir artifacts/training/hm10-mmap --version 11 \
  --hidden-units 256 --l1-units 16 --l2-units 32 \
  --epochs 20 --batch-size 16384 --swa-top-k 3 --device mps --amp \
  --net-out artifacts/training/koi-v11.nnue \
  --verify-engine build/release/koi
```

`train_nnue_hm.py` supports warm-starting from an existing `v9`–`v14` container via `--init-nnue` (including zero-cp-diff upgrades across `v9 → v10 → v11 → v13` and `HM10 → HM32` `v11 → v14`), projects weights into `int16`-accumulator-safe bounds, and verifies 0 cp diff against `koi --nnue <net> eval` when `--verify-engine` is supplied.

## Current Official Network (v11)

The current development and next-release official network is a **v11 `halfka-hm-v2` dual-activation residual `L1=16 → L2=32`** network:

| Property | Value |
| :--- | :--- |
| **Filename** | `koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue` |
| **Container** | `KOI-NNUE` v11 (`halfka-hm-v2`, `qa=255`, `qb=64`, `eval_scale=400`) |
| **Architecture** | `7680 → 256×2 (SCReLU) → 1` linear skip + bucketed dual-activation (`CReLU ∥ SCReLU`) residual `L1=16 → L2=32` across 10 horizontally-mirrored king buckets and 8 piece-count output buckets |
| **Runtime caching** | 20-slot `(bucket, mirror)` Finny table with fused AVX2 / ARM NEON int16 accumulators and transposed 4-byte-chunk L1/L2 kernels |
| **SHA-256** | `c672fdaa25f4842923ac94cefcf617ce71cb7f1813b1861028d742acc966522d` |
| **Download** | [Koi NNUEs release hub](https://github.com/nhatquang1701/Koi/releases/tag/koi-nnues) |
| **Strength delta** | **+10.43 Elo** (`1+0` `600g`, `+207 =204 -189`, 95% CI `[-3.97, +24.86]`, `LLR +1.005`, Penta `[8, 38, 192, 52, 10]`, symmetric `+3.00%` paired W/B, `long120-199 +22`, `0` anomalies) and **+28.29 Elo** (`200ms` `160g`; `760g` pooled `+14.18 Elo`, `LLR_comb +1.902`) over the previous v11 `10M` self-play network (trained from scratch with top-3 tail SWA on 65.3M Lichess quiet SF19 `n10k` + 13.57M Koi self-play SF19 `n10k` positions) |

## Historical Milestone: First Official Network (v7, 2026-10-25)

Bundled in Koi **v1.1.5** through **v1.2.0**:

- **File:** `koi-v7-h128-official-20261025.nnue` (v4 container, 2,360,459 bytes, 128 hidden units, 12 king buckets, 8 output buckets, SHA-256 `0bb8d25e871fefeede3c1d00c563815510133f1daca9191638ea74d82ebba6b3`).
- **Role:** Established Koi as an NNUE-primary engine (`+134 Elo` vs classical at equal time) and carried Koi v1.2.0 to **2727 Elo** against Stockfish 19 `UCI_Elo` anchors before being superseded by the v9 `halfka-hm-v2` 256×2 SCReLU architecture.

## Promotion Rules

- **Equal-time gating is mandatory.** Node-limited matches cannot promote a network on their own because wider layers can tie at equal nodes while losing at equal time due to higher evaluation cost.
- **One variable at a time.** Isolate architecture, dataset composition, WDL blend, or quantization changes so rejected runs diagnose a single cause.
- **Hash-tied evidence.** Every local gate report records the candidate and incumbent SHA-256 hashes, engine binary, UCI options, opening book, and time control.
- **Release assets policy.** Binary `.nnue` files are never committed to Git branches. Public official networks are published as `.nnue` files on the [koi-nnues](https://github.com/nhatquang1701/Koi/releases/tag/koi-nnues) pre-release and bundled flat as `koi.nnue` inside official platform release archives (without `.metadata.json` or `.sha256` clutter in the GitHub Releases Assets tab).
