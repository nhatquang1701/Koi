# NNUE Training and Promotion Pipeline

NNUE is Koi's default and production evaluator (a clean hand-crafted classical evaluator is also available via `EvalMode=hce` or `KOI_EVALUATOR=hce` for development and measurement). This guide documents the end-to-end pipeline that turns self-play corpora into a quantized, SPRT-gated `.nnue` network shipped in Koi releases.

```mermaid
flowchart TD
    DATA["Self-play corpus<br/>tools/measurement/gen_training_data.py<br/>or Koi self-play datagen"]
    TEXT["Labeled positions<br/>FEN;cp;best_move;result"]
    BULLET["GPU training (primary)<br/>tools/nnue/to_bullet.py → run_bullet.py / PyTorch MPS<br/>HalfKA-HM v9–v12 (10 buckets, SCReLU / pairwise)"]
    TORCH["CPU training (fallback)<br/>koi_dataset.py → train_nnue_koi.py<br/>PyTorch v4/v8"]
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
| Bullet packing | `tools/nnue/to_bullet.py` | Binary Bullet dataset (with WDL outcome blend) |
| GPU training (primary) | `tools/nnue/run_bullet.py` (`tools/nnue/bullet_train/`) / PyTorch MPS | HalfKA-HM v9–v12 checkpoint & quantized `.nnue` |
| CPU training (fallback) | `tools/measurement/koi_dataset.py` + `train_nnue_koi.py` | Float `.pt` checkpoint + quantized `.nnue` |
| Unit & throughput check | `nnue_boundary_tests`, `koi nnue`, `koi-bench --nnue` | Scalar/AVX2/NEON parity, checksum verification, and NPS validation |
| Equal-time SPRT gate | `tools/nnue/net_match.ps1` / `uci_match.ps1` | Paired color-reversed match & pentanomial LLR |
| Absolute Elo check | `tools/measurement/elo_estimate.py --koi-eval-file` | Stockfish `UCI_Elo` anchor ladder report |

## Current Official Network (v11)

The current development and next-release official network is a **v11 `halfka-hm-v2` dual-activation residual `L1=16 → L2=16`** network:

| Property | Value |
| :--- | :--- |
| **Filename** | `koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue` |
| **Container** | `KOI-NNUE` v11 (`halfka-hm-v2`, `qa=255`, `qb=64`, `eval_scale=400`) |
| **Architecture** | `7680 → 256×2 (SCReLU) → 1` linear skip + bucketed dual-activation (`CReLU ∥ SCReLU`) residual `L1=16 → L2=16` across 10 horizontally-mirrored king buckets and 8 piece-count output buckets |
| **Runtime caching** | 20-slot `(bucket, mirror)` Finny table with fused AVX2 / ARM NEON int16 accumulators and transposed 4-byte-chunk L1/L2 kernels |
| **SHA-256** | `92f02ee41f42df95798228f014d3ce2ce42ec3ade1c8ff05cb04f05711d35a70` |
| **Download** | [Koi NNUEs release hub](https://github.com/nhatquang1701/Koi/releases/tag/koi-nnues) |
| **Strength delta** | **+7.53 Elo** (`1+0` `600g`, 95% CI `[-4.07, +19.15]`, `LLR +0.722`, Penta `[2, 37, 210, 48, 3]`, paired color diff `+6.5` pts White / `+6.5` pts Black, `vlong>=200` endgames `+17` net wins, `+0.031` ply deeper, `0.0%` NPS tax, `0` anomalies) and **+13.03 Elo** (`200ms` `160g`; `760g` combined `+8.69 Elo`) over the previous v11 official network `koi-v11-hm10-h256-l16-l216-selfplay-sf19.nnue` (trained on 65.3M Lichess quiet SF19 `n10k` + 6.70M Koi self-play SF19 `n10k` positions) |

## Historical Milestone: First Official Network (v7, 2026-10-25)

Bundled in Koi **v1.1.5** through **v1.2.0**:

- **File:** `koi-v7-h128-official-20261025.nnue` (v4 container, 2,360,459 bytes, 128 hidden units, 12 king buckets, 8 output buckets, SHA-256 `0bb8d25e871fefeede3c1d00c563815510133f1daca9191638ea74d82ebba6b3`).
- **Role:** Established Koi as an NNUE-primary engine (`+134 Elo` vs classical at equal time) and carried Koi v1.2.0 to **2727 Elo** against Stockfish 19 `UCI_Elo` anchors before being superseded by the v9 `halfka-hm-v2` 256×2 SCReLU architecture.

## Promotion Rules

- **Equal-time gating is mandatory.** Node-limited matches cannot promote a network on their own because wider layers can tie at equal nodes while losing at equal time due to higher evaluation cost.
- **One variable at a time.** Isolate architecture, dataset composition, WDL blend, or quantization changes so rejected runs diagnose a single cause.
- **Hash-tied evidence.** Every local gate report records the candidate and incumbent SHA-256 hashes, engine binary, UCI options, opening book, and time control.
- **Release assets policy.** Binary `.nnue` files are never committed to Git branches. Public official networks are published as `.nnue` files on the [koi-nnues](https://github.com/nhatquang1701/Koi/releases/tag/koi-nnues) pre-release and bundled flat as `koi.nnue` inside official platform release archives (without `.metadata.json` or `.sha256` clutter in the GitHub Releases Assets tab).
