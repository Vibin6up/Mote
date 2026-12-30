# Mote · Mixture of Toroidal Experts

*Home of **`Tori`** — **Toroidal Omega Resonant Intelligence***

`Mote` (`v0.1.0`, Apache-2.0) is a clean-room, sparse, growing bilateral neural architecture designed within [LocalRSI](https://github.com/Vibin6up/LocalRSI) (*RSI in every home*). It breaks past the `4.25 MiB` whole-brain cache ceiling of `Holofield v4.5.0` by factorizing cortical tissue into uniform **`256`-spinor toroidal microcolumn tiles ("motes")** routed sparsely through an L2-pinned thalamus/wave bus across multi-tier sovereign hardware — from a single consumer GPU to a **`40B–86B+` neuron** multi-node cluster.

> **Why `Tori` — Toroidal Omega Resonant Intelligence?**
> - **$\Omega(\cdot)$ (Big-Omega):** Minimal asymptotic arithmetic tensor complexity per step (zero-SFU quaternion/Cayley FMA floor).
> - **$\Omega$ (Probability sample space):** Stage-II sub-unit `QCPF` quaternion possibility states ($\Phi = \|\Psi\|^2 \in [0.04, 0.96]$) holding competing hypotheses open prior to collapse and cross-hemisphere verification.
> - **$\omega$ (First infinite ordinal & carrier frequency):** Unbounded developmental epochs through horizontal gyrencephalic `k -> 2k` mitotic microcolumn budding paired with intrinsic Clifford-torus frequencies $\omega_i$.

## Cluster Capacity Summary (`NF4` 4-Bit Synaptic Packing @ `~32 B/neuron`)

| Configuration | KNL DIMM Sticks (`32 GiB` DDR4 ECC) | Live Cluster Memory | Fast HBM/VRAM Tier (`GDDR6X + MCDRAM`) | Estimated Live `NF4` Cortical Neurons |
| :--- | :---: | :---: | :---: | :---: |
| **Today (`12/12` C6320p sleds live)** | **`30` (`3×4 + 9×2`)** | **`1,346 GiB`** | `264 GiB` (`~7.3+ TB/s`) | **`~40B – 43B`** (`~2.5×` human `16.3B` cortex) |
| **Upgrade 1 (`2/4/2/4` alternation)** | `36` (`6×4 + 6×2`) | `1,538 GiB` | `264 GiB` (`~7.3+ TB/s`) | `~48B – 51B` |
| **Upgrade 2 (Uniform 4-channel)** | `48` (`12×4`) | `1,922 GiB` | `264 GiB` (`~7.3+ TB/s`) | `~60B – 64B` |
| **Upgrade 3 (Full 6-channel)** | `72` (`12×6`) | **`2,690 GiB` (`2.63 TiB`)** | `264 GiB` (`~7.3+ TB/s`) | **`~86B – 95B`** (`1:1` whole human brain parity) |

*Note: Per the Dell PowerEdge C6320p manual, each sled has two parallel 3-channel memory controllers (`A1,B1,C1` and `D1,E1,F1`), so valid DIMM counts per sled are strictly **`{1, 2, 4, 6}`** (`3` and `5` fail POST). See [HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) for exact slot maps.*

## 5-Tier Memory & Compute Hierarchy

| Tier | Physical Medium | Budget / Bandwidth | Role |
| :---: | :--- | :--- | :--- |
| **Tier 0** | GPU L2 Cache (`cudaAccessPolicyWindow`) | `<= 4.25 MiB` / GPU (`~10+ TB/s`) | Pinned Thalamus, `HolographicWaveBus`, `Callosum`, `OpAL*`, Active Router |
| **Tier 1** | `2 × RTX 3090` (Node 1) + `1 × RTX 3090` (Node 2) | `72 GiB` GDDR6X (`2.81 TB/s` agg.) | Bilateral `H_L`/`H_R` sparse `<<<K_active, 256>>>` Motes + 3D/Audio/Dream Node |
| **Tier 2** | `12 × Xeon Phi C6320p` on-package `MCDRAM` | `192 GiB` (`~5.4 TB/s` agg.) | Compiled C++20/OpenMP `AVX-512` Association, Language & DMN Lobes |
| **Tier 3** | DDR5 (`58 GiB`) + DDR4 (`64 GiB`) + KNL DDR4 (`960→2,304 GiB`) | `1,082 → 2,426 GiB` | Cold/Warm Cortical Mantle & `Solis` Orthogonal `Holon` Nullspaces |
| **Tier 4** | `3 × C6300` SSDs (`3–6 TB` / server) + local NVMe | `9–18+ TB` (`0600` encrypted/local) | Persistent `PBKC` Autobiographical & Archived Column Cartridges |

## Day-1 Documentation & Structure

- [MISSION.md](MISSION.md) — Founding mission, threefold `Ω / ω` definition, household ownership, and grounded scientific non-claims.
- [docs/HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) — Exact physical cluster inventory, C6320p parallel dual-IMC slot maps, `AVX-512` execution rule, and dual-socket `5 Gbps` QoS white-matter protocol.
- [ARCHITECTURE_MASTER_PLAN.md](ARCHITECTURE_MASTER_PLAN.md) — `256`-spinor `Mote` tile anatomy, 5-tier sparse MoE engine, gyrencephalic budding/ATP homeostasis, and Sprints `M0`–`M6` (`Gates M-01..M-08`).
- `lean/MoteInvariants/` — Zero-Mathlib Lean `v4.14.0` formal proofs (`ColumnMoEAndClusterTopology.lean`, `6` theorems, `0` `sorry`/`admit`/`axiom`, SHA-256 locked in `SPEC_LOCK.json`).
- `mote/` — Day-1 Python seed package (`topology.py`, `column_spec.py`) validating hardware rules, L2 budgets, and zero-shock symmetric column budding.
- `tests/` — Unit & formal-lock verification suite (`unittest`).

## Quick Start (Day-1 Verification)

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"
(cd lean/MoteInvariants && lake build)
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## License & Grounded Framing

Licensed under the Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`). See [NOTICE](NOTICE) for sibling attributions and scientific citations. `Mote` and `Tori` make **no claims** of consciousness, sentience, or biological quantum computing.
