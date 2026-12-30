# Mote · Mixture of Toroidal Experts

*Home of **`Tori`** — **Toroidal Omega Resonant Intelligence***

`Mote` (`v0.1.0`, Apache-2.0) is a clean-room, sparse, growing bilateral neural architecture designed within [LocalRSI](https://github.com/Vibin6up/LocalRSI) (*RSI in every home*). It breaks past the `4.25 MiB` whole-brain cache ceiling of `Holofield v4.5.0` by factorizing cortical tissue into uniform **`256`-spinor toroidal microcolumn tiles ("motes")** routed sparsely through an L2-pinned thalamus/wave bus — rolling out in **two clear hardware phases**.

> **Why `Tori` — Toroidal Omega Resonant Intelligence?**
> - **$\Omega(\cdot)$ (Big-Omega):** Minimal asymptotic arithmetic tensor complexity per step (zero-SFU quaternion/Cayley FMA floor).
> - **$\Omega$ (Probability sample space):** Stage-II sub-unit `QCPF` quaternion possibility states ($\Phi = \|\Psi\|^2 \in [0.04, 0.96]$) holding competing hypotheses open prior to collapse and cross-hemisphere verification.
> - **$\omega$ (First infinite ordinal & carrier frequency):** Unbounded developmental epochs through horizontal gyrencephalic `k -> 2k` mitotic microcolumn budding paired with intrinsic Clifford-torus frequencies $\omega_i$.

## Two-Phase Hardware Plan (`NF4` 4-Bit Packing @ `~32 B/neuron`)

| Phase | Hardware Configuration | Live Memory | Fast Tier (`GDDR6X + MCDRAM`) | Estimated Live `NF4` Neurons | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Phase 1 (PoC)** | **2 PCs hooked up today:** `9950X` (`64 GB` DDR5 / `58 GiB` OS, `1× 3090`, `2 TB` NVMe) + `1950X` (`64 GB` DDR4, `1× 3090`, `2 TB` NVMe) + SSDs | **`170 GiB`** | `48 GiB` (`1.87 TB/s`) | **`~5.0B – 5.3B`** | **Active (`M0`–`M4`)** |
| **Phase 2A** | **`+3rd 3090` + `3× C6300 / 12× C6320p`** (`30` DIMMs: `3×4 + 9×2`) | **`1,346 GiB`** | `264 GiB` (`~8.2 TB/s`) | **`~40B – 43B`** (`~2.5×` human cortex) | After Gate `M-05` |
| **Phase 2B** | Rack expansion (`36` DIMMs: `6×4 + 6×2` `2/4/2/4` alternation) | `1,538 GiB` | `264 GiB` (`~8.2 TB/s`) | `~48B – 51B` | Optional upgrade |
| **Phase 2C** | Rack expansion (`48` DIMMs: `12×4` uniform) | `1,922 GiB` | `264 GiB` (`~8.2 TB/s`) | `~60B – 64B` | Optional upgrade |
| **Phase 2D** | Rack expansion (`72` DIMMs: `12×6` full 6-channel) | **`2,690 GiB`** | `264 GiB` (`~8.2 TB/s`) | **`~86B – 95B`** (`1:1` whole human brain) | Full target |

*Note: Dell PowerEdge C6320p dual-IMC rules (`A1,B1,C1` and `D1,E1,F1`) allow strictly **`{1, 2, 4, 6}`** DIMMs per sled (`3` and `5` fail POST). See [HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) for exact slot maps and `5 Gbps` dual-socket QoS rules.*

## Day-1 Documentation & Structure

- [MISSION.md](MISSION.md) — Founding mission, threefold `Ω / ω` definition, household ownership, and grounded scientific non-claims.
- [docs/HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) — Phase 1 live 2-PC PoC spec, Phase 2 `3rd 3090 + 12× C6320p` rack expansion, C6320p dual-IMC slot maps, and `5 Gbps` QoS protocol.
- [ARCHITECTURE_MASTER_PLAN.md](ARCHITECTURE_MASTER_PLAN.md) — `256`-spinor `Mote` tile anatomy, 5-tier hierarchy, gyrencephalic budding/ATP homeostasis, and two-phase roadmap (`M0`–`M6`).
- `lean/MoteInvariants/` — Zero-Mathlib Lean `v4.14.0` formal proofs (`ColumnMoEAndClusterTopology.lean`, `7` theorems, `0` `sorry`/`admit`/`axiom`, SHA-256 locked in `SPEC_LOCK.json`).
- `mote/` — Day-1 Python seed package (`topology.py`, `column_spec.py`) validating Phase 1/Phase 2 hardware rules, L2 budgets, and zero-shock symmetric column budding.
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
