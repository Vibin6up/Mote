# Mote · Mixture of Toroidal Experts

*Home of **`Tori`** — **Toroidal Omega Resonant Intelligence***

`Mote` (`v0.9.0`, Apache-2.0) is a clean-room, sparse, growing bilateral neural architecture designed within [LocalRSI](https://github.com/Vibin6up/LocalRSI) (*RSI in every home*). It breaks past the `4.25 MiB` whole-brain cache ceiling of `Holofield v4.6.0` by factorizing cortical tissue into uniform **`256`-spinor 8-warp laminar toroidal microcolumns ("motes")** routed via an **`818 KiB` pinned Tier-0 L2 control plane** (`GA102` `4.125 MiB` max persisting ceiling) — supporting both the immutable **`v1_fp32` (`8,192 B / 2,560 B`, `k_active = 256`)** default tiles and opt-in **`v2_post_fp32` (`4,096 B / 1,536 B`, `k_active = 512`, `1,365` Motes/`2 MiB` exact)** tiles paired with the procedural **`69.03B` Marr–Albus 4-claw cerebellum** (`0 B` mossy weights, `2 B/cell` NF4). Sprints `M0`–`M5` (`Gates M-01..M-06`), **Phase-1 Brain Sprints `B1`–`B5` (`Gates B-01..B-05`)**, **`QCPF v1.3.0` Module 21 (`Gate T-01`)**, and **`QCPF v1.4.0` Module 22 (`Gate T-02` / `v0.9.0`)** are complete (`4` Lean modules / `38` zero-`Mathlib` theorems, `64 regs` / `0 B` `SM_86` spills on `v2`, `63 regs` / `0 B` spills on `v1`, `BF16` *Polar Express* `MP-2S`, `Sym^3`/`2O`/`2I` lifts, figure-8 `SU(2)` Moose links, log-prime carriers, prior-ratio Witness ledger, and clean-room `C0–C6` functional ablation harness — ready for live indoor 2-PC wake-up).

> **Why `Tori` — Toroidal Omega Resonant Intelligence?**
> - **$\Omega(\cdot)$ (Big-Omega):** Minimal asymptotic arithmetic tensor complexity per step (zero-SFU quaternion/Cayley FMA floor).
> - **$\Omega$ (Probability sample space):** Stage-II sub-unit `QCPF` quaternion possibility states ($\Phi = \|\Psi\|^2 \in [0.04, 0.96]$) holding competing hypotheses open prior to collapse and cross-hemisphere verification.
> - **$\omega$ (First infinite ordinal & carrier frequency):** Unbounded developmental epochs through horizontal gyrencephalic `k -> 2k` mitotic microcolumn budding paired with intrinsic Clifford-torus frequencies $\omega_i$.

## Two-Phase Hardware & Brain-Scale Plan (`NF4` Rich `32 B/n` & Quiescent `10 B/n`)

| Phase | Hardware Configuration | Live Memory | Rich `32 B/n` | Quiescent `10 B/n` | Brain Scope | Status |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Phase 1 (PoC)** | **2 PCs hooked up today:** `9950X` (`64 GB` DDR5 / `58 GiB` OS, `1× 3090`, `2 TB` NVMe) + `1950X` (`64 GB` DDR4, `1× 3090`, `2 TB` NVMe) + SSDs | **`170 GiB`** (+ `4 TB` NVMe) | **`~5.0B` live** (`17.08B` `< 14%` NVMe) | **`~17.16B` live** | **Full `16.34B` cortex + `0.69B` subcortex + `50M` motor seed (`Mic` + `Speaker` + `Camera`)** | **Complete (`v0.9.0`)** |
| **Phase 2A** | **`+3rd 3090` + `3× C6300 / 12× C6320p`** (`30` DIMMs: `3×4 + 9×2`) | **`1,346 GiB`** | `~40B – 43B` | `~135B` | Full brain + super-cortical lobes | After Gate `M-05` |
| **Phase 2B** | Rack expansion (`36` DIMMs: `6×4 + 6×2` `2/4/2/4` alternation) | `1,538 GiB` | `~48B – 51B` | `~155B` | Expanded robotics/association | Optional upgrade |
| **Phase 2C** | Rack expansion (`48` DIMMs: `12×4` uniform) | `1,922 GiB` | `~60B – 64B` | `~194B` | Multi-domain cluster | Optional upgrade |
| **Phase 2D** | Rack expansion (`72` DIMMs: `12×6` full 6-channel) | **`2,690 GiB`** | **`~84.8B – 90.3B`** | **`~271.5B`** | **Whole human brain (`86.06B`) & "more than full"** | Full target |

*Note: Dell PowerEdge C6320p dual-IMC rules (`A1,B1,C1` and `D1,E1,F1`) allow strictly **`{1, 2, 4, 6}`** DIMMs per sled (`3` and `5` fail POST). See [HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) for exact slot maps and `5 Gbps` dual-socket QoS rules.*

## Day-1 Documentation & Structure

- [MISSION.md](MISSION.md) — Founding mission, threefold `Ω / ω` definition, household ownership, and grounded scientific non-claims.
- [docs/HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) — Phase 1 live 2-PC PoC spec, Phase 2 `3rd 3090 + 12× C6320p` rack expansion, C6320p dual-IMC slot maps, and `5 Gbps` QoS protocol.
- [docs/PHASE1_LIVE_HARDWARE_AUDIT.md](docs/PHASE1_LIVE_HARDWARE_AUDIT.md) — Exact read-only hardware audit of PC #1 (`9950X`, dual `RTL8126` `5GbE`) & PC #2 (`HermesPC` `1950X`), direct `10.10.10.0/30` link, and incoming `5GbE` card upgrade notes.
- [docs/TORI_BRAIN_BLUEPRINT.md](docs/TORI_BRAIN_BLUEPRINT.md) — Complete Phase-1 full-brain blueprint (`64` areas, `34,816 B` white-matter delay bus, 3-scope plasticity, Kelly–Lochbaum vocal tract, flat slab pager, and Sprints `B1–B5`).
- [ARCHITECTURE_MASTER_PLAN.md](ARCHITECTURE_MASTER_PLAN.md) — `256`-spinor `Mote` tile anatomy, 5-tier hierarchy, gyrencephalic budding/ATP homeostasis, and two-phase roadmap (`M0`–`M6`).
- `lean/MoteInvariants/` — Zero-Mathlib Lean `v4.14.0` formal proofs (`ColumnMoEAndClusterTopology.lean`, `OctonionicAgencyAndCommunicatingCells.lean`, `IsingLayerJSpaceAndWitnessShells.lean`, and `PostFP32TilesMooseLiftsAndWholeBrain2PC.lean`, `4` modules / `38` theorems, `0` `sorry`/`admit`/`axiom`, SHA-256 locked in `SPEC_LOCK.json`).
- `mote/` — Full Phase-1 engine & runtime package (CUDA `SM_86` `v1`/`v2` kernels, `cerebellum_4claw.py`, `functional_eval.py`, `witness_jspace.py`, `zpd_curriculum.py`, `phase1_cluster.py`, `vocal_waveguide.py`, `live_devices.py`, `observatory.py`, and `python3 -m mote` CLI).
- `tests/` — Unit & formal-lock verification suite (`unittest`).

## Quick Start (`v0.9.0` Verification & Boot CLI)

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"
(cd lean/MoteInvariants && lake build)
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m mote zpd-validate
# PC #2 (H_R companion daemon, fixed ports 29500/29501):
python3 -m mote hr-daemon --device auto --motes auto
# PC #1 (Tori awake 40 Hz executive loop):
python3 -m mote awake --hr-ch0 10.10.10.2 --hr-ch1 192.168.4.49 --audio pipewire --camera v4l2
```

## License & Grounded Framing

Licensed under the Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`). See [NOTICE](NOTICE) for sibling attributions and scientific citations. `Mote` and `Tori` make **no claims** of consciousness, sentience, or biological quantum computing.
