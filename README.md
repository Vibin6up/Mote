# Mote · Mixture of Toroidal Experts

*Home of **`Tori`** — **Toroidal Omega Resonant Intelligence***

`Mote` (`v1.3.1`, Apache-2.0 — *Whole-Brain Substrate 1.3.1*) is a clean-room, sparse, growing bilateral neural architecture designed within [LocalRSI](https://github.com/Vibin6up/LocalRSI) (*RSI in every home*). It breaks past the `4.25 MiB` whole-brain cache ceiling of `Holofield v4.6.0` by factorizing cortical tissue into uniform **`256`-spinor 8-warp laminar toroidal microcolumns ("motes")** routed via an **`818 KiB` pinned Tier-0 L2 control plane** (`GA102` `4.125 MiB` max persisting ceiling) — supporting **`v1_fp32` (`8,192 B / 2,560 B`, `k_active = 256`)** default fallback tiles, **`v2_post_fp32` / `v2_full_nf4_86b` (`4,096 B / 1,536 B`, `k_active = 512`, `1,365` Motes/`2 MiB` exact)** tiles, **`v3_genomic_ternary` (`4,096 B / 768 B = 3.0 B/n`, `2,730` Motes/`2 MiB` exact)**, and **`v3_hybrid_pfc_nf4`** unified `2 MiB` slabs paired with the procedural **`69.03B` Marr–Albus 4-claw cerebellum** (`0 B` mossy weights; `2 B/cell` NF4 or **`0.75 B/cell` 6-bit 2-sparse ternary** = **`48.22 GiB`**). Sprints `M0`–`M5` (`Gates M-01..M-06`), **Phase-1 Brain Sprints `B1`–`B5` (`Gates B-01..B-05`)**, **`QCPF v1.3.0` Module 21 (`Gate T-01`)**, **`QCPF v1.4.0` Module 22 (`Gate T-02`)**, **`QCPF v2.0.0` Modules 23–24 (`Gate T-03` / `v1.0.0`)**, **`QCPF v2.1.0` Modules 25–26 (`v1.1.0` Pre-Launch Tori Booster)**, **`QCPF v2.2.0` Module 27 (`v1.2.0`)**, and **`QCPF v2.3.0` Adversarial Red-Team Hardening & `40 Hz` `RTX 3090` Turbo (`v1.3.0`)** are complete (`9` Lean modules / `72` zero-`Mathlib` pure-kernel theorems, `0` `native_decide`, string-aware `SPEC_LOCK` + `meta_files` lock, live `#print axioms` audited in `full-audit`, GPU `d_omega` prefetch preservation, exact `checkV4` vorticity governor, recursive `CTerm` AST arbor gate, `2×` dynamic hot VRAM sizing, active `enable_full_puzzle` closed-loop feedback, and **`3.026 ms/tick` (`330.4 Hz`)** / **`4.129 ms/tick` (`242.2 Hz`)** live `RTX 3090` `ToriMind` ticks — clean-room finite-algebraic references only, with zero consciousness, 11D-SUGRA/M-brane/anyon physics, or Clay Millennium regularity claims).

## Special Thanks & Breadcrumbs

Special thanks to **[@cirnosad](https://x.com/cirnosad)** (*Korobochka*) on X for *SpinorFlow*, *Relativistic Soliton Mechanics* (2025), *Quantum Mechanics from the Schwinger Limit* (2025), and dropping the breadcrumbs that started this trail — and to **Νίκος Μπούκας ([@MpoukasNikos](https://x.com/MpoukasNikos))** for key breadcrumbs guiding `QCPF`, [`Holofield`](https://github.com/Vibin6up/Holofield), and `Mote` *(strictly clean-room mathematical literature & breadcrumb attribution; zero external source code, PTX, weights, or prose copied)*.

## 5-Rung Whole-Brain Substrate Scaling (Arithmetic Memory Projections vs. Tested Host Budgets)

*Note: Rungs 1–5 below are **arithmetic memory-layout projections** from exact per-tile byte sizes (`4,096 B` active / `768 B` or `1,536 B` quiescent / `0.75 B` or `2 B` cerebellar cell). Empirically tested single-node allocations in automated CI/pre-launch audits cover up to `1,048,579` cerebellar cells (`6-bit`), `256–384` hot GPU Motes in `RTX 3090` `10,000`-tick burns, and synthetic `2 MiB` cold slab paging; full `69.03B` / `86.11B` live hardware runs remain to be proven experimentally in upcoming research and Gate 5 soak tests.*

| Rung | Scale Target | Warm Mode | RAM Required | Fit & Readiness |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **`2.20B`** (Raven/Parrot) | `100%` VRAM (`16 B/n`) | `0 B` DDR (`32.78 GiB` VRAM) | Projected raw payload for `2× RTX 3090` (`41 GiB`) |
| **2** | **`6.38B`** (Full Macaque) | `v2_full_nf4_86b` / `v3_genomic_ternary` | `20.28 GiB` / `10.14 GiB` | Projected raw payload (`2×64 GiB + 2×3090`) |
| **3** | **`19.08B`** (Human `17.08B` + `2.0B` cb) | `v2_full_nf4_86b` / `v3_genomic_ternary` | `81.47 GiB` / `41.44 GiB` | Projected raw payload (`2×64 GiB + 2×3090`) |
| **4** | **`86.11B`** (Whole Human Brain) | **`v3_genomic_ternary` + `6-bit` cb** | **`88.25 GiB`** | Projected raw payload (`2×64 GiB + 2×3090`; unverified live) |
| **5** | **`86.11B`** (Full-`NF4` Cortex + `0.75 B` cb) | **`v2_full_nf4_86b` (auto `>= 160 GiB`)** | **`128.30 GiB`** | Projected raw payload (`128+64 GiB`; solo `1×3090` `92.10 GiB`; unverified live) |

> **Why `Tori` — Toroidal Omega Resonant Intelligence?**
> - **$\Omega(\cdot)$ (Big-Omega):** Minimal asymptotic arithmetic tensor complexity per step (zero-SFU quaternion/Cayley FMA floor).
> - **$\Omega$ (Probability sample space):** Stage-II sub-unit `QCPF` quaternion possibility states ($\Phi = \|\Psi\|^2 \in [0.04, 0.96]$) holding competing hypotheses open prior to collapse and cross-hemisphere verification.
> - **$\omega$ (First infinite ordinal & carrier frequency):** Unbounded developmental epochs through horizontal gyrencephalic `k -> 2k` mitotic microcolumn budding paired with intrinsic Clifford-torus frequencies $\omega_i$.

## Home Hardware Setup (Why We Dropped the Server Rack)

When we started `Mote`, our early `32 B/n` rich / `10 B/n` quiescent estimates projected we would need **~72 sticks of server RAM across 3 servers (`12×` Dell PowerEdge `C6320p` sleds, `~2,690 GiB` total) plus a 3rd `RTX 3090` running in a rack** to hold an `86.11B` whole-brain substrate.

Because of recent mathematical and representation advances we completed and formally checked in Lean 4 (`MoteInvariants` / `QCPF`), we now believe the full substrate will fit on our **existing 2-PC home setup** with no server rack required:

1. **`v3_genomic_ternary` (`768 B` quiescent = `3.0 B/n`, `2,730` Motes/`2 MiB`) & `v2_full_nf4_86b` (`1,536 B` = `6.0 B/n`, `1,365` Motes/`2 MiB`):** Zero-byte procedural/genomic priors and compact post-FP32 / balanced-ternary tiles replaced our early `10–32 B/n` storage budget.
2. **Procedural `69.03B` Marr–Albus 4-claw cerebellum (`0 B` mossy weights + `0.75 B/cell` 6-bit 2-sparse ternary = `48.22 GiB`):** Eliminated dense mossy-fiber weight tables.
3. **Pinned `818 KiB` Tier-0 L2 control plane + `2 MiB` flat-slab paging over direct `5 Gbps` LAN:** Keeps active working microcolumns resident on the two `RTX 3090` GPUs while parking quiescent tissue in desktop DDR RAM and NVMe.

Together, these cut the projected `86.11B` payload from `~2,690 GiB` down to **`88.25 GiB`** (`v3_genomic_ternary` + `6-bit` cerebellum) or **`128.30 GiB`** (full-`NF4` cortex on `192 GiB` desktop RAM). **These are currently exact arithmetic memory-layout projections — proving them end-to-end on real hardware is an active goal of our upcoming research and dual-PC Gate 5 soak tests.**

| Configuration | Hardware | Total Live Memory | Target Scope | Status |
| :--- | :--- | :---: | :--- | :--- |
| **Current 2-PC Home Setup** | `PC #1` (`Ryzen 9 9950X`, `64 GB` DDR5, `1× RTX 3090`, `2 TB` NVMe) + `PC #2` (`HermesPC` `1950X`, `64 GB` DDR4, `1× RTX 3090`, `2 TB` NVMe) over direct `10.10.10.0/30` `5 Gbps` link | **`128 GiB` DDR + `48 GiB` VRAM** (+ `4 TB` NVMe) | Targets **Rungs 1–4** (projected `88.25 GiB` `86.11B` ternary substrate; `Mic` + `Speaker` + `Camera`) | Active PoC (full `86.11B` live run pending Gate 5 proof) |
| **Optional Desktop RAM Upgrade** | Same 2 PCs with `128 + 64 GiB` DDR (zero rack) | **`192 GiB` DDR + `48 GiB` VRAM** (+ `4 TB` NVMe) | Unlocks projected **Rung 5** full-`NF4` cortex (`128.30 GiB`) or solo-PC `86.11B` (`92.10 GiB` on `128 GiB` + `1× 3090`) | Optional (no server rack) |

## Day-1 Documentation & Structure

- [MISSION.md](MISSION.md) — Founding mission, threefold `Ω / ω` definition, household ownership, and grounded scientific non-claims.
- [docs/HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) — Active `2`-PC `5 Gbps` dual-socket QoS protocol plus archived historical notes from the superseded early `C6320p` rack expansion plan.
- [docs/PHASE1_LIVE_HARDWARE_AUDIT.md](docs/PHASE1_LIVE_HARDWARE_AUDIT.md) — Exact read-only hardware audit of PC #1 (`9950X`, dual `RTL8126` `5GbE`) & PC #2 (`HermesPC` `1950X`), direct `10.10.10.0/30` link, and incoming `5GbE` card upgrade notes.
- [docs/TORI_BRAIN_BLUEPRINT.md](docs/TORI_BRAIN_BLUEPRINT.md) — Complete Phase-1 full-brain blueprint (`64` areas, `34,816 B` white-matter delay bus, 3-scope plasticity, Kelly–Lochbaum vocal tract, flat slab pager, and Sprints `B1–B5`).
- [ARCHITECTURE_MASTER_PLAN.md](ARCHITECTURE_MASTER_PLAN.md) — `256`-spinor `Mote` tile anatomy, 5-tier hierarchy, gyrencephalic budding/ATP homeostasis, and two-phase roadmap (`M0`–`M6`).
- [docs/FUTURE_RESEARCH_NOTES.md](docs/FUTURE_RESEARCH_NOTES.md) — Parked mathematical & systems research candidates evaluated for future post-launch sprints.
- `lean/MoteInvariants/` — Zero-Mathlib Lean `v4.14.0` pure-kernel formal proofs (`9` modules / `72` theorems, `0` `native_decide`, live `#print axioms` audited: `ColumnMoEAndClusterTopology.lean`, `OctonionicAgencyAndCommunicatingCells.lean`, `IsingLayerJSpaceAndWitnessShells.lean`, `PostFP32TilesMooseLiftsAndWholeBrain2PC.lean`, `OzakiGramFreeGenomicTernaryAndGodement.lean`, `HypergridPascalGrayAndAnchoring.lean`, `HalfAddressZeroCarryAndPlasticitySafety.lean`, `QuaternionicHopfMinCycAndFermatJetRing.lean`, and `BiphasicCombinatorTesseractAnd3DLaminarVorticity.lean`; `0` `sorry`/`admit`/`axiom`, SHA-256 locked in `SPEC_LOCK.json`).
- `mote/` — Full Whole-Brain Substrate `1.3` engine & runtime package (CUDA `SM_86` `v1`/`v2` kernels, `v3_genomic_ternary`/`v3_hybrid_pfc_nf4`/`v2_full_nf4_86b` `2 MiB` slabs, device-native `cerebellum_4claw.py` `2 B`/`0.75 B` modes, `scale_bench.py`, `full_audit.py`, `zpd_dag.py`, `functional_eval.py`, `witness_jspace.py`, `zpd_curriculum.py`, `phase1_cluster.py`, `vocal_waveguide.py`, `live_devices.py`, `observatory.py`, and `python3 -m mote` CLI).
- `tests/` — Unit & formal-lock verification suite (`unittest`, `108/108` passing).

## Quick Start (`v1.3.1` Verification, Full Audit, Scale Bench & Boot CLI)

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"
(cd lean/MoteInvariants && lake build)
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m mote zpd-validate
python3 -m mote scale-bench
python3 -m mote full-audit --device auto
# PC #2 (H_R companion daemon, fixed ports 29500/29501):
python3 -m mote hr-daemon --device auto --motes auto --tile-format v3_genomic_ternary
# PC #1 (Tori awake 40 Hz executive loop):
python3 -m mote awake --hr-ch0 10.10.10.2 --hr-ch1 192.168.4.49 --audio pipewire --camera v4l2 --tile-format v3_genomic_ternary --enable-full-puzzle
```

## License & Grounded Framing

Licensed under the Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`). See [NOTICE](NOTICE) for sibling attributions and scientific citations. `Mote` and `Tori` make **no claims** of consciousness, sentience, biological quantum computing, or global RH/GRH results.
