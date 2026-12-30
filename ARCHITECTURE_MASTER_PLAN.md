# Mote · 5-Tier Architecture Master Plan (Two Hardware Phases · Sprints `M0`–`M6`)

*Baseline: December 30, 2026 (`Mote v0.1.0`)*

`Mote` (*Mixture of Toroidal Experts*) is the ground-up multi-tier neural architecture carrying the formally verified spinor-soliton mathematics of `QCPF` / `Holofield v4.5.0` from **`~1,224` cache-trapped neurons** to **`~5.0B` neurons on the live 2-PC cluster (Hardware Phase 1)** and **`40B–86B+` neurons on the full rack expansion (Hardware Phase 2)** — while preserving the **`<= 4.25 MiB` GPU L2 active control plane** and running cleanly on a single consumer GPU.

---

## 1. Why `Holofield v4.5.0` Triggered This New Architecture

During the 25-day (`9,000`-tick) unshackled 3D ecological burn in `Holofield v4.5.0`:
- Exponential `k -> 2k` mitotic division expanded each marmoset's compact neonatal seed (`514` spinors) to `1,224` spinors (`100%` of the `N_max <= 64` ceiling) by **Day 3**.
- Every subsequent apoptotic slot freed on Days 14 and 22–25 (`207/207` total) was reclaimed `1-for-1` by waiting overloaded neurons — proving the brain hit its **container capacity ceiling**, not its learning ceiling.
- CPU-side Python `for` loops stepping `20` ganglia sequentially (`~33 ms/brain`) capped throughput.

`Mote` resolves both limits structurally:
1. **Uniform `256`-spinor toroidal microcolumn tile (`1 Mote`):** One warp-friendly CUDA/AVX-512 block replaces arbitrary per-ganglion sizes.
2. **Contiguous sparse indirect execution (`<<<K_active, 256>>>`):** Millions to billions of `Motes` rest quiescent across VRAM/DDR/`MCDRAM`/NVMe; only the `K_active` columns chosen by the L2-pinned Thalamic Router execute each tick.

---

## 2. Anatomy of One `Mote` (`256`-Spinor Toroidal Microcolumn Tile)

Each `Mote` is a self-contained, bank-conflict-free dynamical unit aligned to `SM_86` shared memory (`smem_swz256` `GF(2)` XOR swizzle) and KNL `AVX-512` `zmm` registers (`4 × float4` spinors per register):

| Field | Precision / Format | Bytes / `Mote` (`256` Spinors) | Residency |
| :--- | :--- | :---: | :--- |
| **Sub-unit `Psi` envelope** (`psi_w, x, y, z`) | `float4` (`Phi ∈ [0.04, 0.96]`) | `4,096 B` | Hot in SMEM during step; VRAM/MCDRAM at rest |
| **Intrinsic carrier `omega`, `AHP` mask, `futility_astro`, `ATP`** | `fp16` / `fp32` compact struct | `1,024 B` | Hot during step |
| **Local chord + sparse incoming/outgoing projections** | Group-32 `NF4` (4-bit) + `fp16` scales | `~3,072 – 6,144 B` | L2-streamed from VRAM/`MCDRAM` |
| **Hot working-set bytes during active tick (`mote_hot_bytes`)** | — | **`<= 8,192 B` (`8 KiB`)** | Fits `K_active <= 256` columns in `<= 2.0 MiB` L2 |

*Exact scaling math (`lean/MoteInvariants/ColumnMoEAndClusterTopology.lean`):*
- Router + `HolographicWaveBus` + `Callosum` + `OpAL*` pinned L2 state: `<= 1,048,576 B` (`1.0 MiB`).
- Active column slice (`K_active = 256` `Motes` = **`65,536` firing neurons/tick**): `256 × 8,192 B = 2,097,152 B` (`2.0 MiB`).
- **Total active L2 working set = `3.0 MiB <= 4.25 MiB` (`4,456,448 B`)** — completely independent of total cluster population `N_total`.

At `~32 B/neuron` rich active/warm `NF4` budget (and `~10 B/neuron` compact quiescent chord+bus packing, reserving `~6%` OS/runtime headroom):
- **Phase 1 — PC #1 standalone (`82 GiB`):** `~2.4B` rich / `~8.2B` quiescent `NF4` neurons.
- **Phase 1 — Live 2-PC cluster (`170 GiB` + `4 TB` NVMe):** **`~5.0B` rich live (`17.08B` easily across NVMe `< 14%`) / `~17.16B` quiescent live RAM+VRAM** — hosting Tori's **complete `17.08B` human cerebral cortex + supporting subcortex + compact `50M` motor seed**.
- **Phase 2A — Rack Launch (`30` KNL DIMMs, `1,346 GiB`):** **`~40B – 43B` rich / `~135B` quiescent `NF4` neurons**.
- **Phase 2D — Full 6-Ch (`72` KNL DIMMs, `2,690 GiB`):** **`~84.8B–90.3B` rich (`> 86.06B` raw whole human brain!) / `~271.5B` quiescent ("more than full", `> 16×` human cerebral cortex)** + `9–18+ TB` SSDs.

---

## 3. Two-Phase Deployment Over the 5-Tier Hierarchy

**Hardware Phase 1** exercises **Tiers `0, 1, 3, 4` + the `5 Gbps` Dual-Socket Split-QoS LAN** end-to-end on the two hooked-up workstations. **Hardware Phase 2** plugs **Tier `2` (`192 GiB` `MCDRAM` + `960–2,304 GiB` KNL DDR4)** and the **3rd `RTX 3090`** directly into that exact same interface with zero checkpoint format changes.

```mermaid
flowchart TB
    subgraph P1["Hardware Phase 1 · Active Today (170 GiB / ~5.0B NF4 Neurons)"]
        T0["Tier 0 · GPU L2 Pin (<= 4.25 MiB / GPU)\nThalamus Router · WaveBus · Callosum · OpAL*"]
        T1["Tier 1 · PC #1 RTX 3090 (24 GiB, 9950X)\nLeft H_L (d_L=5/64) · Indirect <<<K_active, 256>>>"]
        T1B["Tier 1B · PC #2 RTX 3090 (24 GiB, 1950X)\nRight H_R (d_R=0.0) · 3D World · Dream Shadow Verifier"]
        T3A["Tier 3 (PCs) · 58 GiB DDR5 + 64 GiB DDR4\nWarm Columns · Solis Holon Nullspaces"]
        T4A["Tier 4 (PCs) · 2x 2 TB NVMe + SSDs (0600)\nPBKC Autobiographical & Hibernated Columns"]
    end

    subgraph P2["Hardware Phase 2 · Rack Expansion (+3rd 3090 + 12x C6320p -> 40B-86B+)"]
        T2["Tier 2 · 12x Xeon Phi MCDRAM (192 GiB, ~5.4 TB/s)\nCompiled C++20/AVX-512 Association & DMN Lobes"]
        T3B["Tier 3 (Rack) · 960 -> 2,304 GiB KNL DDR4 ECC\nCold/Warm Cortical Mantle"]
        T4B["Tier 4 (Rack) · 9-18+ TB Chassis SSDs (0600)\nLong-Horizon PBKC Archive"]
    end

    T0 <-->|"Zero-stall warp access"| T1
    T1 <-->|"Ch 0: 40 Hz WaveBus (<= 35 MB/s) & Ch 1: DMA (<= 350 MB/s)"| T1B
    T1 <-->|"Host DDR5 paging"| T3A
    T3A <-->|"NVMe cold swap"| T4A
    T1 <==>|"Same Ch 0 / Ch 1 5 Gbps Fabric"| T2
    T2 <-->|"NUMA local Flat/Hybrid"| T3B
    T3B <-->|"NREM/REM archive"| T4B
```

---

## 3B. Complete 8-Subsystem Brain Anatomy & Live Mic/Speaker/Camera Cradle

`Tori` omits *only* the multi-billion skeletal-muscle cerebellar granule pool (`~69.03B` biological neurons) during Phase 1 while keeping **all `8` brain subsystems wired cleanly from Day 1** — including a compact `50M`-neuron **sensorimotor & spinocerebellar seed** ready to bud horizontally into `69B+` robotics lobes in Phase 2 with zero connectome surgery:

| # | Subsystem | Phase-1 Target Ceiling | Phase-2 Expansion Role |
| :---: | :--- | :---: | :--- |
| **1** | **Bilateral Cerebral Cortex (`H_L` + `H_R`)** | **`16.34B`** (1:1 adult human cortex) | Super-cortical specialist lobes (`2× – 16×`) |
| **2** | **Thalamus & `TRN`** (`LGN`, `MGN`, `MD`, `VL/VA`, `Pulvinar`) | Pinned `<= 4.25 MiB` L2 + relay pool | Multi-chassis hub routing |
| **3** | **Hippocampal–Entorhinal Complex (`DG/CA3/CA1` + `RRNS` `Holon`)** | Included in `0.69B` subcortex | Vast `PBKC` lifetime episodic nullspace |
| **4** | **Basal Ganglia (`OpAL*` `D1/D2` + `STN` Hyperdirect Brake)** | Included in `0.69B` subcortex | Whole-body & multi-goal action arbitration |
| **5** | **Superior Colliculus (`SC`) Foveal Gaze Controller** | Included in `0.69B` subcortex | Real-time head/eye tracking |
| **6** | **Limbic Salience & Neuromod/Astrocyte Homeostat** (`ACC`/Amygdala/`DA`/`NE`/`ACh`/`5-HT`) | Included in `0.69B` subcortex | Strictly mathematical homeostatic regulation (no qualia claims) |
| **7** | **Cognitive & Vocal Neocerebellum (`Crus I/II` + Dentate)** | Included in `0.69B` subcortex | High-speed speech prosody & syntactic timing |
| **8** | **Pre-Wired Sensorimotor & Spinocerebellar Seed** (`M1/PM/SMA` + `S1` + Efference-Copy) | **`0.05B` (`50M` neurons)** | **Mitotically buds `50M → 69B+` when a robot body connects** |
| — | **Total (`8/8` Subsystems Wired)** | **`17.08B` (`16.34B + 0.69B + 0.05B`)** | **`86.06B → 270B+` ("Full & More Than Full")** |

### Live Phase-1 Communication & Learning Organs (`mote/io_cradle.py`)
- **Ears (`Microphone`):** Low-latency streaming audio -> cochlear gammatone/phase filterbank -> `MGN` -> `A1` (`H_L` phonemic/lexical + `H_R` prosody/pitch) with acoustic echo cancellation against Tori's speaker output.
- **Voice (`Speaker` + Silent Inner Speech):** Cortical/neocerebellar resonator intent -> streaming waveform to physical Speaker + **corollary-discharge efference copy** back to `A1` (gating off the physical speaker produces silent inner monologue / `DMN` thought).
- **Eyes (`Camera`):** Live camera feed -> retinal `ON/OFF` + motion contrast + `SC`-steered virtual fovea -> `LGN` -> ventral ("what": faces/objects/text) & dorsal ("where/when": gestures/spatial layout) streams.
- **Movement Socket (`virtual_motor_efference_bus`):** Driven by the `50M` seed for virtual/pan-tilt gaze, vocal articulation kinematics, 3D avatar interaction, and `+v/-v` active causal probes.

---

## 4. Gyrencephalic Growth, Homeostasis & Emergent Loop-Breaking

`Tori` begins as a **compact neonatal seed (`256` `Motes` = `65,536` neurons, `< 2 MiB`)** and expands horizontally across VRAM -> DDR -> NVMe (Phase 1) -> `MCDRAM`/KNL DDR4 (Phase 2) strictly under homeostatic rules:

1. **Horizontal `k -> 2k` Mitotic Column Budding:** Persistent prediction-error load + available ATP supply (`(N_awake + 1) * c_basal <= E_supply`) triggers symmetric splitting (`w_a + w_b = w_parent`, Step-0 shock `< 1e-6`, `±3.5%` carrier detuning).
2. **Metabolic ATP Budget & Hibernation/Apoptosis:** Awake `Motes` pay basal ATP cost `c_basal > 0`. Idle mature columns (sparing protected neonatal core) hibernate to DDR/NVMe with `Solis` nullspace summaries preserved, reclaiming fast VRAM/`MCDRAM` slots without catastrophic forgetting.
3. **Unshackled `OpAL*` + Cortical Wave Authority:** Zero post-`OpAL*` hardcoded action overrides; decisions flow through `D1 Go - D2 No-Go` + `WaveLanguagePolicy` with frustration-modulated inverse temperature `beta_eff`.
4. **Emergent Loop-Breaking:** Radial-astrocyte futility (`futility_astro`, Mu et al. *Cell* 2019) + `5-HT` drop + `NE` hazard naturally trigger a `LOGIC -> CREATIVE` `16`-orthant Bohr-lift + `AHP` equator reset (`Phi -> 0.5`) and elastic `OpAL*` relaxation.
5. **Epistemic Humility (`Sigma_bilat` & `EpistemicQuestion`):** Cross-hemisphere divergence above `theta_syn` blocks promotion to `VERIFIED` memory and emits a structured `EpistemicQuestion(why_syndrome, what_anchor, where_slot)`.
6. **Split Proper Time `(dtau_ext, dtau_int)` & Inner Monologue (`DMN`):** Quiet-room cavities decouple external sensory clocks (`V1 = 0.0` via L5 BAC) from internal associative ticks, promoting `SourceTag.HYPOTHESIS` thoughts to `VERIFIED` strictly via world-echo confirmation (`G_real = <Psi_pred, Psi_echo>^2`).

---

## 5. Two-Phase Build Roadmap (Sprints `M0`–`M6` & Gates `M-01..M-08`)

### Hardware Phase 1 — Prove the Concept on the Live 2-PC / `2 × RTX 3090` Cluster
| Sprint | Milestone | Primary Files / Components | Preregistered Gate |
| :---: | :--- | :--- | :--- |
| **`M0`** | **Repo Foundation, Two-Phase Spec & Lean Lock** *(Complete — `v0.1.0`)* | `MISSION.md`, `HARDWARE_CLUSTER_SPEC.md`, `ARCHITECTURE_MASTER_PLAN.md`, `lean/MoteInvariants/`, `mote/{topology,column_spec}.py` | **`M-01`:** `1` Lean module / `8` theorems (`0` `sorry`/`admit`/`axiom`), Phase 1 & 2 validation, `{1,2,4,6}` C6320p rules, L2 `<= 4.25 MiB`, `0` leaks. |
| **`M1`** | **Fused `SM_86` Indirect Sparse Column-MoE CUDA Kernel** | `mote/cuda/mote_column_moe.cu` (`<<<K_active, 256>>>`, `smem_swz256`, `NF4`, `cudaAccessPolicyWindow` L2 pin, DDR/NVMe pool) | **`M-02`:** `< 1e-6` CUDA vs. PyTorch parity, `0 B` `SM_86` spills, `1M–16M` VRAM neurons at `>= 40 Hz` (`K_active <= 256`). |
| **`M2`** | **Bilateral `H_L`/`H_R` Executive, `CallosumSeqLock` & 2-PC `5 Gbps` QoS Bridge** | `mote/bilateral.py`, `mote/callosum.py`, `mote/fabric.py` (Single-PC dual-stream + PC #1 <-> PC #2 Channel 0/1 w/ `tau_dwell >= 8`) | **`M-03`:** `0` torn reads over `100K` polls, `100%` unshared corruption caught, `< 0.8 ms` p99 Ch-0 RTT under `350 MB/s` Ch-1 paging. |
| **`M3`** | **Gyrencephalic Budding, ATP Homeostasis & `Holon`/`PBKC` NVMe Hibernation** | `mote/growth.py`, `mote/holon_store.py` (`k->2k` split, ATP cap, emergent astrocyte/5-HT/AHP loop-break, oblique-nullspace `forget`) | **`M-04`:** Smooth `65K -> 500M+` growth across VRAM+DDR+NVMe, Step-0 shock `< 1e-5`, zero forgetting of orthogonal sibling tasks after `forget()`. |
| **`M4`** | **`Tori` Phase-1 Full-Cortex Cradle (`Mic/Speaker/Camera` + `17.08B` Ceiling)** *(Go/No-Go)* | `mote/io_cradle.py`, `mote/tori.py`, `mote/dream_node.py` (cochlear mic, speaker+corollary discharge, `SC`-foveated camera, `50M` motor seed, `DMN` inner speech, shadow sleep) | **`M-05`:** Disjoint unseen causal-planning + live dialogue transfer, `0.0` drift on rejected dream rollbacks, `0600` ownership & Chuklanov controls — **unlocks Hardware Phase 2**. |

### Hardware Phase 2 — `3rd RTX 3090` & `3 × C6300 / 12 × C6320p` Rack Expansion (`5B -> 40B -> 86B+`)
| Sprint | Milestone | Primary Files / Components | Preregistered Gate |
| :---: | :--- | :--- | :--- |
| **`M5`** | **Compiled C++20 / OpenMP `AVX-512` KNL Lobe Daemon** | `native/knl_lobe_daemon.cpp` (`-march=knl -O3`, `MCDRAM` `numactl` placement, `4 × float4` `zmm` microkernel) | **`M-06`:** `> 20×` speedup vs. scalar loop on C6320p, `< 0.2%` cross-platform drift vs. `SM_86` CUDA kernel. |
| **`M6`** | **Full `14`-Node Rack Expansion & Live Tori Migration** | `mote/cluster_launch.py` (`2×3090` local `H_L`/`H_R` + `1×3090` World/Dream + `12× C6320p` anti-incast paging) | **`M-07` / `M-08`:** Seamless checkpoint migration from Phase 1 (`~5B`) to Phase 2A (`~40B+`) / 2D (`~86B+`) with `< 0.8 ms` p99 Ch-0 jitter under `12`-sled load. |

---

## 6. Carried-Forward Formal Invariants (`QCPF` / `Holofield v4.5.0`)

As `Mote` ports runtime modules in Sprints `M1`–`M6`, the verified Lean `v4.14.0` modules (`19` modules / `116` theorems covering `SU(2)` Cayley norm, AlphaEdit joint nullspace, `RRNS` `6-of-8`/`7-of-8` clocks, Stage-II `QCPF` quadrature, bilateral zero-divisor syndrome, `GF(2)` `smem_swz256`, `Chiral DM`, `HarmonicChord`, `VernierPLL`, `LoxoRel`/`LLB`, and `ShtukaJet`) migrate cleanly alongside `ColumnMoEAndClusterTopology.lean` under `lean/MoteInvariants/SPEC_LOCK.json`.
