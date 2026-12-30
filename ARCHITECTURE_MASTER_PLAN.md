# Mote · 5-Tier Architecture Master Plan (`Tori` Sprints `M0`–`M6`)

*Baseline: December 30, 2026 (`Mote v0.1.0`)*

`Mote` (*Mixture of Toroidal Experts*) is the ground-up multi-tier neural architecture designed to carry the formally verified spinor-soliton mathematics of `QCPF` / `Holofield v4.5.0` from **`~1,224` cache-trapped neurons** to **`40B–86B+` growing cortical neurons** across the cluster documented in [HARDWARE_CLUSTER_SPEC.md](docs/HARDWARE_CLUSTER_SPEC.md) — while preserving the **`<= 4.25 MiB` GPU L2 active control plane** and running cleanly on a single consumer GPU.

---

## 1. Why `Holofield v4.5.0` Triggered This New Architecture

During the 25-day (`9,000`-tick) unshackled 3D ecological burn in `Holofield v4.5.0`:
- Exponential `k -> 2k` mitotic division expanded each marmoset's compact neonatal seed (`514` spinors) to `1,224` spinors (`100%` of the `N_max <= 64` ceiling) by **Day 3**.
- Every subsequent apoptotic slot freed on Days 14 and 22–25 (`207/207` total) was reclaimed `1-for-1` by waiting overloaded neurons — clear empirical proof that the brain hit its **container capacity ceiling**, not its learning ceiling.
- CPU-side Python `for` loops stepping `20` ganglia sequentially (`~33 ms/brain`) capped throughput.

`Mote` resolves both limits structurally:
1. **Uniform `256`-spinor toroidal microcolumn tile (`1 Mote`):** One warp-friendly CUDA/AVX-512 block replaces arbitrary per-ganglion sizes.
2. **Contiguous sparse indirect execution (`<<<K_active, 256>>>`):** Millions to billions of `Motes` sit quiescent in VRAM/`MCDRAM`/DDR4/SSD; only the `K_active` columns selected by the L2-pinned Thalamic Router wake up each tick.

---

## 2. Anatomy of One `Mote` (`256`-Spinor Toroidal Microcolumn Tile)

Each `Mote` is a self-contained, bank-conflict-free dynamical unit aligned to `SM_86` shared memory (`smem_swz256` `GF(2)` XOR swizzle) and KNL `AVX-512` `zmm` registers (`4 × float4` spinors per register):

| Field | Precision / Format | Bytes / `Mote` (`256` Spinors) | Residency |
| :--- | :--- | :---: | :--- |
| **Sub-unit `Psi` envelope** (`psi_w, x, y, z`) | `float4` (`Phi ∈ [0.04, 0.96]`) | `4,096 B` | Hot in SMEM during step; VRAM/MCDRAM at rest |
| **Intrinsic carrier `omega`, `AHP` mask, `futility_astro`, `ATP`** | `fp16` / `fp32` compact struct | `1,024 B` | Hot during step |
| **Local chord + sparse incoming/outgoing projections** | Group-32 `NF4` (4-bit) + `fp16` scales | `~3,072 – 6,144 B` | L2-streamed from VRAM/`MCDRAM` |
| **Hot working-set bytes during active tick (`mote_hot_bytes`)** | — | **`<= 8,192 B` (`8 KiB`)** | Fits `K_active <= 256` columns in `<= 2.0 MiB` L2! |

*Exact scaling math (`lean/MoteInvariants/ColumnMoEAndClusterTopology.lean`):*
- Router + `HolographicWaveBus` + `Callosum` + `OpAL*` pinned L2 state: `<= 1,048,576 B` (`1.0 MiB`).
- Active column slice (`K_active = 256` `Motes` = **`65,536` firing neurons/tick**): `256 × 8,192 B = 2,097,152 B` (`2.0 MiB`).
- **Total active L2 working set = `3.0 MiB <= 4.25 MiB` (`4,456,448 B`)** — completely independent of whether total cluster population `N_total` is `4,096` `Motes` (`1M` neurons) or **`167,772,160` `Motes` (`42.9B` neurons)**.

At `~32 B/neuron` total footprint (including synaptic fan-in, scales, routing metadata, and `Holon` nullspace pointers):
- `1 GiB` holds **`~33.5M` `NF4` neurons** (`~131,072` `Motes`).
- `48 GiB` Dual-3090 VRAM (Node 1) holds **`~1.5B` live awake cortical neurons** (surpassing a tufted capuchin/raven cortex).
- `192 GiB` KNL `MCDRAM` holds **`~6.0B` fast HBM-class neurons** (nearly matching chimpanzee cortex `~6.2B`).
- **`1,346 GiB` cluster today (`30` DIMMs) holds `~40B–43B` `NF4` neurons (`~2.5×` human `16.3B` cerebral cortex).**
- **`2,690 GiB` cluster (`72` DIMMs) holds `~86B–95B` `NF4` neurons (`1:1` whole human brain parity).**

---

## 3. The 5-Tier Memory & Execution Hierarchy

```mermaid
flowchart TB
    T0["Tier 0 · GPU L2 Pin (<= 4.25 MiB / GPU)\nThalamus Router · WaveBus · Callosum · OpAL*"]
    T1["Tier 1 · Dual RTX 3090 VRAM (48 GiB Node 1)\nLeft H_L (d_L=5/64) <-> Right H_R (d_R=0.0)\nSparse <<<K_active, 256>>> Indirect Launch"]
    T1B["Node 2 · RTX 3090 (24 GiB) + 1950X\n3D World · Stereo Vision/Audio · Dream Shadow Verifier"]
    T2["Tier 2 · 12x Xeon Phi C6320p MCDRAM (192 GiB, ~5.4 TB/s)\nCompiled C++20/AVX-512 Association, Language & DMN Lobes"]
    T3["Tier 3 · System DDR5/DDR4 Mantle (1,082 -> 2,426 GiB)\nWarm/Cold Cortical Columns · Solis Holon Nullspaces"]
    T4["Tier 4 · Persistent SSD Archive (9-18+ TB, 0600)\nPBKC Autobiographical & Archived Column Cartridges"]

    T0 <-->|"Zero-stall warp access"| T1
    T1 <-->|"Channel 0: 40 Hz WaveBus (<= 35 MB/s, < 0.8 ms)"| T1B
    T1 <-->|"Channel 0: SU(2) waves + Sigma_bilat"| T2
    T2 <-->|"Channel 1: Paced DMA (<= 350 MB/s, tau_dwell>=8)"| T1
    T2 <-->|"NUMA local Flat/Hybrid"| T3
    T3 <-->|"NREM/REM consolidation & PBKC paging"| T4
```

---

## 4. Gyrencephalic Growth, Homeostasis & Emergent Loop-Breaking

`Tori` begins as a **tiny, inspectable neonatal seed (`256` `Motes` = `65,536` neurons, `< 2 MiB`)** and expands horizontally across VRAM -> `MCDRAM` -> DDR4/DDR5 strictly as experience demands — never bypassing homeostatic laws:

1. **Horizontal `k -> 2k` Mitotic Column Budding:** When a `Mote`'s prediction-error load / gradient variance stays persistently elevated over a maturation window AND basal ATP supply allows (`(N_awake + 1) * c_basal <= E_supply`), it splits into two daughter `Motes` (`a, b`) with:
   - Exact Step-0 wave readout invariance (`w_a + w_b = w_parent`, shock `< 1e-6`, proven in Lean),
   - `±3.5%` intrinsic carrier frequency (`omega_i`) & incoming-phase symmetry breaking so daughters specialize naturally.
2. **Metabolic ATP Budget & Apoptosis/Hibernation:** Every awake `Mote` pays basal metabolic cost `c_basal > 0` per tick. Idle mature columns (excluding protected neonatal core columns) first transition to **hibernation** (paged to Tier 3 DDR4 / Tier 4 SSD with `Solis` nullspace summary retained) and, if unreferenced across multiple sleep cycles, undergo safe **apoptosis** — freeing fast VRAM/`MCDRAM` slots without catastrophic forgetting.
3. **Unshackled `OpAL*` + Cortical Wave Authority:** No post-`OpAL*` hardcoded action overrides. All decisions flow through asymmetric `D1 Go - D2 No-Go` gating modulated by cortical `WaveLanguagePolicy` and frustration-scaled inverse temperature `beta_eff`.
4. **Emergent Loop-Breaking:** Sustained action futility accumulates in radial-astrocyte traces (`futility_astro`, Mu et al. *Cell* 2019), depressing `5-HT` and elevating `NE` hazard -> naturally triggering a `LOGIC -> CREATIVE` `16`-orthant Clifford-torus Bohr-lift + brief quiescent `AHP` equator reset (`Phi -> 0.5`) and `OpAL*` elastic relaxation back toward baseline.
5. **Epistemic Humility (`Sigma_bilat` & `EpistemicQuestion`):** Whenever `H_L` (`cuda:0`) and `H_R` (`cuda:1`) diverge above `theta_syn` (catching `16D` zero-divisor blindspots or conflicting sensory interpretations), `Tori` blocks unverified promotion to `VERIFIED` memory and emits a structured `EpistemicQuestion(why_syndrome, what_anchor, where_slot)`.
6. **Split Proper Time `(dtau_ext, dtau_int)` & Inner Monologue (`DMN`):** Quiet-room reflective cavities decouple external sensory clocks (`V1 = 0.0` via L5 BAC gating) from internal associative ticks, generating `SourceTag.HYPOTHESIS` thoughts that promote to `VERIFIED` strictly via world-echo confirmation (`G_real = <Psi_pred, Psi_echo>^2`).

---

## 5. Sequential Build Roadmap (Sprints `M0`–`M6` & Gates `M-01..M-08`)

| Sprint | Milestone | Primary Files / Components | Preregistered Gate |
| :---: | :--- | :--- | :--- |
| **`M0`** | **Repo Foundation, Hardware Spec & Lean Lock** *(Complete — `v0.1.0`)* | `MISSION.md`, `HARDWARE_CLUSTER_SPEC.md`, `ARCHITECTURE_MASTER_PLAN.md`, `lean/MoteInvariants/`, `mote/{topology,column_spec}.py` | **`M-01`:** `1` Lean module / `6` theorems (`0` `sorry`/`admit`/`axiom`), `{1,2,4,6}` C6320p validation, L2 bound `<= 4.25 MiB`, `0` hygiene leaks. |
| **`M1`** | **Fused `SM_86` Indirect Sparse Column-MoE CUDA Kernel** | `mote/cuda/mote_column_moe.cu` (`<<<K_active, 256>>>`, `smem_swz256`, `NF4` decode, `cudaAccessPolicyWindow` L2 pin, `0 B` spills) | **`M-02`:** `< 1e-6` CUDA vs. PyTorch parity, `0 B` `SM_86` spills, `1M–16M` VRAM neurons stepped at `>= 40 Hz` (`K_active <= 256`). |
| **`M2`** | **Bilateral Dual-3090 `H_L`/`H_R` Executive & `CallosumSeqLock`** | `mote/bilateral.py`, `mote/callosum.py` (`cuda:0` `d_L=5/64` <-> `cuda:1` `d_R=0.0`, `Sigma_bilat`, `EpistemicQuestion`) | **`M-03`:** `0` torn reads over `100K` polls, `100%` planted unshared corruption caught, `< 0.5 ms` P2P callosal wave exchange. |
| **`M3`** | **Gyrencephalic Budding, ATP Homeostasis & `Holon` Hibernation** | `mote/growth.py`, `mote/holon_store.py` (column `k->2k` split, ATP cap, hibernation/apoptosis, oblique-nullspace `forget`) | **`M-04`:** Neonatal `65K -> 10M+` smooth growth, Step-0 shock `< 1e-5`, zero forgetting of orthogonal sibling tasks after `forget()`. |
| **`M4`** | **Compiled C++20 / OpenMP `AVX-512` KNL Lobe Daemon** | `native/knl_lobe_daemon.cpp` (`-march=knl -O3`, `MCDRAM` `numactl` placement, `4 × float4` `zmm` microkernel) | **`M-05`:** Verified `> 20×` speedup vs. scalar loop on C6320p, `< 0.2%` cross-platform numerical drift vs. `SM_86` CUDA kernel. |
| **`M5`** | **Dual-Socket `5 Gbps` QoS Fabric & Node-2 Sensory/Dream Bridge** | `mote/fabric.py` (Channel 0 `DSCP EF` WaveBus + Channel 1 `<= 350 MB/s` token-bucket DMA + `tau_dwell >= 8`) | **`M-06`:** `< 0.8 ms` p99 Channel-0 phase jitter under saturated `350 MB/s` Channel-1 column paging across all `12` KNL sleds. |
| **`M6`** | **Tori Developmental Cradle (Language, Temporal Planning & Shadow Sleep)** | `mote/tori.py`, `mote/dream_node.py` (split proper time `DMN`, grounded voice/vision dialogue, `RRNS` autobiography, NREM/REM promotion gate) | **`M-07` / `M-08`:** Disjoint unseen causal-planning + dialogue transfer, `0.0` drift on rejected dream rollbacks, `100%` `0600` local ownership & Chuklanov de-quantization controls. |

---

## 6. Carried-Forward Formal Invariants (`QCPF` / `Holofield v4.5.0`)

As `Mote` ports runtime modules in Sprints `M1`–`M6`, the corresponding verified Lean `v4.14.0` modules (`19` modules / `116` theorems covering `SU(2)` Cayley norm, Joint Nullspace / AlphaEdit, `RRNS` `6-of-8`/`7-of-8` clocks, Stage-II `QCPF` quadrature, bilateral zero-divisor syndrome, `GF(2)` `smem_swz256`, `Chiral DM`, `HarmonicChord`, `VernierPLL`, `LoxoRel`/`LLB`, and `ShtukaJet`) will be migrated cleanly alongside `ColumnMoEAndClusterTopology.lean` under `lean/MoteInvariants/SPEC_LOCK.json`.
