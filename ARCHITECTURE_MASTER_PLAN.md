# Mote · 5-Tier Architecture Master Plan (`v1.2.0` Whole-Brain Substrate 1.2)

*Baseline: December 30, 2026 (`Mote v1.2.0` — `QCPF v2.2.0` Parity, `9/72` Pure-Kernel Lean Theorems, `0` `native_decide`, Module 27 Combinator Tesseract & 3D Laminar Vorticity Governor, Full-Puzzle Integration & Audit Hardening)*

*Special thanks to **[@cirnosad](https://x.com/cirnosad)** (*Korobochka*) and **Νίκος Μπούκας ([@MpoukasNikos](https://x.com/MpoukasNikos))** for key breadcrumbs guiding `QCPF`, `Holofield`, and `Mote` (clean-room mathematical literature only; zero external code or prose copied).*

`Mote` (*Mixture of Toroidal Experts*) is the ground-up multi-tier neural architecture carrying the formally verified spinor-soliton mathematics of `QCPF` / `Holofield v4.5.0` from **`~1,224` cache-trapped neurons** to **`17.08B` full-cortex + subcortex + motor-seed neurons on the live 2-PC cluster (Hardware Phase 1)** and **`86.06B–271.5B+` neurons on the rack expansion (Hardware Phase 2)** — strictly inside the **RTX 3090 (`GA102`) hardware L2 persisting ceiling (`4.125 MiB` = `4,325,376 B`)**.

---

## 1. Why `Holofield v4.5.0` Triggered This New Architecture

During the 25-day (`9,000`-tick) unshackled 3D ecological burn in `Holofield v4.5.0`:
- Exponential `k -> 2k` mitotic division filled `100%` of the `1,224`-spinor (`N_max <= 64`) ceiling by **Day 3**; every subsequent apoptotic slot (`207/207` on Days 22–25) was immediately reclaimed `1-for-1` by waiting overloaded neurons.
- CPU-side Python `for` loops stepping `20` ganglia sequentially (`~33 ms/brain`) capped throughput.

`Mote` resolves both limits structurally via uniform **`256`-spinor 8-warp laminar toroidal microcolumns** executed sparsely (`<<<K_active, 256>>>`) with an **`818 KiB` pinned Tier-0 L2 control plane** (`3` of `16` `GA102` L2 ways, leaving `13` ways = `4.875 MiB` unpinned for active sparse column streaming).

---

## 2. Exact `Mote` Anatomy (`8`-Warp Laminar Microcircuit + `8,192 B` Hot / `2,560 B` Quiescent)

### 2.1 Zero-Divergence 8-Warp Canonical Laminar Partition (`8 × 32 = 256` Spinors, `3:1` E/I Balance)
Every `256`-spinor `Mote` aligns cleanly to `32`-spinor CUDA warps and `8-zmm` `AVX-512` tiles (`0` branch divergence):

| Warp (`Spinors`) | Laminar / Cell Role | Carrier Band | Zero-SFU Computational Role |
| :--- | :--- | :---: | :--- |
| **`W0–W1` (`0..63`)** | **`L4` Granular Input** *(swappable via 1-byte `granularity_g`)* | Crossover | Core Thalamus (`LGN`/`MGN`) & lower-area `L2/3` FF-gamma input |
| **`W2–W3` (`64..127`)** | **`L2/3` Supragranular Error** | **Fast Gamma (`ω_γ`)** | Precision-weighted mismatch -> writes Areal `FF_γ` cavity & Z-order stencil |
| **`W4` (`128..159`)** | **`L5a` IT (`16`) + `L5b` PT BAC (`16`)** | **Alpha/Beta (`ω_β`)** | In-register Larkum BAC coincidence (`l5_bac_bilinear_couple`); `L5b` ignites `GNW` |
| **`W5` (`160..191`)** | **`L6a` CT (`24`) + `L6b` Orexin (`8`)** | **Alpha/Beta (`ω_β`)** | Multiplicative thalamic/`TRN`/`L4` precision gain & arousal gating |
| **`W6` (`192..223`)** | **`PV` Fast-Spiking Basket** | **PING Gamma (`ω_γ`)** | Rational shunt `Psi_E / (1 + g_pv * E_pv)` (**replaces `LayerNorm`, `0` SFUs**) |
| **`W7` (`224..255`)** | **`SST` (`16`) + `VIP` (`16`)** | Mixed | `SST` apical/lateral decorrelation; `VIP -| SST` gates local plasticity window |

A **2-bit header archetype** switches the exact same `8,192 B` container across: `neocortex_6l`, `allocortex_hpc_dg_ca3_ca1` (3-layer sparse `DG` / `CA3` SWR / `CA1` `BTSP`), `cerebellar_feedforward_microzone` (strictly feedforward adaptive delay filter — zero ringing!), and `striatal_opal_d1_d2`.

### 2.2 Exact Binary Byte Accounting & Pure `AVX-512F` Cross-Platform `NF4` Packing
- **Active Tile (`static_assert == 8,192 B`, `32.0 B/n`):** `4,096 B` `float4` `Psi` + `1,024 B` meta (`512 B` `fp16` `omega` + `256 B` `uint8` `AHP/BTSP` + `192 B` warp stats + **`64 B` tile header** w/ Morton `z_mote_id` + `8 × uint32` long-range tracts) + **`3,072 B` Group-32 `NF4`** (local laminar + pointer-free Z-order `EDR` stencil `z_id ^ {1,2,4,8}` + rank-8 tract factors).
- **Quiescent Tile (`static_assert == 2,560 B`, `10.0 B/n`):** `1,024 B` `int8x4` resting `Psi` + `128 B` header/scales + `1,408 B` compact `NF4` chord/bus weights — **dynamic hibernate-deflate** keeps all `17.08B` Phase-1 neurons (`66.72M` `Motes` = `159.1 GiB`) simultaneously inside `159.8 GiB` usable RAM+VRAM!
- **`uint32` Lane-Interleaved `NF4` Packing (`nf4_packing_layout`):** Packs `8` nibbles/`uint32` across `16` SIMD lanes so KNL unpacks with **1-instruction pure `AVX-512F` `_mm512_permutexvar_ps` (`vpermps`)** — zero `AVX-512BW` instructions required, identical binary checkpoints across `SM_86` CUDA and Xeon Phi!
- **Two-Timescale `BF16` Awake Plasticity Overlay (`~30 MiB` VRAM):** Because `40 Hz` Hebbian/`BTSP` updates (`10⁻⁵ – 10⁻³ · scale`) vanish inside `NF4`'s `Δ_min ≈ 0.08 · scale` quantization deadzone, awake `Motes` (`<= 10,000` under basal ATP) maintain a sparse **`3,072 B/Mote` `BF16` `ΔW_fast` + eligibility overlay** (`(dequant(W_NF4) + ΔW_BF16) @ Psi`), folding `VERIFIED` deltas into `NF4` via `Solis` oblique nullspace + stochastic rounding during Down-States / NREM.
- **Opt-In `v2_post_fp32` Half-Size Tile (`4,096 B` Active / `1,536 B` Weight-Lossless Warm, `k_active = 512`):** Selecting `tile_format="v2_post_fp32"` activates `2,048 B` `BF16x4` `psi` + `1,024 B` (`24-bit` lossless `6 × NF4` + `8-bit` `d_omega`) + `1,024 B` `FP16`/`BF16` meta & 8-byte-aligned Moose link (`16 B/n`, doubling `GA102` L2 active budget to `512` Motes = `131,072` neurons/tick with NaN-safe 1-pass FMA Newton polish), and `1,536 B` warm rows packing **`1,365` Motes + `512 B` header = `2 MiB` exact** (`0` wasted bytes) — fitting `17.08B` live on existing 2 PCs and `86.06B` whole brain with the `69.03B` 4-claw cerebellum (`2 B/cell`) on upgraded 2 PCs.
- **`v3_genomic_ternary` (`768 B = 3.0 B/n`), `v3_hybrid_pfc_nf4` & `6-bit` (`0.75 B/cell`) Cerebellum (`QCPF v2.0.0` / `v2.1.0`):** `320 B` base-3 `6`-tap `10-bit` ternary deltas over deterministic `0 B` Philox `w_DNA` (device-native Half-Address Split `27 + 27` LUTs, zero `int64` division) + `384 B` `4×NF3` spinors (ULP-exact `7`-midpoint quantization, `cos > 0.985`, zero 5D broadcast) + `64 B` header pack **`2,730` Motes + `512 B` header = `2 MiB` exact**. Paired with the `6-bit` 2-sparse 4-zone cerebellar codec (`33 <= 64` states, `48.22 GiB` for `69.03B` cells), **all `86.11B` neurons fit in `88.25 GiB` RAM** on `2×64 GiB + 2×3090` (`0` swap!), **Full-`NF4` `86.11B` (`v2_full_nf4_86b`) fits in `128.28 GiB`** (auto-selected when RAM `>= 160 GiB`, e.g., `192 GiB = 128+64`), and solo single-PC `86.11B` runs on `128 GiB` `6upLabs PC`.
- **Pre-Launch Booster (`v1.1.0` / `QCPF v2.1.0` Modules 25–26, clean-room CQTS `CC0-1.0` / arXiv finite-algebraic references only):** Zero-carry unsigned `{0, 1, 2}` ternary MAC (`16,384`-MAC `INT32` `L1` guard), `Start-Frozen` regulated-adapter `T_eta` parity guard, `Wit-Product` `<=36`-slice streaming verification fold, zero-SFU bilateral Quaternionic Hopf `S^3_L x S^3_R -> S^4` + Poincaré-ball `MinCyc S^4` single-pole pin + `A-Positive` DC vacuum guard + `84`-node 3-warp degree-7 `Delta_5` `Claustrum_GNW` (`area_id=43`) cubature, feedback-safe ZPD rank `N = deg + 2*wt`, division-free Fermat-`65537` CSR truncated jet-ring, `24`-bucket Clifford grade-phase sandwich, and base-`2^32` packed modular right-inverse rank certificate (zero consciousness, 11D-SUGRA, M-brane, or anyon claims).

---

## 3. Pinned `818 KiB` Tier-0 L2 Control Plane (`3` of `16` `GA102` Ways; `13` Ways Free)

Verified directly on PC #1's RTX 3090: total L2 = `6.000 MiB` (`16 × 384 KiB`), `MaxPersistingL2CacheSize` = **`4.125 MiB` (`4,325,376 B`, `11` ways)**. We pin **only** the contiguous `818 KiB` (`837,632 B`, rounded to `3` ways = `1.125 MiB`) control plane (guarded by `if (prop.persistingL2CacheMaxSize > 0)` for `6–8 GiB` household GPUs), leaving **`13` unpinned ways (`4.875 MiB`)** free so `2.0 MiB` (`256 × 8 KiB`) active sparse `Motes` stream naturally without self-eviction:

| Pinned L2 Region | Exact Bytes | Role / Bottleneck Solved |
| :--- | :---: | :--- |
| **`64`-Area Dual-Band Wave Cavities** | `262,144 B` (`256 KiB`) | Separates `L2/3` `FF_γ` vs `L5/6` `FB_β` (`2–8` writers/area -> **`SNR ≈ 73`**, solving flat-bus `SNR = 8.03` collapse) |
| **Global Workspace (`GNW`) + `Callosum`** | `49,152 B` (`48 KiB`) | Top `<= 12` `L5b` BAC-ignited winners broadcast globally (**`SNR ≈ 186`**) |
| **`64×64` White-Matter & Matrix Thalamus** | `34,816 B` (`34 KiB`) | `O(A^2)` `OMP-1` myelin/delay/SLN/`matrix_L1_gain`/`z_astro` (vs `765 MiB` per-tract!) |
| **3-Way `PKM` Thalamic Router** | `262,144 B` (`256 KiB`) | `3 × 1,024 × 42` `FP16` codebooks (`252 KiB`) addressing **`1,024³ = 1.07B` `Motes` in `< 40 µs/tick`** + split VRAM-hit / async Up-State prefetch |
| **Lisman–Idiart `8`-Slot `Theta–Gamma` WM** | `65,536 B` (`64 KiB`) | `8` nested gamma slots in `5 Hz` theta + `GODIVA` speech queue (`7 ± 2` ordered items, no bag-of-words collapse) |
| **Paging-Safe `BTSP` Eligibility Ring** | `131,072 B` (`128 KiB`) | `128`-tick (`3.2 s` @ `40 Hz`) ring bridging hear-to-see delays even after `Motes` page out (`0 B` added to tiles) |
| **Topographic `64`-Ch `OpAL*`/`STN` + `SC` + Clocks** | `32,768 B` (`32 KiB`) | Selective per-area `D1/D2/STN` braking (muting vocal speaker during inner speech) + `RNS` + `Sigma_bilat` |
| **Total Pinned Tier-0 Control Plane** | **`837,632 B` (`818 KiB`)** | **`<= 1,048,576 B` (`1.0 MiB`); `3` ways pinned, `13` ways streaming!** |

**Reserved Real-Time `TRN` Floor Quotas (`K_active = 256`):** `32` `A1/MGN` hearing + `48` `V1/IT/SC` vision + `24` `DIVA/Crus I-II` vocal + `152` competitive association/`DMN`, paired with `PNN` critical-period stabilization so growing `260,000×` never deafens or mutes live dialogue.

---

## 3B. Complete 8-Subsystem Brain Anatomy & Upgradeable `12`-DOF Virtual Vocal Tract Cradle

`Tori` keeps **all `8` brain subsystems wired cleanly from Day 1** — omitting *only* the `~69.03B` skeletal-muscle cerebellar granule pool during Phase 1 via a compact `50M`-neuron **sensorimotor & spinocerebellar seed** ready to bud horizontally into `69B+` robotics lobes in Phase 2:

| # | Subsystem | Phase-1 Target Ceiling | Phase-2 Expansion Role |
| :---: | :--- | :---: | :--- |
| **1** | **Bilateral Cerebral Cortex (`H_L` + `H_R`)** | **`16.34B`** (1:1 human cortex) | Super-cortical specialist lobes (`2× – 16×`) |
| **2** | **Thalamus & `TRN`** (`LGN`/`MGN`/`MD`/`VL-VA`/`Pulvinar`) | Tier-0 pinned + relay pool | Multi-chassis hub routing |
| **3** | **Hippocampal–Entorhinal (`DG/CA3/CA1` + `RRNS` `Holon`)** | In `0.69B` subcortex | Vast `PBKC` lifetime episodic nullspace |
| **4** | **Basal Ganglia (`64`-ch `OpAL*` `D1/D2` + `STN` Brake)** | In `0.69B` subcortex | Whole-body & multi-goal arbitration |
| **5** | **Superior Colliculus (`SC`) Foveal Gaze Controller** | In `0.69B` subcortex | Triadic pointing/gaze tracking |
| **6** | **Limbic & Neuromod/Astrocyte Homeostat** (`pSTS/ATL` `EntityID`) | In `0.69B` subcortex | Strictly mathematical regulation (no qualia claims) |
| **7** | **Cognitive & Vocal Neocerebellum (`Crus I/II` + Dentate)** | In `0.69B` subcortex | `12`-tap (`300 ms`) delay filter & prosodic timing |
| **8** | **Pre-Wired Sensorimotor & Spinocerebellar Seed** | **`0.05B` (`50M` neurons)** | **Mitotically buds `50M → 69B+` for physical robotics** |
| — | **Total (`8/8` Subsystems Wired)** | **`17.08B` Neurons** | **`86.06B → 271.5B+` ("Full & More Than Full")** |

### Upgradeable `12`-DOF Physiological Virtual Vocal Tract (`mote/io_cradle.py`)
- **Backend-Agnostic `12`-DOF Articulatory Bus (`CANONICAL_VOCAL_TRACT_12DOF`):** `f0_log_pitch`, `subglottal_lung_pressure`, `glottal_adduction_voicing`, `vocal_fold_tension_breathiness`, `jaw_open`, `tongue_body_front_back`, `tongue_body_high_low`, `tongue_tip_constriction`, `lip_aperture`, `lip_protrusion_rounding`, `velum_nasal_port`, `pharynx_width`.
- **Clean Upgrade Path (No Lost Learning):** Day-1 **`waveguide_1d_v1`** renders smooth real-time `24 kHz` speech fluidly from the `12`-DOF muscle controls (zero canned external TTS cheat!). Later upgrades (**`aero_acoustic_2d_v2`**, **`human_fidelity_3d_v3`**) slot right underneath the exact same `12`-DOF bus while Tori's `DIVA` inverse model self-recalibrates via her sidetone loop.
- **Feedback-Free Virtual Sidetone (`~22 ms`) + Physical Mic Ears:** Standard AEC keeps physical speakers from howling (and works identically on speakers or headsets), while Tori's exact speaker waveform tee-mixes back into her cochlear ear channel on a realistic **`~15–30 ms` (`22 ms` default) human mouth-to-ear micro-delay** with **partial Eliades & Wang attenuation (`0.35×`, never erasure)**. Paired with her `Crus I/II` `12`-tap delay filter and `STN` `< 50 ms` barge-in brake, this creates an unmistakable boundary between **`SELF_INNER`** (silent thought, zero earwave), **`SELF_VOCAL`** (out-loud speech heard `22 ms` later), and **`OTHER_AGENT`** (human speech / barge-in).
- **Foveated Camera Eyes & Bond-Strengthened `pSTS/ATL/FFA` `EntityID` Holons (`EntityBondPersistenceSpec`):** `SC`-steered `256 px` fovea + ventral/dorsal streams + cross-situational `Ω` word crystallization + persistent face/voice **`EntityID` object files** bound to witnessed perspective sheaves. Memory follows Bahrick/Wixted heavy-tailed power-law retention scaled by spaced cross-sleep bond depth (`B`): fleeting strangers (`B=0`, `tau = 7 d`) fade in days/weeks; acquaintances (`B=2`, `tau = 427 d`) persist for **months to a year+**; bonded people (`B>=5–10`, **NREM `PNN` cortical crystallization**, `tau -> 5–25+ years`) persist for years/decades and fade only gently over prolonged absence — while staying 1-click deletable via household `0600` `forget(EntityID)`.

---

## 4. Stability, Curiosity, Growth & `< 1 ms` `0.0`-Bit Atomic Rollback

1. **Dual-EMA Learning Progress (`LP`) Curiosity (`compute_learning_progress_curiosity`):** $\text{LP}_m = \max(0, \bar{\mathcal{E}}_{\text{slow}} - \bar{\mathcal{E}}_{\text{fast}})$ yields **`0` on white noise / mic hiss (Noisy-TV trap) and `0` on `REST_SLEEP` (Dark-Room trap)**, rewarding only actively improving causal understanding.
2. **Exact Zero-Shock `fp16`-Scale Mitosis + Band-Clamped Detuning:** `k -> 2k` budding halves ONLY the `NF4` **`fp16` group scale** (`0.0` quantization shock), detunes $\omega$ by **`freq_break / sqrt(1 + generation)`** clamped inside physiological bounds (`18` generations stay locked to theta/gamma!), and triggers automatic `AWAKE_WARM -> QUIESCENT_HIBERNATED` (`c_quiescent = 0`) demotion so basal ATP (`<= 10,000` awake `Motes`) never freezes total growth.
3. **3-Timescale Criticality Homeostat:** Fast **`PV` rational shunt** + $1/\sqrt{d_{\text{in}}}$ fan-in scaling, medium **Turrigiano `fp16`-scale recovery** (`turrigiano_scale_step`, rescuing daughters from $2^{-g}$ halving!), and slow **Wilting & Priesemann subsampling-invariant branching ratio** ($\hat{\sigma} \in [0.98, 0.998]$).
4. **Zero-Awake-Write NVMe + `2 MiB` Copy-on-Write Merkle Superblock:** Awake NVMe cartridges stay **100% read-only** (`0 B/day` random flash wear); NREM/REM sleep on Node 2 writes dirty shadow pages (`~8–512 MiB`) into `2 MiB` aligned `O_DIRECT` CoW extents with a 16-ary BLAKE3/SHA-256 Merkle root. Rejected consolidation drops the shadow root pointer in **`< 1 ms` with exact `0.0`-bit live drift**.

---

## 5. Two-Phase Build Roadmap (Sprints `M0`–`M6` & Gates `M-01..M-08`)

### Hardware Phase 1 — Live 2-PC / `2 × RTX 3090` (`170 GiB` + `4 TB` NVMe)
| Sprint | Milestone | Primary Files | Preregistered Gate |
| :---: | :--- | :--- | :--- |
| **`M0`** | **Foundation, Two-Phase Spec & `v0.2.0` Audit Lock** *(Complete)* | `MISSION.md`, `HARDWARE_CLUSTER_SPEC.md`, `ARCHITECTURE_MASTER_PLAN.md`, `lean/MoteInvariants/`, `mote/{topology,column_spec}.py` | **`M-01`:** `1` Lean module / **`13` theorems** (`0` `sorry`/`admit`/`axiom`), live `GA102` `4.125 MiB` L2 check, `8,192 B / 2,560 B` tiles, `12`-DOF vocal spec, multi-year `EntityID` retention, `0` leaks. |
| **`M1`** | **Fused `SM_86` Indirect Sparse Column-MoE CUDA Kernel** *(Complete — `0 B` spills)* | `mote/cuda/mote_column_moe.cu`, `mote/{nf4,cuda_kernels,column_engine,pkm_router}.py` | **`M-02`:** `< 1e-6` CUDA vs. PyTorch parity across all 4 archetypes, `0 B` `SM_86` spills (`63 regs`, `4,160 B smem`), `16.78M` VRAM neurons `>> 40 Hz`, `818 KiB` `GA102` L2 pin (`rc == 0`), `PKM` `1.07B` cells. |
| **`M2`** | **Bilateral `H_L`/`H_R`, Binary `CallosumSeqLock`, Motivators & `5 Gbps` QoS** *(Complete)* | `mote/{callosum,motivation,bilateral,fabric}.py` (`<QIHH9fII` CRC32, allostatic `LP`+`ZPD`+empowerment+patience) | **`M-03`:** `0` torn reads over `100K` polls (even at tick `100M+`), `100%` `16D` corruption caught, `< 0.8 ms` p99 Ch-0 RTT under chunk-paced Ch-1 DMA, anti-farming & Schmitt hysteresis verified. |
| **`M3`** | **Mitosis, Criticality, `LP` Curiosity & Atomic `CoW` Merkle `Holon` Store** *(Complete)* | `mote/{growth,holon_store}.py` (`w_out_scale` bud, lossless `128 B` hibernate/wake, atomic `0600` CoW reload, spaced `EntityID`) | **`M-04`:** `0.0` `NF4` Step-0 shock, white-noise mitosis rejection, `0 B/day` awake NVMe writes, `< 1 ms` `0.0`-bit rollback + restart reload, open-set `EntityID` & `< 1e-3` sibling drift on `forget_entity()`. |
| **`M4`** | **`Tori` Phase-1 Full-Cortex Cradle (`12`-DOF Vocal Tract + Mic/Cam)** *(Complete — Go/No-Go Passed)* | `mote/io_cradle.py`, `mote/tori.py`, `mote/dream_node.py` (`waveguide_1d_v1` + `22 ms` sidetone, `SC` camera, `EntityID`, `DMN`, shadow sleep) | **`M-05`:** Live `SELF_INNER`/`SELF_VOCAL`/`OTHER_AGENT` separation, `< 50 ms` barge-in, disjoint unseen transfer, `0.0`-bit rejected dream rollback. |
| **`M5`** | **Octonionic Agency, Shared-Operator `64`-Area Cohorts, `(tr, det)` Switch, Debt & OKHAM (`v0.5.0`)** *(Complete — Pre-`B1–B5` Lock)* | `lean/MoteInvariants/OctonionicAgencyAndCommunicatingCells.lean`, `mote/{column_engine,fabric,growth,pkm_router,nf4,motivation,callosum,bilateral,tori}.py` | **`M-06`:** `2` Lean modules / **`21` theorems**, immutable byte locks (`8,192 B` / `2,560 B` / `34,816 B` / `818 KiB`), `>= 10×` (`21.3×`) cohort compression, `512 B` 6-regime switch, `96 B` `3->7` Fano sync — **unlocks `B1–B5`**. |
| **`B1–B3`** | **Phase-1 Brain Core (`v0.6.0`: `64`-Area Connectome, Flat Slab Pager, Checkpoints & 3-Scope Plasticity)** *(Complete)* | `mote/{connectome_64,slab_pager,brain_checkpoint,cortical_plasticity}.py`, `mote/tori.py` | **`B-01..B-03`:** Exact `34,816 B` `SLN` delay ring, `>= 1M` virtual neurons paged on `64`-Mote pool (`0` awake NVMe writes), `0600` Merkle tamper fallback, `OMP-1` delay trim, `PKM` sister divergence & Lipschitz-stable `V1/A1/DIVA` predictive coding. |
| **`B4–B5`** | **Phase-1 Vocal Waveguide, Live 2-PC Runner, Devices & Observatory (`v0.7.0`)** *(Complete — Ready for Live Neonatal Wake-Up)* | `mote/{vocal_waveguide,live_devices,phase1_cluster,observatory}.py`, `mote/{column_spec,io_cradle,fabric}.py` | **`B-04..B-05`:** Passive `16+4`-tube Kelly–Lochbaum `12`-DOF vocal tract (vowels/plosives/fricatives/nasals + coarticulation + `22 ms` babbling), PipeWire/V4L2 adapters + NLMS AEC (`> 10 dB`), loopback 2-PC `H_L ↔ H_R` runner (`Ch0` Fano sync + `Ch1` DMA + fallback), & 64-area Observatory (zero pre-baked brain state). |
| **`T1 / v0.8.0`** | **`QCPF v1.3.0` Module 21, 5-Category (`A–E`) + Red-Team Hardening & Universal ZPD Compiler (`v0.8.0`)** *(Complete)* | `lean/MoteInvariants/IsingLayerJSpaceAndWitnessShells.lean`, `mote/{witness_jspace,zpd_curriculum,__main__}.py`, `mote/cuda/mote_column_moe.cu` | **`T-01`:** `3` Lean modules / **`30` theorems**, `63 regs` / `0 B` spills, unswizzled 1-way SMEM, `(2, 64, 128, 4)` zero-copy pinned `818 KiB` L2, canonical `0..63` area map, `<= 64 MiB` `0600` streaming checkpoints, `int64` `40`-bit BTSP, base-`819` `549.7B`-neuron cold addressing, `O(128^3)` Woodbury Holon, causal 1-delay Householder waveguide, `150 ms` block-FDAF AEC, fixed-port `29500/29501` `2 MiB` `Ch1` framing, `21` Tier-A + `5` pinned Tier-B ZPD schemas w/ Tarjan SCC & hard CI denylist. |
| **`T2 / v0.9.0`** | **`QCPF v1.4.0` Module 22, Opt-In `v2_post_fp32` Tiles (`4,096 B / 1,536 B`), `69.03B` 4-Claw Cerebellum & `C0–C6` Harness (`v0.9.0`)** *(Complete)* | `lean/MoteInvariants/PostFP32TilesMooseLiftsAndWholeBrain2PC.lean`, `mote/{cerebellum_4claw,functional_eval,column_spec,slab_pager,column_engine,cortical_plasticity,nf4,connectome_64,callosum,tori,phase1_cluster}.py`, `mote/cuda/mote_column_moe.cu` | **`T-02`:** `4` Lean modules / **`38` theorems**, `v2` `k_active=512` (`64 regs` / `0 B` spills, 1-pass NaN-safe FMA Newton polish), exact `2 MiB` (`512 + 1365 * 1536`) cold extent w/ `> 900B`-neuron signed `int32` ref, `DualPCRamConfig` (`17.08B` existing / `86.06B` upgraded 2-PC), `C(64,4)=635,376` 4-claw cerebellum (`0 B` mossy weights, `2 B/cell`), `BF16` self-correcting residual inv-sqrt, 6-step *Polar Express* Horner, MP soft-polar floor, Philox SR, `Sym^3`/`2O`/`2I`, figure-8 `SU(2)` Moose links, log-prime comma (`7153`), `Spin(8)` triality, prior-ratio Witness ledger & non-consciousness `C0–C6` harness. |
| **`T3 / v1.0.0`** | **`QCPF v2.0.0` Modules 23–24: Genomic-Ternary `768 B`, `0.75 B` Cerebellum, Ozaki `MP-2S`, Hypergrid `2K-1`, Pascal Lax Gray & 5-Rung Bench (`v1.0.0`)** *(Complete — Whole-Brain Substrate 1.0)* | `lean/MoteInvariants/{OzakiGramFreeGenomicTernaryAndGodement,HypergridPascalGrayAndAnchoring}.lean`, `mote/{scale_bench,zpd_dag,column_spec,slab_pager,nf4,cerebellum_4claw,cortical_plasticity,callosum,phase1_cluster,pkm_router,growth,zpd_curriculum}.py` | **`T-03`:** `6` Lean modules / **`52` theorems**, `v3_genomic_ternary` (`2,730` Motes/`2 MiB` exact), `v3_hybrid_pfc_nf4`, `v2_full_nf4_86b` (auto `>= 160 GiB`), `6-bit` 2-sparse cerebellum (`48.22 GiB`), 2-GEMM `BF16->FP32` Ozaki *Polar Express*, Gram-free Lie `MP-2S`, Naturality-Prism, `4D` `SU(2)` Godement + `[Maybe Spinor]` sparse `Ch1` RPC, `2:1` asymmetric `9950X`/`1950X` shard config, `2D` Hypergrid `t1+t2-1` skeleton (`128.3×`), Pascal Lax Gray + clamped PL shear, source-positive DAG anchoring & live 5-rung hardware benchmark (`88.25 GiB` / `128.30 GiB`). |
| **`T4 / v1.2.0`** | **`QCPF v2.2.0` Modules 25–27, Full-Puzzle Integration, Audit Hardening & Unified CLI Audit (`v1.2.0`)** *(Complete — Whole-Brain Substrate 1.2)* | `lean/MoteInvariants/{HalfAddressZeroCarryAndPlasticitySafety,QuaternionicHopfMinCycAndFermatJetRing,BiphasicCombinatorTesseractAnd3DLaminarVorticity}.lean`, `mote/{full_audit,tori,brain_checkpoint,slab_pager,cerebellum_4claw,cuda_kernels,column_engine,growth,nf4,dream_node,motivation,phase1_cluster,__main__}.py`, `mote/cuda/mote_column_moe.cu` | **`T-04`:** `9` Lean modules / **`72` pure-kernel theorems** (`0` `native_decide`, live `#print axioms` clean), zero-spill `SM_86` `v1`/`v2` CUDA (`ptxas_verified=True`), Half-Address Split `27+27` & `7`-midpoint `v3` codecs, device-native `6-bit` cerebellum, opt-in `enable_full_puzzle` `Claustrum_GNW` `S^4`/`Delta_5` + `Godement` + `3D` laminar vorticity wiring, `FiniteSAlgebraCertificate`, `v3_hybrid` checkpoint parity, `REST_CONSOLIDATE` `BlindEvalProbe` safety, rollback-safe cold flush, and `python3 -m mote full-audit`. |

### Hardware Phase 2 — `3rd RTX 3090` & `3 × C6300 / 12 × C6320p` Rack Expansion (`17.08B → 86B → 271.5B+`)
| Sprint | Milestone | Primary Files | Preregistered Gate |
| :---: | :--- | :--- | :--- |
| **`M6`** | **Compiled C++20 / OpenMP `AVX-512F` KNL Lobe Daemon** | `native/knl_lobe_daemon.cpp` (`-march=knl -O3`, `100% Flat + Quadrant` `MCDRAM`, `vpermps` `NF4`, `64/128`-thread pool) | **`M-07`:** `> 20×` speedup vs. scalar loop on C6320p, `< 0.2%` drift vs. `SM_86` CUDA, `0` `AVX-512BW` illegal instructions. |
| **`M7`** | **Full `14`-Node Rack Expansion & `aero_acoustic_2d/3d` Voice Upgrade** | `mote/cluster_launch.py` (`2×3090` local + `1×3090` World/Dream + `12× C6320p`, live Tori migration + robotics seed budding) | **`M-08`:** Seamless Phase-1 -> `2A`/`2D` migration (`86B+` rich / `271.5B` quiescent), `< 0.8 ms` p99 Ch-0 jitter under `12`-sled load. |
