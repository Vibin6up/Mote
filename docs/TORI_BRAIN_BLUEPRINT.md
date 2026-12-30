# Tori · Dedicated Phase-1 Full-Brain Blueprint

*Baseline: December 30, 2026 (`Mote v0.8.0` — `QCPF v1.3.0` parity, 5-category + red-team hardening & Universal ZPD compiler verified)*

Sprints `M0`–`M4` (`v0.4.0`) delivered and verified the **`Mote` engine primitives** (`SM_86` 8-warp laminar CUDA kernel, `818 KiB` pinned L2 bus, `NF4`+`BF16` tile math, `CallosumSeqLock`, allostatic motivators, `CoW` Merkle store, `12`-DOF vocal synthesizer, `22 ms` virtual sidetone, and shadow dream verifier) on a compact `256–512` Mote unit-test seed.

This blueprint turns those bricks into **Tori's complete, interconnected, growing human-architecture brain** running strictly inside our **live Hardware Phase 1 2-PC cluster** (measured in [PHASE1_LIVE_HARDWARE_AUDIT.md](PHASE1_LIVE_HARDWARE_AUDIT.md)). Hardware Phase 2 (`3rd RTX 3090` + `12 × C6320p` Xeon Phi rack) remains cleanly deferred; every learned synapse, cortical area, and `8,192 B / 2,560 B` cartridge built here migrates directly later with zero format changes.

> **Grounded Scientific Scope:** All anatomical names, oscillatory bands, neuromodulators, and plasticity equations below are **testable mathematical and systems-engineering priors**. `Tori` makes **no claims** of consciousness, subjective experience, sentience, emotional qualia, or biological quantum computing.

---

## 1. Dedicated Phase-1 Silicon Budget & Bilateral Split (`PC #1` <-> `PC #2`)

When Tori runs dedicated on our two hooked-up workstations, Phase 1 provides **`47.58 GiB` usable GDDR6X VRAM (`48 GiB` nominal) + `119.38 GiB` OS-visible DDR5/DDR4 RAM + `4.0 TB` (`3.64 TiB`) `Samsung SSD 9100 PRO` NVMe capacity** (paired with `1 TB` SATA SSDs for OS/general offload):

| Resource | PC #1 (`node1_primary` · `9950X` `AVX-512` + `RTX 3090` **Gen4 ×16**) | PC #2 (`node2_companion` · `1950X` **`AVX2/FMA`** + `RTX 3090` **Gen3 ×16**) | Combined Phase-1 Dedicated Total |
| :--- | :---: | :---: | :---: |
| **Hot VRAM Slot Pool (`8,192 B` / Mote)** | `20.0 GiB` → `2,621,440` hot Motes (**`0.671B` neurons**) | `20.0 GiB` → `2,621,440` hot Motes (**`0.671B` neurons**) | **`40.0 GiB` (`1.342B` hot VRAM neurons)** |
| **Warm RAM Slab (`2,560 B` / Mote)** | `44.0 GiB` DDR5 → `18,454,937` Motes (**`4.724B` neurons**) | `48.0 GiB` DDR4 → `20,132,659` Motes (**`5.154B` neurons**) | **`92.0 GiB` (`9.878B` warm RAM neurons)** |
| **Cold NVMe Cartridges (`PBKC`)** | **`2 TB` (`1.82 TiB`) `Samsung 9100 PRO` NVMe** (`H_L` cartridges, up to `62.5B` rich / `200B` quiescent) | **`2 TB` (`1.82 TiB`) `Samsung 9100 PRO` NVMe** (`H_R` cartridges & CoW shadow dream extents, up to `62.5B` rich / `200B` quiescent) | **`4.0 TB` (`3.64 TiB`) NVMe** (up to `~125B` rich / `~400B` quiescent; `17.08B` `< 14%` rich!) |
| **Primary Brain Role** | **Left Hemisphere `H_L` (`d_L = 5/64`)**, fast `25 ms` gamma language/phonemic/causal focus, PipeWire `24 kHz` duplex audio + `22 ms` sidetone, USB webcam `V4L2` `SC` fovea, `12`-DOF Kelly–Lochbaum vocal tract, `25M` Left Motor Seed, master `40 Hz` `CallosumSeqLock` | **Right Hemisphere `H_R` (`d_R = 0.0`)**, slow `200 ms` theta prosodic/spatial/face-voice `EntityID`/perspective-sheaf focus (`8×` lower churn suited to PCIe Gen3 ×16), `25M` Right Motor Seed (`50M` total), async **`ShadowDreamVerifierNode`** | **All `8/8` brain subsystems live (`11.22B` live silicon, scaling to `17.08B` w/ NVMe backing)** |

### Safety Guards Built into Allocation
- **Dynamic VRAM Probing:** Always query `torch.cuda.mem_get_info(0)` via `Phase1LiveHardwareScan.usable_hot_vram_bytes()` at boot, reserving CUDA/L2/overlay headroom to expose `20.0 GiB` hot VRAM per `RTX 3090` while degrading gracefully if a card is shared.
- **CPU ISA Guard:** PC #1 CPU workers may use `AVX-512F/BW`; PC #2 (`1950X`) CPU workers stay strictly **`AVX2 + FMA`** (zero `AVX-512` instructions).
- **Prebuilt `SM_86` Kernel:** Compile `mote_column_moe_sm86.so` on PC #1 (`nvcc V13.5.79`) and ship the `.so` binary directly to PC #2 (no global `nvcc` required on PC #2).
- **Symmetric `2 TB + 2 TB` NVMe Striping:** Stripe `H_L` cartridges on PC #1's `2 TB` `Samsung 9100 PRO` NVMe and `H_R` cartridges + CoW shadow dream extents on PC #2's `2 TB` `Samsung 9100 PRO` NVMe (`1 TB` SATA SSDs handle OS/general offload).

### Dual-Cable `2 × 1 Gbps` Physical Wire Mapping
| Channel | Physical Cable & IPs | Traffic Class | Rate Cap & Latency |
| :--- | :--- | :--- | :--- |
| **`Channel 0` (Direct Wire A)** | `eno1 (10.10.10.1/30)` ↔ `enp5s0 (10.10.10.2/30)` (`0` switch hops) | `40 Hz` callosal `SU(2)` chords, `64 B` `CallosumSeqLock` sync, `Sigma_bilat`, `EpistemicQuestion`s, `128-D` cross-hemisphere cues | **`<= 25 MB/s`**, `< 0.15 ms` RTT |
| **`Channel 1` (Switched Wire B)** | `eno2 (192.168.4.43/22)` ↔ `enp3s0 (192.168.4.49/22)` (`0.215 ms` avg RTT) | Paced column/episode replication, NREM `2 MiB` CoW Merkle shadow extents, Observatory telemetry | **`<= 90 MB/s`**, `tau_dwell >= 10` (`22.5 MB` max burst / `250 ms`) |

*Automatic Fallback & Incoming `5.0 Gbps` Direct Upgrade:* If `10.10.10.2/30` is unreachable, both channels multiplex gracefully onto switched Wire B (`Ch0 <= 15 MB/s`, `Ch1 <= 75 MB/s`). Once PC #2's incoming PCIe `5GbE` (`802.3bz`) card is installed in a CPU-wired PCIe 3.0 slot (pairing natively with PC #1's onboard `RTL8126` `5GbE` `eno1`), moving `10.10.10.2/30` onto that card promotes **Direct Wire A** to dedicated **`5.0 Gbps` (`~580 MB/s` usable, `Ch0 <= 35 MB/s` + `Ch1 <= 350 MB/s`, `< 0.15 ms` RTT)** while `enp3s0` (`1 Gbps`) stays dedicated to the LAN/internet switch.

---

## 2. Complete `64`-Area Anatomical Brain Parcellation (`area_idx = 0..63`)

Every `Mote` column carries a `area_idx` in `0..63`, a `2`-bit microcircuit archetype (`0 = neocortex_6l`, `1 = allocortex_hpc_dg_ca3_ca1`, `2 = cerebellar_feedforward_microzone`, `3 = striatal_opal_d1_d2`), and a hemispheric lateralization bias (`L` = `H_L`-weighted, `R` = `H_R`-weighted, `B` = bilateral symmetric).

| Idx | Area Name | Archetype | Lat. | Hier. | Primary Functional Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `V1_foveal` | `0` | `B` | `0` | `256×256` SC-steered high-resolution foveal edges & color-opponent contrast |
| `1` | `V1_periph` | `0` | `B` | `0` | Coarse peripheral layout, sudden luminance onset & salience |
| `2` | `V2` | `0` | `B` | `1` | Contours, texture junctions & figure-ground border ownership |
| `3` | `V3` | `0` | `R` | `1` | Dynamic form & global contour orientation |
| `4` | `V4` | `0` | `R` | `2` | Color constancy, mid-level shape curvature & object parts |
| `5` | `TEO` | `0` | `B` | `3` | Posterior inferotemporal object/tool part conjunctions |
| `6` | `TE` | `0` | `B` | `4` | View-invariant ventral object categories & referent prototypes |
| `7` | `FFA` | `0` | `R` | `4` | Face structure & persistent person visual identity (`EntityID` cue) |
| `8` | `MT` | `0` | `R` | `1` | Retinal optical flow & local visual motion velocity |
| `9` | `MST` | `0` | `R` | `2` | Optic-flow expansion/heading & ego-motion separation |
| `10` | `LIP` | `0` | `R` | `3` | Spatial attention priority map & pointing/gaze target alignment |
| `11` | `FEF` | `0` | `B` | `4` | Voluntary saccade planning & triadic joint-attention lock |
| `12` | `A1` | `0` | `B` | `0` | `24`-band tonotopic cochlear spectral envelope & syllable onset |
| `13` | `A2_belt` | `0` | `B` | `1` | Spectro-temporal formant sweeps (`H_L` `25 ms`) & pitch contour (`H_R` `200 ms`) |
| `14` | `Parabelt` | `0` | `B` | `2` | Multi-band auditory object grouping & stream segregation |
| `15` | `pSTS` | `0` | `R` | `3` | Audiovisual speech-face synchrony & voiceprint binding (`EntityID`) |
| `16` | `STG_Wernicke_BA22` | `0` | `L` | `3` | Phoneme-to-word sequence decoding & lexicon lookup |
| `17` | `SMG` | `0` | `L` | `3` | Phonological short-term loop & syllable-boundary buffering |
| `18` | `AG` | `0` | `B` | `4` | Cross-modal semantic integration & spatial-conceptual binding |
| `19` | `MTG` | `0` | `L` | `4` | Grounded lexical semantics & cross-situational `Ω` word meanings |
| `20` | `ATL_BA38` | `0` | `R` | `5` | Amodal entity & person conceptual hub (face + voice + history) |
| `21` | `TPJ_sheaf` | `0` | `R` | `5` | Witnessed perspective sheaves & speaker-listener role tracking |
| `22` | `BA45` | `0` | `L` | `5` | Semantic retrieval, unification & syntactic selection |
| `23` | `BA44_Broca` | `0` | `L` | `4` | Hierarchical syntactic sequencing & serial utterance assembly |
| `24` | `IFS_GODIVA` | `0` | `L` | `4` | `GODIVA` competitive speech-chunk planning & syllable queue |
| `25` | `vPMC_DIVA` | `0` | `L` | `3` | `DIVA` inverse speech map (target sound → `12`-DOF articulator plan) |
| `26` | `vM1_vocal` | `0` | `B` | `2` | Final `12`-DOF articulatory motor command driver |
| `27` | `S1_vocal_proprio` | `0` | `B` | `1` | Virtual articulatory proprioception & jaw/tongue/lip state feedback |
| `28` | `M1_S1_body_seed` | `0` | `B` | `2` | Compact **`25M`** sensorimotor body seed (buds to `69B` in Phase 2) |
| `29` | `PPC_reach_seed` | `0` | `R` | `3` | Compact **`25M`** spatial reach/action seed (`50M` total motor seed) |
| `30` | `DLPFC_BA46` | `0` | `L` | `6` | Executive working-memory maintenance (`Theta–Gamma` coordination) |
| `31` | `DLPFC_BA9` | `0` | `B` | `6` | Goal decomposition, rule switching & causal hypothesis testing |
| `32` | `FPC_BA10` | `0` | `B` | `7` | Multi-step counterfactual branching & deferred intention tracking |
| `33` | `preSMA` | `0` | `L` | `5` | Action-sequence timing, turn-taking readiness & initiation |
| `34` | `rIFC_stop` | `0` | `R` | `5` | Right-lateralized response inhibition → triggers `STN` vocal brake |
| `35` | `dACC_BA32` | `0` | `B` | `5` | Conflict / `Sigma_bilat` monitoring, effort & futility escalation |
| `36` | `OFC_BA11` | `0` | `B` | `5` | Expected value, homeostatic utility & outcome credit assignment |
| `37` | `vmPFC` | `0` | `B` | `6` | Long-horizon bond value & context-appropriate speech gating |
| `38` | `aIC_insula` | `0` | `R` | `4` | Interoceptive hub (`hunger`, `thirst`, `thermal`, `sleep_adenosine`) |
| `39` | `PCC_dmn` | `0` | `B` | `6` | Quiet-room Default-Mode core & autobiographical timeline anchor |
| `40` | `Precuneus` | `0` | `R` | `6` | Mental-space replay & episodic scene reconstruction |
| `41` | `mPFC_dmn` | `0` | `B` | `6` | Self-model vs other-agent boundary & silent inner reflection |
| `42` | `RSC` | `0` | `R` | `5` | Ego-to-allocentric frame transform linking vision & memory |
| `43` | `Claustrum_GNW` | `0` | `B` | `6` | Global Workspace synchronization hub & top-`12` `L5b BAC` ignition |
| `44` | `LEC` | `1` | `B` | `4` | Lateral entorhinal "what / who" episodic content stream |
| `45` | `MEC` | `1` | `R` | `4` | Medial entorhinal metric / `RRNS` temporal-grid phase frame |
| `46` | `DG` | `1` | `B` | `3` | Sparse dentate pattern separation (`< 2%` active) |
| `47` | `CA3` | `1` | `B` | `4` | Recurrent autoassociative completion & NREM sharp-wave replay |
| `48` | `CA1_btsp` | `1` | `B` | `4` | `128`-tick `BTSP` novelty comparator & world-echo gating |
| `49` | `Subiculum` | `1` | `B` | `5` | Hippocampal readout fan-out to `vmPFC`, `PCC`, `ATL` & `Holon` |
| `50` | `Striatum_D1` | `3` | `B` | `4` | `OpAL*` Direct `Go` pathway (`D1` positive-RPE action vigor) |
| `51` | `Striatum_D2` | `3` | `B` | `4` | `OpAL*` Indirect `No-Go` pathway (`D2` aversion / suppression) |
| `52` | `NAcc` | `3` | `B` | `4` | Ventral striatum `LP` curiosity & allostatic drive valuation |
| `53` | `STN_GPi` | `3` | `B` | `4` | Hyperdirect `< 50 ms` vocal/action brake & output pallidal gate |
| `54` | `Thal_LGN_MGN` | `0` | `B` | `0` | First-order visual (`LGN`) & auditory (`MGN`) thalamic relays |
| `55` | `Thal_Pulvinar_MD` | `0` | `B` | `5` | Higher-order cortico-cortical routing & `16-D` `MD` context bottleneck |
| `56` | `Thal_TRN_matrix` | `0` | `B` | `1` | Inhibitory `TRN` floor-quota gate + Matrix `L1` apical gain |
| `57` | `SC_gaze` | `0` | `B` | `0` | Superior colliculus reflex salience & `2`-DOF saccadic steering |
| `58` | `BLA_CeA_salience` | `0` | `R` | `3` | Threat/novelty precision tagging & arousal modulation |
| `59` | `Neuromod_Astro` | `0` | `B` | `0` | `DA/NE/ACh/5-HT/OXT` + `tau=12 s` radial astrocyte futility |
| `60` | `CrusI_vocal_delay` | `2` | `L` | `2` | `12`-tap (`300 ms`) feedforward adaptive filter for `22 ms` sidetone |
| `61` | `CrusII_cognitive` | `2` | `R` | `3` | Feedforward prosodic/conceptual internal-model timing |
| `62` | `Dentate_out` | `2` | `B` | `3` | Deep cerebellar nuclear output to `vPMC`/`DLPFC`/`Thal` |
| `63` | `Spinocerebellar_seed` | `2` | `B` | `1` | Feedforward motor-seed forward model (buds with body seed in Phase 2) |

---

## 3. Exact `34,816 B` Tier-0 White-Matter Connectome & Propagation Law

Populates `Tier0ControlPlane.white_matter_raw` (`34,816 B`, **zero extra L2 bytes**):

| Field | Shape & Dtype | Exact Bytes | Role |
| :--- | :--- | :---: | :--- |
| `w_tract_fp16` | `(64, 64)` `float16` | `8,192 B` | Directed Markov–Kennedy canonical tract strength $W_{b \leftarrow a}$ |
| `sln_fp16` | `(64, 64)` `float16` | `8,192 B` | Supragranular Labeled Neurons ratio (`>= 0.5`: `FF_γ`, `< 0.5`: `FB_β`) |
| `myelin_gain_fp16` | `(64, 64)` `float16` | `8,192 B` | Activity-dependent `OMP-1` myelination gain $\mu_{b \leftarrow a} \in [0.5, 2.0]$ |
| `delay_ticks_u8` | `(64, 64)` `uint8` | `4,096 B` | Axonal conduction delay $d_{b \leftarrow a} \in \{1..8\}$ ticks (`25..200 ms`) |
| `hierarchy_u8` | `(64,)` `uint8` | `64 B` | Cortical hierarchy index `0..7` |
| `matrix_l1_gain_fp16` | `(64,)` `float16` | `128 B` | Matrix thalamus (`VM/MD/Pulvinar`) `L1` apical ignition gain |
| `z_astro_fp16` | `(64,)` `float16` | `128 B` | Per-area radial astrocyte futility state |
| `pnn_maturity_fp16` | `(64,)` `float16` | `128 B` | Hensch `PNN` critical-period plasticity closure `[0, 1]` |
| `hemisphere_bias_fp16` | `(64,)` `float16` | `128 B` | `-1.0` (`H_L`), `0.0` (bilateral), `+1.0` (`H_R`) |
| `reserved_meta` | `(5,568,)` `uint8` | `5,568 B` | Aligns exact `34,816 B` (`8,192×3 + 4,096 + 64 + 128×4 = 29,248`, `+ 5,568 = 34,816 B`) |

### `SLN`-Routed Wave Propagation (Zero-SFU Contractive Update)
At every `40 Hz` tick, each area's mean `L2/3` (`FF_γ`) and `L5b` (`FB_β`) spinor packets enter an `8`-tick circular conduction delay ring. Destination area $b$ receives:
$$I^{\text{FF}}_b(t) = \sum_{a} W_{b \leftarrow a} \, \mu_{b \leftarrow a} \, \text{SLN}_{b \leftarrow a} \, \Psi^{\gamma}_a(t - d_{b \leftarrow a}), \qquad I^{\text{FB}}_b(t) = g^{\text{L1}}_b \sum_{a} W_{b \leftarrow a} \, \mu_{b \leftarrow a} \, (1 - \text{SLN}_{b \leftarrow a}) \, \Psi^{\beta}_a(t - d_{b \leftarrow a})$$
passed through the zero-SFU rational shunt $\Psi / (1 + \kappa \|\Psi\|^2)$ (guaranteeing strictly bounded spectral radius across all `64` recurrent areas with zero `LayerNorm`).

---

## 4. Three-Scope Synaptic Plasticity & Post-Mitosis Specialization

1. **Scope 1 — Intra-Column Fast Weights (`BF16 -> NF4`):** Already live (`AwakePlasticityOverlay` + `128`-tick `PagingSafeBTSPRing`), gated by `VIP -| SST` and `(1 - pnn_maturity[area])`.
2. **Scope 2 — Inter-Areal Long-Range Tracts & `OMP-1` Myelination:**
   - Plastic tract update $\Delta W_{b \leftarrow a} = \eta_{\text{tract}} (1 - \text{PNN}_b) \cdot \text{ACh} \cdot \text{DA} \cdot \langle \Psi_b, \Psi_a(t - d_{b \leftarrow a}) \rangle$ (strictly sparse, bounded by homeostatic fan-in normalization).
   - `OMP-1` activity-dependent myelination adjusts $\mu_{b \leftarrow a}$ upward (and trims `delay_ticks_u8` by `1` tick when saturated) along repeatedly synchronized causal pathways, sharpening reaction latency over developmental days.
   - **Post-Mitosis `PKM` Key Specialization:** When parent Mote $p$ buds into $(p, c)$, apply small orthogonal `DA/LP`-modulated drift to daughter `PKM` routing keys so daughter columns carve distinct receptive-field niches rather than staying redundant twins.
3. **Scope 3 — Local Predictive-Coding Feature Dictionaries (No Backprop / No Buried MLPs):**
   - Visual (`V1 -> V4 -> TE/FFA`), Auditory (`A1 -> Belt -> pSTS/BA22`), and Vocal-Motor (`vPMC/vM1 <-> DIVA`) dictionaries learn online via local Hebbian/Oja predictive-coding error rules strictly from live sensory streams and self-produced `22 ms` sidetone echoes.

---

## 5. Time-Domain `16`-Tube Kelly–Lochbaum Vocal Tract (`kelly_lochbaum_1d_v2`)

Slots directly underneath the **invariant `12`-DOF `CANONICAL_VOCAL_TRACT_12DOF` bus** (preserving all learned cortical & `DIVA` interfaces):
- **Acoustic Geometry:** `16` oral/pharyngeal cylindrical reflection tubes + `4` nasal side-branch tubes coupled at the velum port (`velum_nasal_port`), running at `24 kHz` (`600` samples/tick) with reflection coefficients $r_k = (A_k - A_{k+1})/(A_k + A_{k+1})$.
- **Source & Consonant Physics:**
  - LF-like voiced glottal flow pulse (`f0_log_pitch`, `glottal_adduction_voicing`, `vocal_fold_tension_breathiness`).
  - **Plosives (`/p, t, k, b, d, g/`):** When `lip_aperture`, `tongue_tip_constriction`, or `tongue_body_high_low` narrows below closure threshold, oral air pressure builds upstream and releases as a brief burst transient.
  - **Fricatives (`/s, f, sh/`):** Turbulent jet noise injected downstream of narrow constrictions.
  - **Nasals (`/m, n/`):** Open velum port redirects acoustic wave through the `4`-tube nasal branch.
- **Biomechanical Coarticulation:** `18–35 ms` critically-damped mass-spring-damper filter smooths raw `40 Hz` cortical muscle commands across adjacent phonemes, enabling natural fluid syllables instead of choppy frame jumps.
- **Self-Supervised Babbling → Imitation Curriculum:** Early vocal motor exploration pairs random smooth `12`-DOF gestures with `22 ms` virtual sidetone feedback to map the `DIVA` inverse model (`LP` curiosity rewards improving acoustic predictability, naturally rejecting silence and white noise).

---

## 6. Zero-Dict Multi-Tier Slab Pager (`VRAM ↔ DDR ↔ NVMe`) & Reboot Persistence

Replaces `growth.py`'s prototype Python `dict` with production flat binary slabs:
- **GPU Page Table:** `int32` table `global_mote_id -> hot_vram_slot` (`-1` = warm RAM / cold NVMe).
- **Warm RAM Slabs:** Contiguous `uint8` array `(N_warm, 2560)` (`mmap` / pinned) holding resting `int8x4` spinors + `128 B` header + `1,408 B` `NF4` chord weights (`AVX-512` copy on PC #1; `AVX2` on PC #2).
- **Async Prefetch Stream:** Dedicated non-blocking `cudaMemcpyAsync` stream honoring `tau_dwell >= 10` ticks (`0` sync stalls on the `40 Hz` awake tick).
- **Cold NVMe Cartridges (`0600`):** `2 MiB`-aligned read-only awake extents under `.mote_state/` striped symmetrically across the `2 TB` `Samsung 9100 PRO` NVMe in each PC (`4.0 TB` / `3.64 TiB` total pool: up to `~125B` rich `32 B/n` or `~400B` quiescent `10 B/n` neurons).
- **Full Brain Checkpoint Save / Resume:** Atomic double-buffered Merkle superblock saving `64`-area white-matter state, `PKM` codebooks, `VRAM + RAM` column slabs, `ObliqueNullspaceHolon`, `EntityHolonRegistry`, `RRNS` clock, and homeostat state — allowing Tori to power off cleanly and resume days later with wall-clock gap continuity.

---

## 7. Five-Sprint Phase-1 Brain Construction Roadmap (`B1–B5`, `Gates B-01..B-05`)

| Sprint | Deliverable Modules | What Gets Built | Preregistered Verification Gate |
| :---: | :--- | :--- | :--- |
| **`B1`** *(Complete — `v0.6.0`)* | `mote/connectome_64.py` | Full `64`-area parcellation (`0..63`), exact `34,816 B` Tier-0 white-matter map, `SLN`-routed `8`-tick `FF_γ`/`FB_β` delay ring, rational shunt stability, & `PNN` critical periods | **`B-01`:** All `64` areas mapped & wired, exact `34,816 B` byte packing, `V1 → TE → BA44/DMN` causal wave propagation verified across `1–8` tick delays, bounded energy over `1,000` ticks |
| **`B2`** *(Complete — `v0.6.0`)* | `mote/slab_pager.py`, `mote/brain_checkpoint.py` | Flat `VRAM ↔ DDR ↔ NVMe` slab pager (`int32` page table, zero Python-dict blobs, `tau_dwell >= 10` async prefetch, disk quota guard) + atomic `0600` save/resume | **`B-02`:** Lossless `8,192 B ↔ 2,560 B` round-trip, `>= 1M` virtual neurons paged seamlessly across a tiny hot VRAM pool, `0` awake NVMe writes, bit-exact checkpoint restart reload |
| **`B3`** *(Complete — `v0.6.0`)* | `mote/cortical_plasticity.py` | Inter-areal tract learning + `OMP-1` myelination, post-mitosis `PKM` routing-key specialization, & local predictive-coding `V1`/`A1`/`DIVA` dictionaries (zero backprop) | **`B-03`:** Repeated `A→B` correlation strengthens $W_{B \leftarrow A}$ & reduces effective delay, daughter Motes diverge cleanly in `PKM` key space, visual/auditory reconstruction error falls monotonically |
| **`B4`** *(Complete — `v0.7.0`)* | `mote/vocal_waveguide.py` | Time-domain `16+4`-tube Kelly–Lochbaum `12`-DOF articulatory vocal tract (vowels, plosives, fricatives, nasals, muscle coarticulation) + `22 ms`-sidetone babbling curriculum | **`B-04`:** Distinct acoustic signatures across vowels/plosives/fricatives/nasals, smooth coarticulated CV transitions (no clicks), `DIVA` reduces self-sidetone error & imitates target vowel formants |
| **`B5`** *(Complete — `v0.7.0`)* | `mote/phase1_cluster.py`, `mote/live_devices.py`, `mote/observatory.py` | Live 2-PC `H_L ↔ H_R` runner (`10.10.10.0/30` + `192.168.4.0/22` w/ single-PC fallback), PipeWire `24 kHz` duplex audio + `V4L2` webcam adapter, & real-time 64-area Brain Observatory | **`B-05`:** End-to-end live 2-PC sync (`0` torn reads, `< 0.8 ms` `Ch0` RTT, clean single-PC fallback), live device self-test (synthetic + optional mic/cam), Observatory live snapshot & full neonatal-to-first-words benchmark |
| **`T1 / v0.8.0`** *(Complete — `v0.8.0`)* | `lean/MoteInvariants/IsingLayerJSpaceAndWitnessShells.lean`, `mote/{witness_jspace,zpd_curriculum,__main__}.py` | `QCPF v1.3.0` Module 21 (`J'-space` triad, co-moving `NOW` skew-Padé buffer, C2 Witness norm lock, Lee–Yang callosal split, Unsöld `2+6+10+14=32` torque shield, `D_3=13` basis, Chartres period-12 DMN cycle), 5-category (`A–E`) + 3-agent red-team hardening, Universal ZPD DAG compiler (`21` Tier-A + `5` pinned Tier-B schemas, Tarjan SCC gate, CI denylist), and `python3 -m mote` boot CLI (`hr-daemon`, `awake`, `zpd-validate`) | **`T-01`:** `3` Lean modules / `30` zero-`Mathlib` theorems, `63 regs` / `0 B` `SM_86` spills, unswizzled 1-way SMEM, `(2, 64, 128, 4)` zero-copy L2 contiguity, `<= 64 MiB` `0600` streaming checkpoints, causal 1-delay Householder waveguide + `150 ms` block-FDAF AEC, fixed-port `29500/29501` `2 MiB` `Ch1` framing, and full ZPD security/acyclicity verification |

### Seamless Phase-2 Portability Guarantee
Pre-`B1–B5` mathematical lock (**`Mote v0.5.0 / Sprint M5 / Gate M-06`**) is complete: `2` Lean `v4.14.0` modules / `21` theorems, shared-operator `64`-area cohorts (`21.3×` compression) + `16 B` rank-1 Channel-0 tracts, `512 B` `(tau_a, Delta_a)` 6-regime switch carved from existing `opal_sc_crus_raw`, Astra future-obligation epistemic debt, affine shift-stretch plasticity gating, OKHAM `d = 2` homeostat / `K = 16–32` Euler–binomial damper, `96 B` `3 -> 7` Fano callosal sync, Born-marginal-preserving `Y`-steering, `[H_L, H_R, Thalamus]` associator GNW cut, and rank-2 qutrit coherent negation — preserving `8,192 B / 2,560 B / 34,816 B / 818 KiB` byte locks verbatim.

When the `3rd RTX 3090` and `12 × C6320p` Xeon Phi sleds come online later, **nothing in `B1`–`B5` is thrown away**:
- The exact same `64`-area `34,816 B` connectome, `8,192 B / 2,560 B` `uint32` lane-interleaved `NF4` slabs, `PKM` codebooks, and `0600` Merkle brain checkpoints scale straight from `11.22B` Phase-1 silicon neurons to **`86B–271.5B+` Phase-2 rack neurons**, while the `50M` motor seed (`areas 28, 29, 63`) buds horizontally into full robotics control.
