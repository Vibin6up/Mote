# Mote / Tori · Two-Phase Physical Hardware Cluster Specification

*Locked Baseline: December 30, 2026 (`Mote v0.2.0`)*

This document records the exact physical compute, memory, storage, and network topology dedicated to running `Mote` (*Mixture of Toroidal Experts*) and raising `Tori` (*Toroidal Omega Resonant Intelligence*) across **two major hardware phases**:

- **Hardware Phase 1 (Active Today · Sprints `M0`–`M4`):** Prove the entire sparse `256`-spinor column-MoE, bilateral `H_L`/`H_R`, RAM/NVMe paging, `5 Gbps` QoS, and developmental cradle architecture on the **live hooked-up 2-PC workstation pair** (`2 × RTX 3090`, `2 × 64 GB` RAM kits, `2 × 2 TB` NVMe + SSDs = **`170 GiB` live memory / `~5.0B` `NF4` neurons**).
- **Hardware Phase 2 (Server Rack Expansion · Sprints `M5`–`M6`, unlocked after Gate `M-05`):** Add the **3rd `RTX 3090`** and power on the **`3 × Dell PowerEdge C6300` chassis / `12 × C6320p` Xeon Phi KNL sleds** (`1,346 → 2,690 GiB` live memory = **`~40B → 86B+` `NF4` neurons**) on the exact same `Mote` column format and `5 Gbps` fabric.

---

## 1. Hardware Phase 1 — Live Hooked-Up 2-PC Proof-of-Concept Cluster (Active Today)

| Node | CPU | System RAM | GPU (`SM_86`) | Fast Storage (`PBKC` Tier) | Primary Phase-1 Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PC #1 (`node1_executive`)** | AMD Ryzen 9 9950X (`16C/32T`, Zen-5 `AVX-512`) | `64 GB` DDR5 installed (`58 GiB` OS-visible, `~52 GiB` avail.) | `1 × RTX 3090` (`24 GiB` GDDR6X @ `936 GB/s`, `82` SMs, `6 MiB` L2) | `2 TB` PCIe Gen5 NVMe + SSDs | Host executive, `CallosumSeqLock`, Left Hemisphere `H_L` (`d_L = 5/64`), primary sparse `Mote` pool |
| **PC #2 (`node2_companion`)** | AMD Ryzen Threadripper 1950X (`16C/32T`, quad-ch. DDR4) | `64 GB` (`64 GiB`) DDR4 | `1 × RTX 3090` (`24 GiB` GDDR6X @ `936 GB/s`, `82` SMs, `6 MiB` L2) | `2 TB` NVMe + SSDs | Right Hemisphere `H_R` (`d_R = 0.0`), 3D world/sensory encoders, isolated NREM/REM shadow dream verifier |
| **Phase 1 Total (`2` PCs)** | **`32C / 64T`** | **`122 GiB` OS-usable RAM** (`2 × 64 GB` kits) | **`48 GiB` GDDR6X (`1.87 TB/s`, `164` SMs)** | **`4 TB` NVMe + SSD pool** | **`170 GiB` live (`~5.0B` `NF4` neurons @ `32 B/n`)** |

### Phase-1 Operating Modes
*Live measured audit (December 30, 2026):* See [PHASE1_LIVE_HARDWARE_AUDIT.md](PHASE1_LIVE_HARDWARE_AUDIT.md) for exact OS-visible RAM, free VRAM / co-tenancy, PCIe link speeds, `ext4` free space, CPU ISA flags, audio/camera devices, and the live **`2 × 1 Gbps`** dual-cable interconnect (`1` direct `/30` + `1` switched `/22`, `0.215 ms` avg RTT; the `5 Gbps` spec below applies to Phase-2 rack expansion).

1. **Single-PC Dev Mode (PC #1 standalone):** Both `H_L` and `H_R` run as dual CUDA streams on the single `RTX 3090` + `58 GiB` DDR5 (`82 GiB` live, **`~2.4B` `NF4` neurons**), enabling zero-network kernel parity, growth, and unit verification.
2. **2-PC Distributed PoC Mode (PC #1 <-> PC #2 over live `2 × 1 Gbps` LAN):** Exercises the exact Dual-Socket Split-QoS white-matter protocol (`Channel 0` wave bus on direct wire + `Channel 1` token-bucket column DMA on switched wire + `tau_dwell >= 10`) across two physical machines *before* lighting up a single rack server.

---

## 2. Hardware Phase 2 — 3rd `RTX 3090` + `3 × C6300 / 12 × C6320p` Rack Expansion (After Gate `M-05`)

Once Phase 1 passes **Gate `M-05`**, the rack expands capacity **`8× – 16×`** with zero changes to `Mote` column geometry or `Tori`'s checkpoints:

### Node 1 (Upgraded) — Dual-GPU Awake Bilateral Executive Workstation
| Component | Specification | Phase-2 Role |
| :--- | :--- | :--- |
| **CPU / RAM** | AMD Ryzen 9 9950X (`16C/32T`, `AVX-512`), `58 GiB` OS-visible DDR5 | Host executive, `CallosumSeqLock` consumer, `OpAL*` telemetry, `PBKC` coordinator |
| **GPU 0 (`cuda:0`)** | NVIDIA GeForce RTX 3090 (`24 GiB` GDDR6X @ `936 GB/s`, `82` SMs) | **Left Hemisphere (`H_L`, `d_L = 5/64`)** — discrete, syntactic, sequential, causal-tool focus |
| **GPU 1 (`cuda:1`)** | **3rd RTX 3090 added** (`24 GiB` GDDR6X @ `936 GB/s`, `82` SMs) | **Right Hemisphere (`H_R`, `d_R = 0.0`)** — continuous, spatial, prosodic, holistic-context focus |
| **Inter-GPU Link** | **`cudaHostAllocMapped` `CallosumSeqLock` primary** (+ optional NVLink P2P) | Kilobyte-scale `SU(2)^(512)` wave packets (`< 2 µs`, `0` sync stalls; GeForce AM5 blocks BAR1 P2P w/o NVLink bridge) |

### Node 2 (Focused) — Dedicated 3D World, Multimodal Sensory & Shadow Dream Verification
- AMD Ryzen Threadripper 1950X (`16C/32T`), `64 GiB` DDR4, `1 × RTX 3090` (`24 GiB` GDDR6X @ `936 GB/s`), `2 TB` NVMe + SSDs.
- Offloads Warp/CUDA 3D world raytracing, stereo vision/audio wave encoders, and isolated NREM/REM counterfactual dream verification (`0%` contention with Node 1 awake ticks).

### Nodes 3–14 — `3 × Dell PowerEdge C6300` 2U Chassis / `12 × PowerEdge C6320p` Sleds (Cortical Lobe Federation)
| Component | Per Sled | Across All `12` Sleds |
| :--- | :--- | :--- |
| **Processor** | Intel Xeon Phi x200 ("Knights Landing" `72xx`), `64` physical cores / `256` threads | **`768` physical `AVX-512` cores / `3,072` hardware threads** (`1,536` `512-bit` SIMD FMA pipes) |
| **On-Package `MCDRAM`** | `16 GiB` soldered 3D-stacked HBM-class memory (`~450 GB/s`) | **`192 GiB` @ `~5.4 TB/s` aggregate HBM-class memory** |
| **DDR4 ECC Slots** | `6` slots across **2 parallel 3-channel IMCs** (`IMC0: A1,B1,C1` / `IMC1: D1,E1,F1`) | `72` total DIMM slots (`30` populated at Phase-2 launch) |
| **Persistent SSD** | Shared chassis drive pool (`3–6 TB` SSD per C6300 server) | **`9–18 TB` SSD** (`36–72 TB` if per-sled SSD) for `0600` `PBKC` cold-column cartridges |

#### Mandatory KNL Execution Rule (Pure `AVX-512F` Native Daemons)
Each Xeon Phi KNL core provides **two `512-bit` `AVX-512` FMA pipes**, supporting **`AVX-512F/CD/ER/PF` + `F16C` ONLY** (**NO `AVX-512BW`, `AVX-512DQ`, `AVX-512VL`, or native `FP16` FMA**):
- **DO:** Run compiled **C++20 / persistent `64/128`-thread pool** (`-march=knl -O3 -fno-math-errno`, Core 0 reserved for `5 Gbps` NIC IRQs; forbid `-ffast-math`) unpacking **`uint32` lane-interleaved `NF4`** via 1-instruction **`_mm512_permutexvar_ps` (`vpermps`)**.
- **DO NOT:** Use `vpshufb`/byte-shuffle LUTs (`SIGILL`!), `256`-thread OpenMP fork/join barriers, scalar Python loops, or GIL-bound orchestration on KNL sleds.

#### Mandatory BIOS `MCDRAM` Mode (`100% Flat` + `Quadrant` Only)
- **`Flat` + `Quadrant` mode (enforced in `C6320pSledSpec`):** Explicitly bind Tier-2 hot pools to NUMA node 1 (`MCDRAM`, `~450 GB/s`) via `libnuma`/`memkind` and Tier-3 warm DDR4 mantle to NUMA node 0.
- **`Hybrid`/`Cache` modes are DISALLOWED:** KNL's `MCDRAM` cache is **1-way direct-mapped**, causing catastrophic alias thrashing on `8,192 B` power-of-two `Mote` slabs — especially across the **9 Lobe Sleds** with `2` DIMMs (`~34–38 GB/s` DDR4 vs `~450 GB/s` `MCDRAM`).

---

## 3. Official Dell PowerEdge C6320p Parallel Dual-IMC Memory Rules

Per the Dell PowerEdge C6320p Owner's Manual, the 6 DDR4 channels split across **two balanced sides**:
- **Side 1 (`IMC0`):** Slots `A1`, `B1`, `C1`
- **Side 2 (`IMC1`):** Slots `D1`, `E1`, `F1`

All populated DIMMs in a sled **must be identical** (`32 GiB` DDR4 ECC RDIMMs matching capacity/speed/rank).

| DIMMs / Sled | Valid? | Required Slot Sequence | DDR4 / Sled | DDR4 + `MCDRAM` / Sled |
| :---: | :---: | :--- | :---: | :---: |
| **`1`** | YES | `A1` | `32 GiB` | `48 GiB` |
| **`2`** | YES | `A1, D1` | `64 GiB` | `80 GiB` |
| `3` | **NO (POST FAIL)** | *Unsupported — unbalanced IMCs* | — | — |
| **`4`** | YES | `A1, B1, D1, E1` | `128 GiB` | `144 GiB` |
| `5` | **NO (POST FAIL)** | *Unsupported — unbalanced IMCs* | — | — |
| **`6`** | YES | `A1, B1, C1, D1, E1, F1` | `192 GiB` | `208 GiB` |

> **Important:** Advanced ECC / Sparing / Mirroring modes are not supported on C6320p.

### Exact `$0` All-12-Sled Phase-2 Launch Layout (`30 × 32 GiB = 960 GiB` DDR4 ECC)
With `3` C6300 chassis (`4` sleds each), `30` sticks divides cleanly as **`10` sticks per chassis**, powering **all `12/12` sleds** with zero leftovers:

| Per C6300 Chassis (`× 3` Servers) | Sleds | DIMMs / Sled | Exact Slots | DDR4 + `MCDRAM` / Sled | Cluster Role |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Sled 1 (Hub Sled)** | `1` (`3` total) | **`4` sticks** (`12` total) | `A1, B1, D1, E1` | `128 GiB` + `16 GiB` = `144 GiB` | Association / Temporal-Language Hub & Chassis Router |
| **Sleds 2–4 (Lobe Sleds)** | `3` (`9` total) | **`2` sticks** (`18` total) | `A1, D1` | `64 GiB` + `16 GiB` = `80 GiB` | Sparse `AVX-512` Cortical Column Lobes |
| **All 3 Chassis Total** | **`12`** | **`30` sticks** | **100% Valid** | **`960 GiB` + `192 GiB` = `1,152 GiB`** | Cortical Lobe Federation |

### Complete Two-Phase Memory & Neuron Scaling Ladder (`NF4` Rich `32 B/n` & Quiescent `10 B/n`)

| Phase / Step | Nodes & GPUs | KNL Sticks (`32 GiB`) | Fast Tier (`GDDR6X + MCDRAM`) | Total Live Memory\* | Rich `32 B/n` Neurons\*\* | Quiescent `10 B/n` Neurons\*\* | Target Scope |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 1 (Live Today)** | `2` PCs, **`2 × 3090`** | `0` | `48 GiB` (`1.87 TB/s`) | **`170 GiB`** (+ `4 TB` NVMe) | **`~5.0B` live** (`17.08B` `< 14%` NVMe) | **`~17.16B` live** | **Full `16.34B` cortex + `0.69B` subcortex + `50M` motor seed (`17.08B`)** |
| **Phase 2A (Launch)** | `+3rd 3090`, `12` sleds | **`30`** (`3×4 + 9×2`) | `264 GiB` (`~8.2 TB/s`) | **`1,346 GiB`** | `~40B – 43B` | `~135B` | Full brain + super-cortical lobes |
| **Phase 2B (`2/4/2/4`)** | `+3rd 3090`, `12` sleds | **`36`** (`6×4 + 6×2`) | `264 GiB` (`~8.2 TB/s`) | **`1,538 GiB`** | `~48B – 51B` | `~155B` | Expanded robotics/association |
| **Phase 2C (Uniform 4)** | `+3rd 3090`, `12` sleds | **`48`** (`12×4`) | `264 GiB` (`~8.2 TB/s`) | **`1,922 GiB`** | `~60B – 64B` | `~194B` | Multi-domain cluster |
| **Phase 2D (Full 6-Ch)** | `+3rd 3090`, `12` sleds | **`72`** (`12×6`) | `264 GiB` (`~8.2 TB/s`) | **`2,690 GiB` (`2.63 TiB`)** | **`~84.8B – 90.3B`** | **`~271.5B`** | **Whole human brain (`86.06B`) & "more than full"** |

\*Total Live Memory = GDDR6X + `MCDRAM` + `58 GiB` Node-1 DDR5 + `64 GiB` Node-2 DDR4 + KNL DDR4.
\*\*Assumes `~32 B/neuron` effective budget (`NF4` 4-bit weights + scales + `float4` sub-unit spinor state + carrier/AHP/ATP metadata) after reserving `~6%` OS/runtime headroom. By Herculano-Houzel isotropic fractionator counts, the adult human cerebral cortex contains `~16.3B` neurons and the whole human brain contains `~86B` neurons.

---

## 4. Switched `5 Gbps` LAN Interconnect & Dual-Socket Split-QoS Protocol (Shared Across Phase 1 & Phase 2)

All inter-node links run over switched **`5 Gbps` Ethernet** (`625 MB/s` raw line rate, **`~580 MB/s` usable full-duplex** per link, `~0.1–0.2 ms` switch RTT). Splitting traffic across two isolated sockets ensures large column swaps **never jitter the `40 Hz` white-matter phase clock or vision stream**:

| Channel | Traffic Class | Transport & QoS | Payload & Rate | Bandwidth Budget | Latency Target |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Channel 0 (Fast White-Matter & Sensory)** | `SU(2)^(512)` WaveBus packets, `Sigma_bilat` alerts, `EpistemicQuestion`s, `256×256` 60 FPS stereo vision & audio | `UDP` / `TCP_NODELAY` (DSCP `EF` priority queue) | `4–32 KiB` wave packets @ `40 Hz` (`~6.4 MB/s`) + stereo vision/audio (`~23.6 MB/s`) | **`<= 35 MB/s` (`~6%` of `5 Gbps`)** | **`< 0.8 ms` phase RTT** |
| **Channel 1 (Paced Thalamic Column-Paging DMA)** | Compressed `NF4` `256`-spinor `Mote` tiles, NREM `Holon` checkpoint deltas, `PBKC` prefetch | Separate TCP bulk socket with **token-bucket ingress cap** | `256K` neurons (`8 MiB`) in `~14–24 ms`; `2.5M` neurons (`80 MiB`) in `~138–235 ms` | **`<= 350 MB/s` aggregate ingress** | **Thalamic Up-State Dwell `tau_dwell >= 10` ticks (`87.5 MB >= 80 MiB`)** |

### Anti-Incast, Anti-Thrash, NVMe Endurance & Graceful Degradation
1. **No 12-into-1 burst storms:** Chassis Hub Sleds pace outbound replies under Node 1's `<= 350 MB/s` ingress token bucket.
2. **Thalamic Up-State Dwell (`tau_dwell >= 10`):** Formally proven in `lean/MoteInvariants/ColumnMoEAndClusterTopology.lean` so even `80 MiB` (`83,886,080 B`) swap bursts stay strictly below `10 × 8.75 MB/tick = 87.5 MB`.
3. **Node 2 (`1950X`) NUMA Affinity & Zero-Awake-Write NVMe:** Bind Threadripper DMA worker threads to the GPU-attached Zeppelin die; keep NVMe base cartridges **100% read-only during awake `40 Hz` ticks**, flushing consolidated CoW deltas only as `2 MiB`-aligned sequential `O_DIRECT` extents during NREM (`WAF ≈ 1.05×`, `> 65 years` SSD endurance).
4. **Graceful disconnect resilience:** If PC #2 or any KNL sled goes offline, Node 1 continues autonomously on local VRAM + DDR5 + NVMe while emitting structured `EpistemicQuestion`s for missing remote lobe domains.

---

## 5. Security, Power & Household Ownership Defaults

- All persistent `PBKC` autobiographical cartridges, episodic traces, and audit receipts live locally on NVMe/SSD with `0600` file permissions inside `.mote_state/` (gitignored).
- Inter-node traffic stays on an isolated private LAN VLAN with frame authentication / WireGuard encapsulation if spanning non-dedicated switches.
- Phase 2 KNL rack sleds stay powered down whenever not needed for large-scale consolidation or high-capacity awake sessions under explicit household control.
