# Mote / Tori · Physical Hardware Cluster Specification

*Locked Baseline: December 30, 2026 (`Mote v0.1.0`)*

This document records the exact physical compute, memory, storage, and network topology dedicated to running `Mote` (*Mixture of Toroidal Experts*) and raising `Tori` (*Toroidal Omega Resonant Intelligence*). All capacities are grounded in exact hardware specifications and official OEM population rules.

---

## 1. Full Cluster Inventory (`14` Compute Nodes Total)

### Node 1 — Primary Awake Bilateral Executive Workstation
| Component | Specification | Assigned Role |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 9950X (`16` Zen-5 cores / `32` threads, `AVX-512`) | Host executive, `CallosumSeqLock` consumer, `OpAL*` policy telemetry, `PBKC` coordinator |
| **System RAM** | `58 GiB` DDR5 (`~52 GiB` available working pool) | Pinned staging ring buffers, `Holon` episodic indices, zero-copy host snapshots |
| **GPU 0 (`cuda:0`)** | NVIDIA GeForce RTX 3090 (`SM_86`, `24 GiB` GDDR6X @ `936 GB/s`, `82` SMs, `6 MiB` L2) | **Left Hemisphere (`H_L`, `d_L = 5/64`)** — discrete, syntactic, sequential, causal-tool focus |
| **GPU 1 (`cuda:1`)** | NVIDIA GeForce RTX 3090 (`SM_86`, `24 GiB` GDDR6X @ `936 GB/s`, `82` SMs, `6 MiB` L2) | **Right Hemisphere (`H_R`, `d_R = 0.0`)** — continuous, spatial, prosodic, holistic-context focus |
| **Inter-GPU Link** | PCIe 4.0 P2P (+ `pin_memory=True` host `CallosumSeqLock`) | Kilobyte-scale `SU(2)^(512)` `BilateralCallosalBridge` wave packets (`0` `cuda.synchronize()` host stalls) |

*Aggregate Node 1 GPU Tier:* `48 GiB` GDDR6X @ `1.87 TB/s`, `164` SMs, `2 × <= 4.25 MiB` L2-pinned control planes.

---

### Node 2 — Embodied 3D World, Multimodal Sensory & Shadow Dream Verification
| Component | Specification | Assigned Role |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen Threadripper 1950X (`16` cores / `32` threads, quad-channel DDR4) | Physics stepping, audio/cochlear DSP, dataset curation, blind evaluator harness |
| **System RAM** | `64 GiB` DDR4 | World scene cache, replay ring buffers, isolated shadow verification splits |
| **GPU 0** | NVIDIA GeForce RTX 3090 (`SM_86`, `24 GiB` GDDR6X @ `936 GB/s`, `82` SMs, `6 MiB` L2) | Warp/CUDA 3D sanctuary rendering, stereo vision + audio wave encoders, isolated NREM/REM counterfactual dream verification (`0%` contention with Node 1 awake ticks) |

---

### Nodes 3–14 — `3 × Dell PowerEdge C6300` 2U Chassis / `12 × PowerEdge C6320p` Sleds
| Component | Per Sled | Across All `12` Sleds |
| :--- | :--- | :--- |
| **Processor** | Intel Xeon Phi x200 ("Knights Landing" `72xx`), `64` physical cores / `256` threads | **`768` physical `AVX-512` cores / `3,072` hardware threads** (`1,536` `512-bit` SIMD FMA pipes) |
| **On-Package `MCDRAM`** | `16 GiB` soldered 3D-stacked HBM-class memory (`~450 GB/s`) | **`192 GiB` @ `~5.4 TB/s` aggregate HBM-class memory** |
| **DDR4 ECC Slots** | `6` slots across **2 parallel 3-channel IMCs** (`IMC0: A1,B1,C1` / `IMC1: D1,E1,F1`) | `72` total DIMM slots (`30` populated today) |
| **Persistent SSD** | Shared chassis drive pool (`3–6 TB` SSD per C6300 server) | **`9–18 TB` SSD** (`36–72 TB` if per-sled SSD) for `0600` `PBKC` cold-column & autobiographical cartridges |

#### Mandatory KNL Execution Rule (`AVX-512` Native Daemons)
Each Xeon Phi KNL core provides **two `512-bit` `AVX-512` FMA pipes** capable of packing **`4` `float4` `SU(2)` spinors per `zmm` register** (with low single-thread IPC compared to Zen-5). Therefore:
- **DO:** Run compiled **C++20 / OpenMP / `AVX-512` column daemons** (`-march=knl -O3 -fno-math-errno`) operating directly on contiguous SOA/AOSOA `256`-spinor `Mote` tiles and `NF4` lookup blocks inside `MCDRAM`.
- **DO NOT:** Run scalar Python loops, eager PyTorch dispatch, or GIL-bound orchestration on KNL sleds.

#### Recommended BIOS `MCDRAM` Mode
- **`Flat` mode** (preferred for deterministic column pinning via `numactl --membind=1` for Tier-2 hot association/DMN columns and `--membind=0` for Tier-3 warm DDR4 mantle), OR
- **`Hybrid` mode** (`8 GiB` direct-mapped L3 cache + `8 GiB` explicit flat scratchpad) when paging unpredictably across large `DDR4` regions.
- Use **Quadrant** clustering mode for balanced latency across the 2D mesh without extra NUMA sub-node fragmentation.

---

## 2. Official Dell PowerEdge C6320p Parallel Dual-IMC Memory Rules

Per the Dell PowerEdge C6320p Owner's Manual, the single-socket Xeon Phi processor routes its 6 DDR4 channels across **two balanced sides**:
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

---

## 3. Exact `$0` All-12-Sled Layout Today (`30 × 32 GiB = 960 GiB` DDR4 ECC)

With `3` C6300 chassis (`4` sleds each), `30` sticks divides symmetrically as **`10` sticks per chassis**, powering **all `12/12` sleds today** (unlocking the full `192 GiB` `MCDRAM` + `768` `AVX-512` cores with zero leftovers):

| Per C6300 Chassis (`× 3` Servers) | Sleds | DIMMs / Sled | Exact Slots | DDR4 + `MCDRAM` / Sled | Cluster Role |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Sled 1 (Hub Sled)** | `1` (`3` total) | **`4` sticks** (`12` total) | `A1, B1, D1, E1` | `128 GiB` + `16 GiB` = `144 GiB` | Association / Temporal-Language Hub & Chassis Router |
| **Sleds 2–4 (Lobe Sleds)** | `3` (`9` total) | **`2` sticks** (`18` total) | `A1, D1` | `64 GiB` + `16 GiB` = `80 GiB` | Sparse `AVX-512` Cortical Column Lobes |
| **Chassis Subtotal** | `4` | `10` sticks | Valid POST | `320 GiB` + `64 GiB` = `384 GiB` | — |
| **All 3 Chassis Total** | **`12`** | **`30` sticks** | **100% Valid** | **`960 GiB` + `192 GiB` = `1,152 GiB`** | Cortical Lobe Federation |

### Symmetric Upgrade Ladder (`32 GiB` DDR4 ECC RDIMMs)

| Milestone | Added Sticks | Total Sticks | Sled Distribution (`12` Sleds) | KNL DDR4 | Total Live Cluster Memory\* | Est. Live `NF4` Neurons (`@ 32 B/n`)\*\* |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Baseline (Today)** | `+0` | **`30`** | `3×4` + `9×2` (`10`/chassis) | `960 GiB` | **`1,346 GiB`** | **`~40B – 43B`** (`~2.5×` human cortex) |
| **Step A (`2/4/2/4`)** | `+6` | **`36`** | `6×4` + `6×2` (`12`/chassis) | `1,152 GiB` | **`1,538 GiB`** | `~48B – 51B` |
| **Step B (Uniform 4)** | `+18` | **`48`** | `12×4` (`16`/chassis) | `1,536 GiB` | **`1,922 GiB`** | `~60B – 64B` |
| **Step C (Full 6-Ch)** | `+42` | **`72`** | `12×6` (`24`/chassis) | `2,304 GiB` | **`2,690 GiB` (`2.63 TiB`)** | **`~86B – 95B`** (`1:1` whole human brain) |

\*Total Live Cluster Memory = `72 GiB` GDDR6X (`3 × RTX 3090`) + `192 GiB` `MCDRAM` (`12 × 16 GiB`) + `58 GiB` Node 1 DDR5 + `64 GiB` Node 2 DDR4 + KNL DDR4 (`960 → 2,304 GiB`).
\*\*Neuron estimates assume `~32 B/neuron` effective budget (`NF4` 4-bit synaptic weights + group scales + `float4` sub-unit spinor state + carrier/AHP/ATP metadata) after reserving OS/runtime headroom (~5–8%). By Herculano-Houzel isotropic fractionator counts, the adult human cerebral cortex contains `~16.3B` neurons and the whole human brain (including `~69B` cerebellar granule cells) contains `~86B` neurons.

---

## 4. Switched `5 Gbps` LAN Interconnect & Dual-Socket Split-QoS Protocol

All inter-node links run over switched **`5 Gbps` Ethernet** (`625 MB/s` raw line rate, **`~580 MB/s` usable full-duplex** per link after Ethernet/IP/TCP framing, `~0.1–0.2 ms` switch RTT).

To guarantee that large cortical column transfers **never jitter the `40 Hz` white-matter phase clock or live vision stream**, `Mote` splits all inter-node traffic across two strictly isolated sockets/queues:

| Channel | Traffic Class | Transport & QoS | Payload & Rate | Bandwidth Budget | Latency Target |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Channel 0 (Fast White-Matter & Sensory)** | `SU(2)^(512)` WaveBus packets, `Sigma_bilat` alerts, `EpistemicQuestion`s, `256×256` 60 FPS stereo vision & cochlear audio | `UDP` / `TCP_NODELAY` (DSCP `EF` / strict priority queue) | `4–32 KiB` wave packets @ `40 Hz` (`~6.4 MB/s`) + stereo vision/audio (`~23.6 MB/s`) | **`<= 35 MB/s` (`~6%` of `5 Gbps`)** | **`< 0.8 ms` phase RTT** |
| **Channel 1 (Paced Thalamic Column-Paging DMA)** | Compressed `NF4` `256`-spinor `Mote` tiles (`~12 KiB/tile`), NREM `Holon` checkpoint deltas, `PBKC` prefetch | Separate TCP bulk socket with **token-bucket ingress cap** | `256K` neurons (`8 MiB`) in `~14–24 ms`; `2.5M` neurons (`80 MiB`) in `~138–235 ms` | **`<= 350 MB/s` aggregate ingress** | **Thalamic Up-State Dwell `tau_dwell >= 8–16` ticks** |

### Anti-Incast & Anti-Thrash Rules
1. **No 12-into-1 burst storms:** Chassis Hub Sleds (Sled 1 per C6300) aggregate and pace outbound column-page replies under the `<= 350 MB/s` Node 1 ingress token bucket so the switch egress buffer never drops Channel 0 wave packets.
2. **Thalamic Up-State Dwell (`tau_dwell`):** Once a `Mote` column bundle is paged into Node 1 VRAM, it remains resident for at least `tau_dwell` cognitive ticks (typically `8–16` ticks at `40 Hz` = `200–400 ms`), ensuring Channel 1 amortized bandwidth stays strictly below the anti-incast ceiling (formally proven in `lean/MoteInvariants/ColumnMoEAndClusterTopology.lean`).
3. **Graceful Disconnect Resilience:** If any KNL sled goes offline or reboots, Node 1 `H_L`/`H_R` continues operating autonomously on local VRAM + DDR5 columns while surfacing a structured `EpistemicQuestion` for missing distant lobe domains — zero hard crash.

---

## 5. Security, Power & Household Ownership Defaults

- All persistent `PBKC` autobiographical cartridges, episodic traces, and audit receipts are saved locally with `0600` file permissions inside `.mote_state/` (gitignored).
- All inter-node traffic stays on an isolated private LAN VLAN with mutual pre-shared frame authentication / HMAC or WireGuard encapsulation when spanning non-dedicated switches.
- Power budgeting tracks watts per active node and lets `Tori` enter low-power single-workstation quiet sleep (powering down KNL lobes during idle nights via wake-on-LAN / scheduled consolidation windows under explicit household control).
