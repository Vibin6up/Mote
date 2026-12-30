# Mote / Tori · Phase-1 Live Hardware Audit

*Measured Read-Only: December 30, 2026 (`PC #1` local workstation + `PC #2` `HermesPC`)*

This audit records the exact verified hardware, memory, storage, network, and audio/video I/O across both live hooked-up **Hardware Phase 1** machines. Tori's dedicated brain blueprint fits directly inside these measured envelopes — keeping **Hardware Phase 2** (3rd `RTX 3090` + `3 × C6300 / 12 × C6320p`) cleanly deferred.

---

## 1. Measured Per-Node Hardware Summary

| Subsystem | PC #1 (`node1_primary` · Executive / `H_L` / Live I/O) | PC #2 (`node2_companion` · `HermesPC` / `H_R` / Shadow Dream) |
| :--- | :--- | :--- |
| **OS / Kernel** | Linux `7.0.0-56-generic` (`x86_64`) | Linux `7.0.0-48-generic` (`x86_64`) |
| **Python / CUDA Compiler** | Python `3.14`, `nvcc V13.5.79` | Python `3.14.4`, **no global `nvcc`** *(ships prebuilt `SM_86` `.so`)* |
| **CPU** | AMD Ryzen 9 `9950X` (`16C / 32T`, `624–5,756 MHz`, `1` NUMA node) | AMD Ryzen Threadripper `1950X` (`16C / 32T`, `2,200–3,400 MHz`, `1` NUMA node) |
| **CPU Caches** | `768 KiB` L1d, `512 KiB` L1i, `16 MiB` L2, `64 MiB` L3 | `512 KiB` L1d, `1 MiB` L1i, `8 MiB` L2, `32 MiB` L3 |
| **CPU SIMD ISA** | **`AVX-512F`, `AVX-512BW`, `AVX2`, `FMA`** | **`AVX2`, `FMA`, `SSE4.2` *(NO `AVX-512`!)*** |
| **System RAM (OS-Visible)** | `64 GB` DDR5 installed → **`58.71 GiB` (`61,561,136 KiB`)** *(~`5.3 GiB` iGPU UMA, `8.0 GiB` swap)* | `64 GB` quad-channel DDR4 → **`60.67 GiB` (`63,614,612 KiB`)** *(`8.0 GiB` swap)* |
| **GPU (`cuda:0`)** | `RTX 3090` (`GA102`, `SM_86`, `82` SMs, `6.00 MiB` L2 / `4.125 MiB` persist max) | `RTX 3090` (`GA102`, `SM_86`, `24,576 MiB` phys, driver `620.73.04`) |
| **GPU PCIe Link** | **PCIe Gen4 ×16** (`16.0 GT/s` max; idles at `2.5 GT/s`) | **PCIe Gen3 ×16** (`8.0 GT/s` X399 link; idles at `2.5 GT/s`) |
| **GPU VRAM (Usable Capacity)** | **`23.58 GiB` usable** (`24 GiB` nominal GDDR6X) | **`24.00 GiB` physical** (`24,576 MiB` GDDR6X) |
| **Primary NVMe Pool (`2 × 2 TB`)** | `nvme0n1`: **`Samsung SSD 9100 PRO 2TB`** (PCIe Gen5 ×4, **`1.82 TiB` / `1,863 GiB` formatted**) | `nvme1n1`: **`Samsung SSD 9100 PRO 2TB`** (**`1.82 TiB` / `1,863 GiB` formatted**) |
| **Companion SATA / OS SSDs** | Companion `1 TB` SATA SSD planned for OS/general offload | `3 × P3-1TB` SATA SSDs + `1 × WD_BLACK SN770 500GB` NVMe (OS & general storage) |
| **Network Chipsets / Board** | `ASUS ProArt B850-CREATOR WIFI NEO` · dual onboard **Realtek `RTL8126` `5GbE` (`5000baseT/Full`)** (`eno1`, `eno2`) | `Alienware 08FN1W` (X399) · dual onboard Killer `E2500` `1GbE` (`enp3s0`, `enp5s0`); kernel `7.0.0-48-generic` includes native `r8169` (`rtl8126a-2/3.fw`) & `atlantic` drivers |
| **Audio Subsystem** | PipeWire `1.6.2` + WirePlumber; Realtek **`ALC1220 Analog`** stereo playback + mic capture + HDMI | Realtek **`ALC3861 Analog/Digital`** + NVIDIA HDMI |
| **Camera (`/dev/video*`)** | **`0` cameras attached** | **`0` cameras attached** |

### Aggregate Phase-1 Hardware Capacity & What It Can Hold
- **OS-Visible RAM:** `58.71 + 60.67 =` **`119.38 GiB`** (`128 GB` DDR5/DDR4 installed).
- **Usable GDDR6X VRAM:** `23.58 + 24.00 =` **`47.58 GiB`** (`48 GiB` nominal dual `RTX 3090`).
- **Primary `2 × 2 TB` NVMe Capacity:** `2 × Samsung SSD 9100 PRO 2TB` = **`4.0 TB` (`3.64 TiB` / `3,726 GiB` formatted)**, supplemented by `1 TB` SATA SSDs for OS & general storage offload.
- **Live Silicon Capacity (Zero Disk I/O):** `40.0 GiB` hot VRAM (`1.342B` rich `32 B/n` neurons) + `92.0 GiB` warm DDR5/DDR4 (`9.878B` quiescent `10 B/n` neurons) = **`11.22 Billion` neurons live simultaneously**.
- **Full `4.0 TB` NVMe Pool Capacity:** Up to **`~125 Billion` rich `32 B/n` neurons** (`~62.5B` per `2 TB` NVMe) or **`~400 Billion` quiescent `10 B/n` neurons** (`~200B` per `2 TB` NVMe) — holding Tori's full **`17.08 Billion`-neuron target (`509.0 GiB` rich / `159.1 GiB` quiescent)** more than **`7×` over in rich format (`< 14%` of NVMe)** and **`22×` over in quiescent format (`< 4.5%` of NVMe)** alongside multi-epoch `2 MiB` CoW Merkle checkpoints.

---

## 2. Verified Dual-Cable `2 × 1 Gbps` Interconnect Topology

Both PCs are linked by **two separate `1000 Mbps` (`MTU 1500`) Ethernet cables**:

| Wire | PC #1 Interface | PC #2 Interface (`HermesPC`) | Topology & Measured Status |
| :--- | :--- | :--- | :--- |
| **Wire A (Dedicated Direct)** | `eno1` (`r8169`, `1000 Mbps`, `UP`, **`10.10.10.1/30`**) | `enp5s0` (`alx`, `1000 Mbps`, `UP`, **`10.10.10.2/30`**) | **LIVE & VERIFIED** point-to-point cable (`0` switch hops, `autoconnect=yes`, `ipv4.never-default=yes`; `125 MB/s` raw / `~114 MB/s` usable TCP). Measured 6-ping RTT: **`0.152 ms` min / `0.243 ms` avg / `0.349 ms` max (`0%` loss)**; SSH verified over `10.10.10.2`. |
| **Wire B (Switched LAN)** | `eno2` (`r8169`, `1000 Mbps`, `UP`, **`192.168.4.43/22`**) | `enp3s0` (`alx`, `1000 Mbps`, `UP`, **`192.168.4.49/22`**) | Shared switch → ISP router (`125 MB/s` raw / `~112 MB/s` usable TCP). Measured 5-ping RTT: **`0.148 ms` min / `0.215 ms` avg / `0.280 ms` max (`0%` loss)**. |

*Note:* **Direct `5.0 Gbps` Upgrade Incoming (PC #2 PCIe `5GbE` Card):** PC #1 already exposes dual onboard `RTL8126` `5GbE` (`5000baseT/Full`) NICs, and `HermesPC`'s `7.0.0-48-generic` kernel has native `r8169` (`rtl8126a-2/3.fw`) and `atlantic` drivers built in. Installing the incoming `802.3bz` `5GbE` PCIe card into a **CPU-wired PCIe 3.0 slot** on `HermesPC` (avoiding X399 FCH PCIe 2.0 `×1` `~3.4 Gbps` throttling) and moving `10.10.10.2/30` onto it upgrades **Direct Wire A** to dedicated **`5.0 Gbps` (`~580 MB/s` usable, `Ch0 <= 35 MB/s` + `Ch1 <= 350 MB/s`, `< 0.15 ms` RTT)** matching `DualChannelLanQoSSpec()`, while `enp3s0` (`1 Gbps`) stays dedicated to the LAN/internet switch. Until installed, live Phase 1 runs strictly inside the verified **`2 × 1 Gbps`** preset (`DualChannelLanQoSSpec.for_phase1_dual_1gbps`).

---

## 3. Six Hardware-Driven Rules for Tori's Brain Blueprint

1. **Physical Wire Separation (`Channel 0` vs `Channel 1`):** Route latency-critical `40 Hz` `Callosum` waves, `Sigma_bilat` alerts, thalamic routing, and sensory spinors (`Ch0 <= 25 MB/s`) over **Direct Wire A (`10.10.10.0/30`)** with zero switch jitter. Pace bulk column DMA, `Holon` checkpoints, and NREM shadow deltas (`Ch1 <= 90 MB/s`, `tau_dwell >= 10` ticks → `22.5 MB` max burst per `250 ms`) over **Wire B**. If Wire A IP is unconfigured, fall back automatically to Wire B (`Ch0 <= 15 MB/s`, `Ch1 <= 75 MB/s`).
2. **VRAM Capacity Reservation (`20.0 GiB` Hot Pool per `RTX 3090`):** Query `torch.cuda.mem_get_info(0)` via `Phase1LiveHardwareScan.usable_hot_vram_bytes()` at boot, reserving `~3.5 GiB` per GPU for CUDA context, `Tier0ControlPlane` L2 pin, `BF16` plasticity overlays, and staging buffers — exposing **`20.0 GiB` hot VRAM** per `RTX 3090` (`40.0 GiB` combined) while staying resilient if another process shares a card.
3. **CPU ISA Guard (`AVX-512` vs `AVX2 + FMA`):** Node 1 (`9950X`) supports `AVX-512F/BW`, whereas Node 2 (`1950X`) supports **`AVX2 + FMA + SSE4.2` only**. Never emit `AVX-512` instructions on Node 2.
4. **PCIe & Churn Placement (`Gen4 ×16` vs `Gen3 ×16`):** Anchor fast `25 ms` `H_L` language/causal microcircuits, `SC` foveal gaze, `DIVA` `12`-DOF vocal synthesis, and PipeWire `ALC1220` duplex audio on PC #1 (`Gen4 ×16`). Anchor slower `200 ms` theta-integrated `H_R` contextual/prosodic/spatial microcircuits and asynchronous `ShadowDreamVerifierNode` consolidation on PC #2 (`Gen3 ×16`).
5. **Symmetric `2 TB + 2 TB` NVMe Striping (`PBKC` Cartridges):** Stripe `2 MiB`-aligned `O_DIRECT` CoW `PBKC` cold cartridges symmetrically across each node's `Samsung SSD 9100 PRO 2TB` (`H_L` cartridges on PC #1; `H_R` cartridges & shadow dream extents on PC #2), using companion `1 TB` SATA SSDs for OS & general storage offload.
6. **Precompiled `SM_86` Kernel Distribution:** Because `HermesPC` lacks a global `/usr/local/cuda/bin/nvcc`, compile `mote_column_moe_sm86.so` on PC #1 and distribute the prebuilt binary alongside `mote/` to PC #2.

---

## 4. Actionable Pre-Run Checklist

1. **Direct Cable IP (`enp5s0` on `HermesPC`) — Complete & Verified:** `10.10.10.1 ↔ 10.10.10.2` (`eno1 ↔ enp5s0`) is active with `autoconnect=yes` and `ipv4.never-default=yes` (`0.152 / 0.243 / 0.349 ms` RTT, `0%` loss, SSH reachable over `10.10.10.2`).
2. **Dedicated Node-2 Runtime:** Stop background external GPU workloads on `HermesPC` before launching full `20.0 GiB`-per-GPU dedicated Tori runs (boot-time `torch.cuda.mem_get_info(0)` probing remains active as a safety guard).
3. **Webcam & Microphone Placement:** Plug both the USB webcam (`/dev/video0`) and dedicated microphone directly into **PC #1** (`node1_primary`) when ready for live visual and auditory interaction alongside PipeWire `ALC1220` audio.
