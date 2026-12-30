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
| **System RAM (OS-Visible)** | `64 GB` DDR5 installed → **`58.71 GiB` (`61,561,136 KiB`)** *(~`5.3 GiB` iGPU UMA)* | `64 GB` quad-channel DDR4 → **`60.67 GiB` (`63,614,612 KiB`)** |
| **RAM Currently Available** | **`50.97 GiB` free** (`8.0 GiB` swap) | **`37.99 GiB` free** *(~`54+ GiB` free when external `Hermes` LLM is stopped; `8.0 GiB` swap)* |
| **GPU (`cuda:0`)** | `RTX 3090` (`GA102`, `SM_86`, `82` SMs, `6.00 MiB` L2 / `4.125 MiB` persist max) | `RTX 3090` (`GA102`, `SM_86`, `24,576 MiB` phys, driver `620.73.04`) |
| **GPU PCIe Link** | **PCIe Gen4 ×16** (`16.0 GT/s` max; idles at `2.5 GT/s`) | **PCIe Gen3 ×16** (`8.0 GT/s` X399 link; idles at `2.5 GT/s`) |
| **GPU VRAM (Free / Usable)** | **`23.31 GiB` free / `23.58 GiB` usable** | **`~23.5 GiB` dedicated** *(external `Hermes` `qwen4` job holds `20,916 MiB` until stopped before Tori runs, leaving `2.73 GiB` during co-tenancy)* |
| **Mounted `ext4` Storage** | `nvme0n1`: **`Samsung SSD 9100 PRO 2TB`** (`1.8 TiB`, **`551 GiB` free** on `/`) | `sda2`: `P3-1TB` SATA (`937 GiB`, **`469 GiB` free** on `/`) + `nvme1n1p1`: **`Samsung SSD 9100 PRO 2TB`** (`1.8 TiB`, **`1.4 TiB` free**) |
| **Unmounted Drives *(Untouched)*** | None | `2 × P3-1TB` SATA (NTFS) + `1 × WD_BLACK SN770 500GB` NVMe (NTFS) |
| **Network Chipsets / Board** | `ASUS ProArt B850-CREATOR WIFI NEO` · dual onboard **Realtek `RTL8126` `5GbE` (`5000baseT/Full`)** (`eno1`, `eno2`) | `Alienware 08FN1W` (X399) · dual onboard Killer `E2500` `1GbE` (`enp3s0`, `enp5s0`); kernel `7.0.0-48-generic` includes native `r8169` (`rtl8126a-2/3.fw`) & `atlantic` drivers |
| **Audio Subsystem** | PipeWire `1.6.2` + WirePlumber; Realtek **`ALC1220 Analog`** stereo playback + mic capture + HDMI | Realtek **`ALC3861 Analog/Digital`** + NVIDIA HDMI |
| **Camera (`/dev/video*`)** | **`0` cameras attached** | **`0` cameras attached** |

### Aggregate Live Phase-1 Envelope
- **OS-Visible RAM:** `58.71 + 60.67 =` **`119.38 GiB`** (**`~105+ GiB` free** when Tori runs dedicated; `88.96 GiB` free with `Hermes` `qwen4` active).
- **Dedicated Usable VRAM:** `23.58 + 23.50 ≈` **`47.1 GiB`** (`23.58 + 24.00 = 47.58 GiB` physical; `~26.0 GiB` free during co-tenancy).
- **Free Mounted `ext4` Storage:** `551 GiB` (`PC #1`) + `1,869 GiB` (`PC #2`) = **`2,420 GiB` (`~2.36 TiB`)** immediately usable without touching any NTFS partition.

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
2. **Adaptive Co-Tenant VRAM Sizing on Node 2:** Query `torch.cuda.mem_get_info(0)` at boot. While an external process holds `20.9 GiB` on `HermesPC`, size Tori's Node-2 hot VRAM cache safely to **`1.5–1.7 GiB`** (`~50M` hot-cache neurons backed by `38 GiB` DDR4 warm mantle) so it never OOMs co-tenants. When dedicated (`~23.5 GiB` free), scale seamlessly up to `18–20 GiB` hot VRAM.
3. **CPU ISA Guard (`AVX-512` vs `AVX2 + FMA`):** Node 1 (`9950X`) supports `AVX-512F/BW`, whereas Node 2 (`1950X`) supports **`AVX2 + FMA + SSE4.2` only**. Never emit `AVX-512` instructions on Node 2.
4. **PCIe & Churn Placement (`Gen4 ×16` vs `Gen3 ×16`):** Anchor fast `25 ms` `H_L` language/causal microcircuits, `SC` foveal gaze, `DIVA` `12`-DOF vocal synthesis, and PipeWire `ALC1220` duplex audio on PC #1 (`Gen4 ×16`). Anchor slower `200 ms` theta-integrated `H_R` contextual/prosodic/spatial microcircuits and asynchronous `ShadowDreamVerifierNode` consolidation on PC #2 (`Gen3 ×16`).
5. **Local Disk Quota Guard on PC #1 (`551 GiB` Free):** Cap PC #1's `.mote_state/` NVMe cartridge + CoW budget at **`<= 160 GiB`** so `/` always preserves `>= 390 GiB` free headroom. Place large cold `PBKC` archival cartridges on PC #2's **`1.4 TiB`-free** `Samsung 9100 PRO` NVMe when needed.
6. **Precompiled `SM_86` Kernel Distribution:** Because `HermesPC` lacks a global `/usr/local/cuda/bin/nvcc`, compile `mote_column_moe_sm86.so` on PC #1 and distribute the prebuilt binary alongside `mote/` to PC #2.

---

## 4. Actionable Pre-Run Checklist

1. **Direct Cable IP (`enp5s0` on `HermesPC`) — Complete & Verified:** `10.10.10.1 ↔ 10.10.10.2` (`eno1 ↔ enp5s0`) is active with `autoconnect=yes` and `ipv4.never-default=yes` (`0.152 / 0.243 / 0.349 ms` RTT, `0%` loss, SSH reachable over `10.10.10.2`).
2. **Stop External `Hermes` (`qwen4`) Workload Before Dedicated Tori Runs:** Frees the full `~23.5 GiB` VRAM and `~54+ GiB` DDR4 RAM on `HermesPC` (dynamic `torch.cuda.mem_get_info(0)` probing remains active as a safety guard if co-tenant workloads are ever running).
3. **Webcam & Microphone Placement:** Plug both the USB webcam (`/dev/video0`) and dedicated microphone directly into **PC #1** (`node1_primary`) when ready for live visual and auditory interaction alongside PipeWire `ALC1220` audio.
