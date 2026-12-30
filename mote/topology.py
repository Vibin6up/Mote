# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Physical cluster topology, C6320p dual-IMC DIMM rules, and dual-socket 5 Gbps QoS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

# Official Dell PowerEdge C6320p dual-IMC slot map:
# Side 1 (IMC0): A1, B1, C1  |  Side 2 (IMC1): D1, E1, F1
# 3 and 5 DIMMs are unsupported and fail POST.
C6320P_SLOT_SEQUENCE: Dict[int, Tuple[str, ...]] = {
    1: ("A1",),
    2: ("A1", "D1"),
    4: ("A1", "B1", "D1", "E1"),
    6: ("A1", "B1", "C1", "D1", "E1", "F1"),
}

C6320P_VALID_DIMM_COUNTS: Tuple[int, ...] = (1, 2, 4, 6)
BYTES_PER_GIB: int = 1024 ** 3


@dataclass(frozen=True)
class C6320pSledSpec:
    """Validated specification for a single Dell PowerEdge C6320p (Xeon Phi KNL) sled."""

    chassis_id: int
    sled_id: int
    role: str
    dimm_count: int
    dimm_size_gib: int = 32
    mcdram_gib: int = 16
    physical_cores: int = 64
    hw_threads: int = 256
    mcdram_mode: str = "flat_quadrant"

    def __post_init__(self) -> None:
        if self.dimm_count not in C6320P_SLOT_SEQUENCE:
            raise ValueError(
                f"Invalid C6320p DIMM count {self.dimm_count} on chassis {self.chassis_id} "
                f"sled {self.sled_id}: parallel dual-IMC rules only allow {C6320P_VALID_DIMM_COUNTS} "
                "(3 and 5 DIMMs are unsupported and fail POST)."
            )
        if self.mcdram_mode not in ("flat", "flat_quadrant"):
            raise ValueError(
                f"Invalid KNL mcdram_mode {self.mcdram_mode!r}: must be 'flat' or 'flat_quadrant'. "
                "Hybrid/Cache modes use a 1-way direct-mapped cache that thrashes on 2-DIMM sleds."
            )
        if self.dimm_size_gib <= 0 or self.mcdram_gib <= 0:
            raise ValueError("DIMM and MCDRAM capacities must be positive.")

    @property
    def populated_slots(self) -> Tuple[str, ...]:
        return C6320P_SLOT_SEQUENCE[self.dimm_count]

    @property
    def ddr4_gib(self) -> int:
        return self.dimm_count * self.dimm_size_gib

    @property
    def total_memory_gib(self) -> int:
        return self.ddr4_gib + self.mcdram_gib


@dataclass(frozen=True)
class WorkstationNodeSpec:
    """GPU workstation node specification (Node 1 executive or Node 2 sensory/dream)."""

    name: str
    role: str
    cpu_model: str
    cpu_cores: int
    cpu_threads: int
    ram_gib: int
    gpu_count: int
    gpu_vram_gib_each: int = 24
    gpu_bandwidth_gbs_each: float = 936.0
    l2_pin_bytes_per_gpu: int = 4_325_376  # 4.125 MiB GA102 MaxPersistingL2CacheSize (11 x 384 KiB ways)
    nvme_tb: int = 2

    @property
    def total_vram_gib(self) -> int:
        return self.gpu_count * self.gpu_vram_gib_each

    @property
    def total_memory_gib(self) -> int:
        return self.ram_gib + self.total_vram_gib


@dataclass(frozen=True)
class DualChannelLanQoSSpec:
    """Dual-socket split-QoS white-matter protocol over switched 5 Gbps Ethernet."""

    link_gbps: float = 5.0
    usable_mb_s_per_link: float = 580.0
    channel0_wave_cap_mb_s: float = 35.0
    channel1_dma_cap_mb_s: float = 350.0
    wave_tick_hz: float = 40.0
    min_thalamic_dwell_ticks: int = 10  # 10 ticks * 8.75 MB/tick = 87.5 MB (covers 80 MiB burst)

    def max_burst_bytes_per_dwell(self) -> int:
        """Maximum single DMA burst (bytes) staying <= channel1_dma_cap_mb_s over tau_dwell ticks."""
        bytes_per_tick_cap = int((self.channel1_dma_cap_mb_s * 1_000_000.0) / self.wave_tick_hz)
        return bytes_per_tick_cap * self.min_thalamic_dwell_ticks

    def check_headroom(self) -> bool:
        return (
            self.channel0_wave_cap_mb_s + self.channel1_dma_cap_mb_s
            < self.usable_mb_s_per_link
        )

    @classmethod
    def for_phase1_dual_1gbps(cls, direct_link_active: bool = True) -> "DualChannelLanQoSSpec":
        """Live measured Phase-1 interconnect preset (2x 1 Gbps: direct /30 + switched /22)."""
        if direct_link_active:
            return cls(
                link_gbps=2.0,
                usable_mb_s_per_link=224.0,
                channel0_wave_cap_mb_s=25.0,
                channel1_dma_cap_mb_s=90.0,
                wave_tick_hz=40.0,
                min_thalamic_dwell_ticks=10,
            )
        return cls(
            link_gbps=1.0,
            usable_mb_s_per_link=112.0,
            channel0_wave_cap_mb_s=15.0,
            channel1_dma_cap_mb_s=75.0,
            wave_tick_hz=40.0,
            min_thalamic_dwell_ticks=10,
        )


@dataclass(frozen=True)
class Phase1LiveHardwareScan:
    """Verified Phase-1 installed hardware capacity envelope (PC #1 + PC #2)."""

    node1_os_ram_gib: float = 58.71
    node2_os_ram_gib: float = 60.67
    node1_usable_vram_gib: float = 23.58
    node2_usable_vram_gib: float = 24.00
    node1_nvme_tb: float = 2.0
    node2_nvme_tb: float = 2.0
    node1_nvme_formatted_gib: float = 1863.0  # 2 TB Samsung 9100 PRO (~1.82 TiB formatted)
    node2_nvme_formatted_gib: float = 1863.0  # 2 TB Samsung 9100 PRO (~1.82 TiB formatted)
    switch_rtt_avg_ms: float = 0.215
    node1_has_avx512: bool = True
    node2_has_avx512: bool = False

    @property
    def total_os_ram_gib(self) -> float:
        return self.node1_os_ram_gib + self.node2_os_ram_gib

    @property
    def total_physical_vram_gib(self) -> float:
        return self.node1_usable_vram_gib + self.node2_usable_vram_gib

    @property
    def total_nvme_tb(self) -> float:
        return self.node1_nvme_tb + self.node2_nvme_tb

    @property
    def total_nvme_formatted_gib(self) -> float:
        return self.node1_nvme_formatted_gib + self.node2_nvme_formatted_gib

    @property
    def max_nvme_rich_neurons_32b(self) -> int:
        return int(self.total_nvme_formatted_gib * BYTES_PER_GIB) // 32

    @property
    def max_nvme_quiescent_neurons_10b(self) -> int:
        return int(self.total_nvme_formatted_gib * BYTES_PER_GIB) // 10

    @staticmethod
    def usable_hot_vram_bytes(
        vram_capacity_bytes: int,
        reserve_bytes: int = 1_073_741_824,
    ) -> int:
        """Compute safe hot VRAM pool ceiling leaving CUDA/L2/runtime headroom."""
        return max(0, int(vram_capacity_bytes) - int(reserve_bytes))


@dataclass(frozen=True)
class ClusterTopology:
    """Complete Mote / Tori physical cluster topology."""

    executive_node: WorkstationNodeSpec
    sensory_dream_node: WorkstationNodeSpec
    knl_sleds: Tuple[C6320pSledSpec, ...]
    lan_qos: DualChannelLanQoSSpec
    hardware_phase: int = 2
    ssd_tb_per_chassis: Tuple[int, int] = (3, 6)
    num_chassis: int = 3

    @classmethod
    def for_phase1_two_pc(cls) -> "ClusterTopology":
        """Build the live hooked-up Hardware Phase 1 2-PC proof-of-concept cluster.

        - PC #1 (node1_executive): 9950X, 64 GB DDR5 (58 GiB OS-visible), 1x RTX 3090, 2 TB NVMe
        - PC #2 (node2_companion): 1950X, 64 GB (64 GiB) DDR4, 1x RTX 3090, 2 TB NVMe
        Total: 48 GiB GDDR6X + 122 GiB OS-usable RAM = 170 GiB live (~5.0B+ NF4 neurons).
        """
        exec_node = WorkstationNodeSpec(
            name="node1_executive",
            role="hl_executive_and_primary_pool",
            cpu_model="AMD Ryzen 9 9950X",
            cpu_cores=16,
            cpu_threads=32,
            ram_gib=58,
            gpu_count=1,
            gpu_vram_gib_each=24,
            nvme_tb=2,
        )
        companion_node = WorkstationNodeSpec(
            name="node2_companion",
            role="hr_world_sensory_and_shadow_dream",
            cpu_model="AMD Ryzen Threadripper 1950X",
            cpu_cores=16,
            cpu_threads=32,
            ram_gib=64,
            gpu_count=1,
            gpu_vram_gib_each=24,
            nvme_tb=2,
        )
        return cls(
            executive_node=exec_node,
            sensory_dream_node=companion_node,
            knl_sleds=(),
            lan_qos=DualChannelLanQoSSpec(),
            hardware_phase=1,
            ssd_tb_per_chassis=(0, 0),
            num_chassis=0,
        )

    @classmethod
    def for_c6320p_dimm_inventory(
        cls,
        total_32gb_sticks: int,
        dimm_size_gib: int = 32,
    ) -> "ClusterTopology":
        """Build a balanced 3-chassis / 12-sled cluster map for valid DIMM inventories.

        Supported symmetric presets:
          - 30 sticks (baseline today): 3x4 (1 hub/chassis) + 9x2 (3 lobes/chassis)
          - 36 sticks (+6 upgrade):     6x4 + 6x2 (true 2/4/2/4 alternation)
          - 48 sticks (+18 upgrade):    12x4 uniform (128 GiB DDR4 per sled)
          - 72 sticks (+42 upgrade):    12x6 full 6-channel saturation (192 GiB/sled)
        """
        presets: Dict[int, Tuple[int, int, int, int]] = {
            30: (4, 2, 2, 2),
            36: (4, 2, 4, 2),
            48: (4, 4, 4, 4),
            72: (6, 6, 6, 6),
        }
        if total_32gb_sticks not in presets:
            raise ValueError(
                f"Unsupported symmetric 12-sled inventory {total_32gb_sticks}. "
                f"Choose one of {sorted(presets.keys())}."
            )
        per_chassis = presets[total_32gb_sticks]
        sleds = []
        for chassis in range(3):
            for sled_idx, count in enumerate(per_chassis):
                role = "hub_router" if sled_idx == 0 else "cortical_lobe"
                sleds.append(
                    C6320pSledSpec(
                        chassis_id=chassis,
                        sled_id=sled_idx,
                        role=role,
                        dimm_count=count,
                        dimm_size_gib=dimm_size_gib,
                    )
                )

        exec_node = WorkstationNodeSpec(
            name="node1_executive",
            role="bilateral_hl_hr_executive",
            cpu_model="AMD Ryzen 9 9950X",
            cpu_cores=16,
            cpu_threads=32,
            ram_gib=58,
            gpu_count=2,
            gpu_vram_gib_each=24,
        )
        sensory_node = WorkstationNodeSpec(
            name="node2_sensory_dream",
            role="world_3d_sensory_and_shadow_dream",
            cpu_model="AMD Ryzen Threadripper 1950X",
            cpu_cores=16,
            cpu_threads=32,
            ram_gib=64,
            gpu_count=1,
            gpu_vram_gib_each=24,
        )
        return cls(
            executive_node=exec_node,
            sensory_dream_node=sensory_node,
            knl_sleds=tuple(sleds),
            lan_qos=DualChannelLanQoSSpec(),
            hardware_phase=2,
        )

    @property
    def total_nvme_tb(self) -> int:
        return self.executive_node.nvme_tb + self.sensory_dream_node.nvme_tb

    @property
    def total_vram_gib(self) -> int:
        return self.executive_node.total_vram_gib + self.sensory_dream_node.total_vram_gib

    @property
    def total_mcdram_gib(self) -> int:
        return sum(s.mcdram_gib for s in self.knl_sleds)

    @property
    def total_fast_tier_gib(self) -> int:
        return self.total_vram_gib + self.total_mcdram_gib

    @property
    def total_knl_ddr4_gib(self) -> int:
        return sum(s.ddr4_gib for s in self.knl_sleds)

    @property
    def total_ddr_gib(self) -> int:
        return self.executive_node.ram_gib + self.sensory_dream_node.ram_gib + self.total_knl_ddr4_gib

    @property
    def total_live_memory_gib(self) -> int:
        return self.total_fast_tier_gib + self.total_ddr_gib

    @property
    def total_knl_cores(self) -> int:
        return sum(s.physical_cores for s in self.knl_sleds)

    @property
    def total_knl_threads(self) -> int:
        return sum(s.hw_threads for s in self.knl_sleds)

    @property
    def total_dimms(self) -> int:
        return sum(s.dimm_count for s in self.knl_sleds)

    def estimate_nf4_neurons(
        self,
        bytes_per_neuron: int = 32,
        runtime_headroom_fraction: float = 0.06,
    ) -> int:
        """Estimate live NF4 cortical neuron capacity after reserving OS/runtime headroom."""
        if bytes_per_neuron <= 0 or not (0.0 <= runtime_headroom_fraction < 1.0):
            raise ValueError("Invalid bytes_per_neuron or headroom fraction.")
        usable_bytes = int(self.total_live_memory_gib * BYTES_PER_GIB * (1.0 - runtime_headroom_fraction))
        return usable_bytes // bytes_per_neuron

    def estimate_quiescent_nf4_neurons(
        self,
        bytes_per_neuron: int = 10,
        runtime_headroom_fraction: float = 0.06,
    ) -> int:
        """Estimate resting NF4 neuron capacity under compact quiescent chord+bus packing."""
        return self.estimate_nf4_neurons(
            bytes_per_neuron=bytes_per_neuron,
            runtime_headroom_fraction=runtime_headroom_fraction,
        )

    def fits_phase1_target_brain(
        self,
        target_neurons: int = 17_080_000_000,
        runtime_headroom_fraction: float = 0.06,
    ) -> Dict[str, bool]:
        """Check whether the Phase-1 target (16.34B cortex + 0.69B subcortex + 50M motor seed) fits."""
        live_usable_bytes = int(
            self.total_live_memory_gib * BYTES_PER_GIB * (1.0 - runtime_headroom_fraction)
        )
        nvme_bytes = self.total_nvme_tb * (1_000 ** 4)
        return {
            "quiescent_10b_fits_live_ram_vram": target_neurons * 10 <= live_usable_bytes,
            "rich_32b_fits_live_plus_nvme": target_neurons * 32 <= live_usable_bytes + nvme_bytes,
        }

    def summary(self) -> Dict[str, int]:
        return {
            "hardware_phase": self.hardware_phase,
            "knl_sleds": len(self.knl_sleds),
            "total_dimms": self.total_dimms,
            "total_knl_cores": self.total_knl_cores,
            "total_knl_threads": self.total_knl_threads,
            "vram_gib": self.total_vram_gib,
            "mcdram_gib": self.total_mcdram_gib,
            "fast_tier_gib": self.total_fast_tier_gib,
            "knl_ddr4_gib": self.total_knl_ddr4_gib,
            "total_ddr_gib": self.total_ddr_gib,
            "total_live_memory_gib": self.total_live_memory_gib,
            "total_nvme_tb": self.total_nvme_tb,
            "estimated_nf4_neurons_32b": self.estimate_nf4_neurons(32),
            "estimated_nf4_neurons_10b_quiescent": self.estimate_quiescent_nf4_neurons(10),
        }
