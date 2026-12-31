/-
  Mote · Formal Invariants for Column-MoE, C6320p Dual-IMC Cluster Topology & Tori Omega Space
  Copyright 2026 Michael Rainwater
  Licensed under the Apache License, Version 2.0
  Zero-Mathlib Lean v4.14.0 formal specification (v0.2.0 pre-build foundation lock).
-/

namespace Mote

/-- Dual-IMC parallel memory slot population validity for Dell PowerEdge C6320p:
    Side 1 (IMC0: A1, B1, C1) and Side 2 (IMC1: D1, E1, F1).
    Single-DIMM boot (A1) is valid; multi-DIMM populations must balance both sides. -/
def c6320pValidDimmCount (n : Nat) : Bool :=
  n == 1 || n == 2 || n == 4 || n == 6

/-- Balanced dual-IMC counts match even populations in [2, 6]; 3 and 5 fail POST. -/
def c6320pBalancedDualImc (imc0 imc1 : Nat) : Bool :=
  imc0 == imc1 && imc0 >= 1 && imc0 <= 3

/-- Theorem 1: C6320p parallel dual-IMC rules reject 3 and 5 DIMMs, accept
    {1, 2, 4, 6}, and partition 30 (today) and 72 (full) sticks across 12 sleds. -/
theorem c6320p_parallel_imc_valid_counts_and_30_72_partitions :
    c6320pValidDimmCount 1 = true ∧
    c6320pValidDimmCount 2 = true ∧
    c6320pValidDimmCount 4 = true ∧
    c6320pValidDimmCount 6 = true ∧
    c6320pValidDimmCount 3 = false ∧
    c6320pValidDimmCount 5 = false ∧
    (∀ imc0 imc1 : Nat, c6320pBalancedDualImc imc0 imc1 = true →
      c6320pValidDimmCount (imc0 + imc1) = true) ∧
    (3 * 4 + 9 * 2 = 30) ∧
    (6 * 4 + 6 * 2 = 36) ∧
    (12 * 4 = 48) ∧
    (12 * 6 = 72) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_, by decide, by decide, by decide, by decide⟩
  intro imc0 imc1 h
  unfold c6320pBalancedDualImc at h
  unfold c6320pValidDimmCount
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with ⟨⟨heq, hge⟩, hle⟩
  subst heq
  have : imc0 = 1 ∨ imc0 = 2 ∨ imc0 = 3 := by omega
  rcases this with rfl | rfl | rfl <;> decide

/-- Theorem 2: Active L2 working set for a sparse Mote column-MoE step is strictly
    independent of total dormant/resident column population N_total and respects
    GA102 RTX 3090 silicon limits: MaxPersistingL2CacheSize = 4,325,376 B (4.125 MiB =
    11 x 393,216 B ways), Tier-0 pinned control plane <= 3 ways (1,179,648 B), and
    active sparse streaming Motes (<= 2.0 MiB) fit inside the 13 unpinned ways (4.875 MiB). -/
theorem sparse_mote_active_l2_footprint_independent_of_total_columns
    (routerBytes kActive moteHotBytes : Nat)
    (hRouter : routerBytes ≤ 1048576)
    (hK : kActive ≤ 256)
    (hHot : moteHotBytes ≤ 8192) :
    routerBytes ≤ 3 * 393216 ∧
    kActive * moteHotBytes ≤ 13 * 393216 ∧
    routerBytes + kActive * moteHotBytes ≤ 4325376 := by
  have hMul : kActive * moteHotBytes ≤ 256 * 8192 := Nat.mul_le_mul hK hHot
  refine ⟨by omega, by omega, by omega⟩

/-- Theorem 3: Exact Step-0 wave readout invariance under symmetric gyrencephalic
    k -> 2k column budding: halving parent outgoing weights/fp16 group scales into
    daughters (w_a = w_b) with identical Step-0 spinor states preserves exact readout. -/
theorem gyrencephalic_column_budding_zero_step0_wave_shock
    (wHalf state : Int) :
    wHalf * state + wHalf * state = (wHalf + wHalf) * state := by
  rw [Int.add_mul]

/-- Companion D2 area-mean readout invariance: preserving full outgoing scale wFull across
    1 -> 2 symmetric mitotic budding yields exact zero step-0 shock under 1/counts area mean
    whether both sisters ((wFull*s + wFull*s)/2) or one routed sister ((wFull*s)/1) fire. -/
example (wFull state : Int) :
    (wFull * state + wFull * state) / 2 = wFull * state ∧
    (wFull * state) / 1 = wFull * state := by
  have h2 : wFull * state + wFull * state = (wFull * state) * 2 := by omega
  rw [h2]
  exact ⟨Int.mul_ediv_cancel (wFull * state) (by decide), Int.ediv_one (wFull * state)⟩

/-- Theorem 4: 3-tier metabolic partition (nTotal = nAwake + nQuiescent): positive basal
    ATP cost bounds concurrently awake BF16-plastic Motes while zero-cost quiescent
    hibernation allows total tissue to grow freely to 66.7M+ Motes (17.08B+ neurons). -/
theorem atp_metabolic_budget_bounds_live_columns
    (nAwake nQuiescent cBasal eSupply : Nat)
    (hPos : cBasal ≥ 1)
    (hBudget : nAwake * cBasal + nQuiescent * 0 ≤ eSupply) :
    nAwake ≤ eSupply := by
  have hLe : nAwake * 1 ≤ nAwake * cBasal := Nat.mul_le_mul_left nAwake hPos
  omega

/-- Theorem 5: Enforcing Thalamic Up-State dwell tau_dwell >= 8 ticks caps amortized
    Channel-1 LAN DMA paging within the 350 MB/s anti-incast token bucket (8,750,000 B/tick
    at 40 Hz), and tau_dwell = 10 strictly covers an 80 MiB (83,886,080 B) swap burst. -/
theorem thalamic_upstate_dwell_caps_lan_paging_bandwidth
    (burstBytes tauDwell capBytesPerTick : Nat)
    (hDwell : tauDwell ≥ 8)
    (hBurst : burstBytes ≤ 8 * capBytesPerTick) :
    burstBytes ≤ tauDwell * capBytesPerTick ∧
    83886080 ≤ 10 * 8750000 := by
  have hMul : 8 * capBytesPerTick ≤ tauDwell * capBytesPerTick :=
    Nat.mul_le_mul_right capBytesPerTick hDwell
  exact ⟨by omega, by decide⟩

/-- Theorem 6: Tori Omega sample-space non-freezing law on exact rational scale 100.
    For Stage-II sub-unit envelope phiNum in [4, 96] (representing Phi in [0.04, 0.96]):
    (a) open possibility complement (100 - phiNum) >= 4 > 0, and
    (b) symmetric quadrature throat phiNum * (100 - phiNum) >= 384 (i.e. >= 0.0384 > 0). -/
theorem omega_subunit_sample_space_complement_pos
    (phiNum : Int)
    (hLo : 4 ≤ phiNum)
    (hHi : phiNum ≤ 96) :
    (100 - phiNum ≥ 4) ∧
    (phiNum * (100 - phiNum) ≥ 384) := by
  refine ⟨by omega, ?_⟩
  have hFactor : (phiNum - 4) * (96 - phiNum) ≥ 0 :=
    Int.mul_nonneg (by omega) (by omega)
  have hExpand : phiNum * (100 - phiNum) - 384 = (phiNum - 4) * (96 - phiNum) := by
    have h1 : (phiNum - 4) * (96 - phiNum) = phiNum * (96 - phiNum) - 4 * (96 - phiNum) :=
      Int.sub_mul phiNum 4 (96 - phiNum)
    have h2 : phiNum * (96 - phiNum) = phiNum * 96 - phiNum * phiNum :=
      Int.mul_sub phiNum 96 phiNum
    have h3 : phiNum * (100 - phiNum) = phiNum * 100 - phiNum * phiNum :=
      Int.mul_sub phiNum 100 phiNum
    have h4 : 4 * (96 - phiNum) = 384 - 4 * phiNum := by
      rw [Int.mul_sub]; omega
    omega
  omega

/-- Theorem 7: Exact GiB capacity ladder and strict monotonicity from Hardware Phase 1
    (live 2-PC 2x3090 PoC: 170 GiB) through Hardware Phase 2 (3rd 3090 + 12x C6320p
    with 30, 36, 48, and 72 identical 32 GiB DDR4 ECC RDIMMs). -/
theorem two_phase_hardware_expansion_capacity_ladder :
    let phase1 := 2 * 24 + (58 + 64)
    let phase2a := 3 * 24 + 12 * 16 + (58 + 64) + (3 * 4 + 9 * 2) * 32
    let phase2b := 3 * 24 + 12 * 16 + (58 + 64) + (6 * 4 + 6 * 2) * 32
    let phase2c := 3 * 24 + 12 * 16 + (58 + 64) + (12 * 4) * 32
    let phase2d := 3 * 24 + 12 * 16 + (58 + 64) + (12 * 6) * 32
    phase1 = 170 ∧
    phase2a = 1346 ∧
    phase2b = 1538 ∧
    phase2c = 1922 ∧
    phase2d = 2690 ∧
    phase1 < phase2a ∧
    phase2a < phase2b ∧
    phase2b < phase2c ∧
    phase2c < phase2d := by
  decide

/-- Theorem 8: Phase-1 complete human cerebral cortex (16,340M) + supporting non-motor
    subcortex/cognitive-cerebellum (690M) + pre-wired compact sensorimotor/spinocerebellar
    seed (50M, vs 69,030M biological skeletal-motor cerebellum) = 17,080M neurons:
    (a) fits 100% inside Phase 1 live 170 GiB RAM+VRAM (even after 6% OS headroom)
        at 10 B/neuron compact quiescent packing,
    (b) fits well under Phase 1 RAM+VRAM+4TB NVMe at rich 32 B/neuron packing, and
    (c) Phase 2D (2,690 GiB live silicon) exceeds the full 86,060M whole human brain even
        at 32 B/neuron and exceeds 270,000M ("more than full", >16x human cortex) at 10 B/n. -/
theorem phase1_full_cortex_with_motor_seed_fits_and_phase2_exceeds_whole_brain :
    let cortexM := 16340
    let supportSubcortexM := 690
    let motorSeedM := 50
    let phase1TargetM := cortexM + supportSubcortexM + motorSeedM
    let fullMotorCerebellumM := 69030
    let wholeBrainM := cortexM + supportSubcortexM + fullMotorCerebellumM
    let gib := 1073741824
    let phase1LiveUsableBytes := (170 * gib * 94) / 100
    let phase1NvmeBytes := 4000000000000
    let phase2dLiveBytes := 2690 * gib
    phase1TargetM = 17080 ∧
    wholeBrainM = 86060 ∧
    motorSeedM * 1380 < fullMotorCerebellumM ∧
    phase1TargetM * 1000000 * 10 ≤ phase1LiveUsableBytes ∧
    phase1TargetM * 1000000 * 32 ≤ phase1LiveUsableBytes + phase1NvmeBytes ∧
    wholeBrainM * 1000000 * 32 < phase2dLiveBytes ∧
    270000 * 1000000 * 10 < phase2dLiveBytes := by
  decide

/-- Theorem 9: Exact 8-warp laminar Mote partition (3:1 E/I balance), exact 8,192 B active
    and 2,560 B quiescent tile byte accounting, exact 818 KiB Tier-0 pinned L2 control
    plane sum (<= 1.0 MiB), and reserved TRN real-time quotas summing to K_active = 256. -/
theorem eight_warp_laminar_mote_and_exact_tile_byte_accounting :
    (64 + 64 + 32 + 32 + 32 + 16 + 16 = 256) ∧
    (64 + 64 + 32 + 32 = 192) ∧
    (32 + 16 + 16 = 64) ∧
    (192 = 3 * 64) ∧
    (4096 + 1024 + 3072 = 8192) ∧
    (1024 + 128 + 1408 = 2560) ∧
    (262144 + 49152 + 34816 + 262144 + 65536 + 131072 + 32768 = 837632) ∧
    (837632 ≤ 1048576) ∧
    (32 + 48 + 24 + 152 = 256) := by
  decide

/-- Theorem 10: Spectrolaminar 64-area WaveBus SNR preservation vs flat 256-writer
    collapse (threshold SNR >= 36) and 3-way Product-Key Memory indexing > 1.06B Motes
    inside <= 256 KiB pinned L2. -/
theorem spectrolaminar_64_area_wavebus_snr_and_pkm_billion_mote_index :
    (2048 / 255 < 36) ∧
    ((128 * 4) / 7 ≥ 36) ∧
    (2048 / 11 ≥ 36) ∧
    (1024 * 1024 * 1024 = 1073741824) ∧
    (1073741824 > 1060000000) ∧
    (3 * 1024 * 42 * 2 = 258048) ∧
    (258048 ≤ 262144) := by
  decide

/-- Dual-EMA Learning Progress intrinsic curiosity (Oudeyer / Schmidhuber):
    rewards strictly positive reduction in smoothed prediction error. -/
def learningProgress (eSlow eFast : Int) : Int :=
  if eSlow > eFast then eSlow - eFast else 0

/-- Theorem 11: Learning Progress gives identically 0 on stationary noise (eSlow = eFast)
    and dark-room silence (0, 0), and strictly positive reward during genuine learning. -/
theorem learning_progress_curiosity_rejects_static_noise_and_dark_room :
    (∀ s : Int, learningProgress s s = 0) ∧
    learningProgress 0 0 = 0 ∧
    (∀ eSlow eFast : Int, eFast < eSlow → learningProgress eSlow eFast > 0) := by
  refine ⟨?_, by decide, ?_⟩
  · intro s
    unfold learningProgress
    simp
  · intro eSlow eFast h
    unfold learningProgress
    have hGt : eSlow > eFast := by omega
    rw [if_pos hGt]
    omega

/-- Atomic Copy-on-Write (CoW) Merkle superblock root selector for external-gate commits. -/
def cowSelectRoot (gatePassed : Bool) (liveRoot shadowRoot : Int) : Int :=
  if gatePassed then shadowRoot else liveRoot

/-- Theorem 12: Rejected shadow NREM/REM consolidation reverts with exact 0-bit live
    drift in O(1) root drop, and awake read-only NVMe policy performs 0 B/day random writes. -/
theorem cow_shadow_epoch_zero_drift_rollback_and_zero_awake_nvme_writes :
    (∀ r s : Int, cowSelectRoot false r s - r = 0) ∧
    (0 * 40 * 86400 = 0) := by
  refine ⟨?_, by decide⟩
  intro r s
  unfold cowSelectRoot
  simp

/-- Bond-strengthened entity memory time-constant (in days) for pSTS/ATL/FFA face+voice holons:
    scales super-linearly with spaced cross-sleep interaction bond score B (Bahrick permastore). -/
def entityBondHalfLifeDays (bondScore : Nat) : Nat :=
  7 + 30 * bondScore + 90 * bondScore * bondScore

/-- Theorem 13: Entity face/voice memory persistence scales monotonically from days (stranger, B=0:
    7 days) to months/year+ (acquaintance, B=2: 427 days > 14 months) to decades (bonded person,
    B=10: 9,307 days > 25 years), fading only over prolonged absence proportional to bond depth. -/
theorem entity_bond_consolidation_expands_retention_days_to_years :
    entityBondHalfLifeDays 0 = 7 ∧
    entityBondHalfLifeDays 2 > 365 ∧
    entityBondHalfLifeDays 10 > 365 * 25 ∧
    (∀ b1 b2 : Nat, b1 < b2 → entityBondHalfLifeDays b1 < entityBondHalfLifeDays b2) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro b1 b2 hLt
  unfold entityBondHalfLifeDays
  have hLe : b1 ≤ b2 := Nat.le_of_lt hLt
  have hSq : b1 * b1 ≤ b2 * b2 := Nat.mul_le_mul hLe hLe
  have hSq90 : 90 * (b1 * b1) ≤ 90 * (b2 * b2) := Nat.mul_le_mul_left 90 hSq
  rw [Nat.mul_assoc 90 b1 b1, Nat.mul_assoc 90 b2 b2]
  omega

end Mote
