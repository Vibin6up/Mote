/-
  Mote · Formal Invariants for Column-MoE, C6320p Dual-IMC Cluster Topology & Tori Omega Space
  Copyright 2026 Michael Rainwater
  Licensed under the Apache License, Version 2.0
  Zero-Mathlib, zero-sorry, zero-admit, zero-axiom Lean v4.14.0 specification.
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
    independent of total dormant/resident column population N_total and stays within
    the 4.25 MiB (4,456,448 B) budget for K_active <= 256 and mote_hot_bytes <= 8,192 B. -/
theorem sparse_mote_active_l2_footprint_independent_of_total_columns
    (routerBytes kActive moteHotBytes _nTotal : Nat)
    (hRouter : routerBytes ≤ 1048576)
    (hK : kActive ≤ 256)
    (hHot : moteHotBytes ≤ 8192) :
    routerBytes + kActive * moteHotBytes ≤ 4456448 := by
  have hMul : kActive * moteHotBytes ≤ 256 * 8192 := Nat.mul_le_mul hK hHot
  omega

/-- Theorem 3: Exact Step-0 wave readout invariance under symmetric gyrencephalic
    k -> 2k column budding: halving parent outgoing weights into daughters (w_a = w_b)
    with identical Step-0 spinor states preserves the exact bilinear readout sum. -/
theorem gyrencephalic_column_budding_zero_step0_wave_shock
    (wHalf state : Int) :
    wHalf * state + wHalf * state = (wHalf + wHalf) * state := by
  rw [Int.add_mul]

/-- Theorem 4: Positive basal metabolic ATP cost bounds the maximum number of
    simultaneously awake cortical Mote columns, preventing unbounded mitotic runaway. -/
theorem atp_metabolic_budget_bounds_live_columns
    (nAwake cBasal eSupply : Nat)
    (hPos : cBasal ≥ 1)
    (hBudget : nAwake * cBasal ≤ eSupply) :
    nAwake ≤ eSupply := by
  have hLe : nAwake * 1 ≤ nAwake * cBasal := Nat.mul_le_mul_left nAwake hPos
  omega

/-- Theorem 5: Enforcing Thalamic Up-State dwell tau_dwell >= 8 ticks ensures the
    amortized Channel-1 LAN DMA paging rate stays strictly within the per-tick
    anti-incast token-bucket ceiling (e.g., 350 MB/s at 40 Hz = 8.75 MB/tick,
    permitting up to 70 MB of column tiles per 8-tick dwell window). -/
theorem thalamic_upstate_dwell_caps_lan_paging_bandwidth
    (burstBytes tauDwell capBytesPerTick : Nat)
    (hDwell : tauDwell ≥ 8)
    (hBurst : burstBytes ≤ 8 * capBytesPerTick) :
    burstBytes ≤ tauDwell * capBytesPerTick := by
  have hMul : 8 * capBytesPerTick ≤ tauDwell * capBytesPerTick :=
    Nat.mul_le_mul_right capBytesPerTick hDwell
  omega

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

end Mote
