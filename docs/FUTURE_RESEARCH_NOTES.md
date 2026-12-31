<!--
  Copyright 2026 Michael Rainwater
  Licensed under the Apache License, Version 2.0
-->
# Mote · Future Research Notes

Parked mathematical and systems research candidates evaluated for potential post-launch sprints. Nothing listed here is on the `v1.2.0` critical path, and no third-party code or prose is copied — entries record clean-room mathematical literature references and scoping notes only.

---

## `FRN-001` — Shifted Stern–Hankel Doubling, Dyadic Binary Splitting & Zero-`Mathlib` Block Determinants

- **Logged:** December 30, 2026 (`Mote v1.2.0`, tag `v1.2.0` / `6a59d76`)
- **Status:** Parked (post-launch candidate; **not** yet used in `Mote`, `QCPF`, or `Holofield`)
- **Clean-Room Literature References:**
  - Jarett Dunn (`@staccoverflow`), [`staccDOTsol/stern-hankel-doubling-lean`](https://github.com/staccDOTsol/stern-hankel-doubling-lean) (`MIT`, Dec 30, 2026) — standalone zero-import Lean `4.37.1` proof (`0` `sorry`/`admit`/`axiom`/`native_decide`, standard axioms only).
  - Guo-Niu Han, `arXiv:2612.26228v3` (Dec 2026) — *Nonvanishing of the Hankel determinants of Stern's diatomic sequence*.
  - *Honest scope note:* The Lean formalization proves the `"if"` direction $H_{3\cdot 2^a + 1}(2^a) = 0$ of Han's Conjecture 5.2 and the base case $H_4(1) = 0$ of Conjecture 5.1 (plus three infinite shifted vanishing families `(7, 12)`, `(12, 7)`, `(18, 7)`). The `"only if"` non-vanishing directions remain open.
  - *Distinct from prior `staccDOTsol` references already integrated in `Mote`:*
    - `staccDOTsol/hypergrid-v2-2d-exact-lean` (`v1.0.0` — 2D `t1 + t2 - 1` anchor skeleton in `mote/pkm_router.py`)
    - `staccDOTsol/navier-stokes-3d-core-lean` (`v1.2.0` — 3D laminar vorticity / Lamb–helicity invariants in `BiphasicCombinatorTesseractAnd3DLaminarVorticity.lean`)

### Explicit Non-Goal (Hot-Path Protection)

This work is **not** expected to accelerate or shrink the current `Mote` hot loop:
- `SM_86` `k_active = 512` CUDA step (`~0.085 ms/tick`, `~11.8 kHz`)
- `v3_genomic_ternary` `2 MiB` slab codecs (`~1.08 GB/s`)
- `86.11B` whole-brain memory footprint (`88.25 GiB` Genomic-Ternary / `128.28 GiB` Full-`NF4`)

Most of the repository deals with specialized number-theoretic vanishing families rather than sparse GPU compute.

### Candidate Mechanisms Worth Revisiting Post-Launch

1. **Even/Odd Hankel Block-Half Reduction (`det_even_odd_block` / `stern_hankel_doubling`)**
   - For Stern's diatomic sequence ($s(0)=0, s(1)=1, s(2k)=s(k), s(2k+1)=s(k)+s(k+1)$) and exact integer companion $t(k) = (s(k) + s(k+1) + s(k+2)) / 2$, subtracting adjacent even columns (`col[2j+1] -= col[2j] + col[2j+2]`) block-triangularizes the shifted Hankel matrix:
     $$H_{2m-1}(2\ell) = (-2)^{m-1} \, H_m(\ell) \, T_{m-1}(\ell)$$
   - Factoring a $(2m-1) \times (2m-1)$ multiscale Hankel matrix into $m \times m$ and $(m-1) \times (m-1)$ blocks offers roughly `4x–8x` fewer operations than dense Hankel factorization.
   - **Potential `Mote` targets:**
     - `mote/witness_jspace.py` (`ComovingNowSkewPadeBuffer`) — multiscale Hankel moment / Padé delay identification.
     - `mote/vocal_waveguide.py` — LPC / formant reflection-coefficient estimation.
     - *Singularity guard:* `stern_hankel_zero_scale` ($H_{2^a(n-1)+1}(2^a \ell) = 0$) maps out dyadic-stride lag spacings that cause Hankel/Padé windows to collapse in rank.

2. **Zero-`gcd`, Division-Free Rational Harmonic Addressing (`stern_split`)**
   - Since $\gcd(s(k), s(k+1)) = 1$ for every $k \ge 0$ (the Calkin–Wilf bijection onto $\mathbb{Q}_{>0}$), a single integer index $k$ encodes any exact coprime ratio $s(k) / s(k+1)$ with zero floating-point drift and zero `gcd` reductions.
   - Binary splitting evaluates $2^a$ dyadic sub-steps between adjacent ratios in 2 integer FMAs (`O(log k)` random access):
     $$s(m \cdot 2^a + r) = s(2^a - r) \, s(m) + s(r) \, s(m+1) \quad (0 \le r \le 2^a)$$
   - **Potential `Mote` targets:**
     - `mote/callosum.py` — exact rational harmonic chord locks.
     - `DIVA` prosodic / pitch interval addressing without float drift.

3. **Zero-`Mathlib` General-`n` Block-Determinant Proof Pattern**
   - `lean/MoteInvariants/` enforces `mathlib: false` (pure Lean `v4.14.0` kernel, zero `native_decide`).
   - The repo's self-contained pure-`Init` Laplace determinant infrastructure (`sumFin`, `skipIdx`, `det_addCol`, `det_block_lower`, `det_even_odd_block`) provides a reusable template if future sprints need formal **arbitrary-`n`** block-determinant rank-certificate proofs (e.g., generalizing the modular right-inverse rank verifier in `mote/pkm_router.py`).

### Entry Criteria to Promote Out of Parking

- Profiling identifies Hankel/Padé delay ID or LPC/formant estimation as a meaningful CPU bottleneck, **or**
- A voice/prosody sprint requests drift-free coprime rational interval indexing, **or**
- A formal-verification sprint requires arbitrary-`n` zero-`Mathlib` determinant theorems inside `lean/MoteInvariants/`.
