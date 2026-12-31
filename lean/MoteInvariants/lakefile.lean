/-
  Copyright 2026 Michael Rainwater
  Licensed under the Apache License, Version 2.0
-/
import Lake
open Lake DSL

package «MoteInvariants» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «MoteInvariants» where
  roots := #[
    `ColumnMoEAndClusterTopology,
    `OctonionicAgencyAndCommunicatingCells,
    `IsingLayerJSpaceAndWitnessShells,
    `PostFP32TilesMooseLiftsAndWholeBrain2PC,
    `OzakiGramFreeGenomicTernaryAndGodement,
    `HypergridPascalGrayAndAnchoring,
    `HalfAddressZeroCarryAndPlasticitySafety,
    `QuaternionicHopfMinCycAndFermatJetRing,
    `BiphasicCombinatorTesseractAnd3DLaminarVorticity
  ]
