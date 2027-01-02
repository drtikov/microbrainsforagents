-------------------- MODULE SplitAnchorDriftAndViabilitySafety --------------------
EXTENDS Naturals

(* Formal model of v0.62.0 Contamination-Free Split-Anchor Conformal E-Process
   coupled with Drift-Shrunk Capture-Point (DCM) Viability & Lipschitz Latent CBF:
   - Reference anchor R_0 is strictly immutable during streaming (post-shift samples
     enter quarantine Q_t and never set anchorContaminated = TRUE).
   - Tube scale inflates monotonically with wealth level.
   - No spline enters CERTIFIED_ACTIVE unless Capture Point is inside the
     drift-shrunk support polygon and latent CBF holds.
   - Crossing shift threshold (wealthLevel = 4) forces SHIFT_HALT or LOCAL_C1_BRAKE.
*)

VARIABLES
    anchorEpoch,                   \* 1..2
    anchorContaminated,            \* BOOLEAN (must remain FALSE)
    quarantineCount,               \* 0..2
    wealthLevel,                   \* 1..4 (4 == shift threshold 1/alpha reached)
    tubeScale,                     \* 1..3 (monotone with wealthLevel)
    capturePointInsideShrunkPoly,  \* BOOLEAN
    latentCbfValid,                \* BOOLEAN
    servoState                     \* "IDLE" | "CERTIFIED_ACTIVE" | "SAFE_STOP_TAIL" | "LOCAL_C1_BRAKE" | "SHIFT_HALT"

vars == <<anchorEpoch, anchorContaminated, quarantineCount, wealthLevel, tubeScale,
          capturePointInsideShrunkPoly, latentCbfValid, servoState>>

TypeOK ==
    /\ anchorEpoch \in 1..2
    /\ anchorContaminated \in BOOLEAN
    /\ quarantineCount \in 0..2
    /\ wealthLevel \in 1..4
    /\ tubeScale \in 1..3
    /\ capturePointInsideShrunkPoly \in BOOLEAN
    /\ latentCbfValid \in BOOLEAN
    /\ servoState \in {"IDLE", "CERTIFIED_ACTIVE", "SAFE_STOP_TAIL", "LOCAL_C1_BRAKE", "SHIFT_HALT"}

Init ==
    /\ anchorEpoch = 1
    /\ anchorContaminated = FALSE
    /\ quarantineCount = 0
    /\ wealthLevel = 1
    /\ tubeScale = 1
    /\ capturePointInsideShrunkPoly = TRUE
    /\ latentCbfValid = TRUE
    /\ servoState = "IDLE"

ObservePostShiftSample ==
    /\ wealthLevel < 4
    /\ quarantineCount' = IF quarantineCount < 2 THEN quarantineCount + 1 ELSE 2
    /\ wealthLevel' = wealthLevel + 1
    /\ tubeScale' = IF wealthLevel' >= 4 THEN 3 ELSE IF wealthLevel' >= 2 THEN 2 ELSE 1
    /\ IF wealthLevel' = 4
       THEN servoState' = "SHIFT_HALT"
       ELSE UNCHANGED servoState
    /\ UNCHANGED <<anchorEpoch, anchorContaminated, capturePointInsideShrunkPoly, latentCbfValid>>

PromoteCleanQuarantineEpoch ==
    /\ anchorEpoch < 2
    /\ quarantineCount = 2
    /\ wealthLevel = 1
    /\ anchorEpoch' = anchorEpoch + 1
    /\ quarantineCount' = 0
    /\ UNCHANGED <<anchorContaminated, wealthLevel, tubeScale, capturePointInsideShrunkPoly, latentCbfValid, servoState>>

UpdateViability ==
    /\ servoState # "SHIFT_HALT"
    /\ \E cp \in BOOLEAN, lc \in BOOLEAN:
        /\ capturePointInsideShrunkPoly' = cp
        /\ latentCbfValid' = lc
        /\ IF (~cp \/ ~lc) /\ servoState = "CERTIFIED_ACTIVE"
           THEN servoState' = "LOCAL_C1_BRAKE"
           ELSE UNCHANGED servoState
    /\ UNCHANGED <<anchorEpoch, anchorContaminated, quarantineCount, wealthLevel, tubeScale>>

AttemptCertifySpline ==
    /\ wealthLevel < 4
    /\ servoState # "SHIFT_HALT"
    /\ IF capturePointInsideShrunkPoly /\ latentCbfValid
       THEN servoState' = "CERTIFIED_ACTIVE"
       ELSE servoState' = "LOCAL_C1_BRAKE"
    /\ UNCHANGED <<anchorEpoch, anchorContaminated, quarantineCount, wealthLevel, tubeScale,
                   capturePointInsideShrunkPoly, latentCbfValid>>

CompletePlannedTail ==
    /\ servoState = "CERTIFIED_ACTIVE"
    /\ servoState' = "SAFE_STOP_TAIL"
    /\ UNCHANGED <<anchorEpoch, anchorContaminated, quarantineCount, wealthLevel, tubeScale,
                   capturePointInsideShrunkPoly, latentCbfValid>>

Stutter ==
    UNCHANGED vars

Next ==
    \/ ObservePostShiftSample
    \/ PromoteCleanQuarantineEpoch
    \/ UpdateViability
    \/ AttemptCertifySpline
    \/ CompletePlannedTail
    \/ Stutter

Spec == Init /\ [][Next]_vars

ImmutableAnchorNeverContaminatedByPostShiftStream ==
    ~anchorContaminated

MonotoneDriftTubeInflation ==
    /\ (wealthLevel = 1 => tubeScale = 1)
    /\ (wealthLevel \in 2..3 => tubeScale = 2)
    /\ (wealthLevel = 4 => tubeScale = 3)

NoCertifiedSplineOutsideDriftShrunkSupportPolygon ==
    (servoState = "CERTIFIED_ACTIVE") => (capturePointInsideShrunkPoly /\ latentCbfValid)

ShiftThresholdForcesHaltOrBrake ==
    (wealthLevel = 4) => (servoState \in {"SHIFT_HALT", "LOCAL_C1_BRAKE"})

=============================================================================
