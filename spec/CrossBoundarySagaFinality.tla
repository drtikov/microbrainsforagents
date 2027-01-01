--------------------- MODULE CrossBoundarySagaFinality ---------------------
EXTENDS Naturals

(* Formal model of v0.58.0 Cross-Boundary Effect Finality:
   - Step 1: Isolate (LOTO prerequisite)
   - Step 2: PhysicalWorkcell (PHYSICAL_ACTUATOR, hard max_sends = 1 ceiling)
   - Step 3: RemoteMvccClose (R2 MVCC If-Match CAS + atomic Fence-Tombstone)
   - Step R: ReleaseInterlock (blocked under ambiguity/violation until finality)
*)

VARIABLES
    isoState,         \* "PLANNED" | "COMMITTED"
    isoPinVerified,   \* BOOLEAN
    physState,        \* "PLANNED" | "DISPATCHED" | "IN_DOUBT" | "COMMITTED" | "VIOLATION"
    physDispatches,   \* 0..2 (must stay <= 1)
    physPinVerified,  \* BOOLEAN
    mvccState,        \* "PLANNED" | "DISPATCHED_1" | "IN_DOUBT" | "TOMBSTONED" | "COMMITTED"
    mvccRev,          \* 0..3 (0 = init, 1 = tombstone OR attempt1, 2 = attempt2 post-tombstone)
    mvccCommitted,    \* 0..2 (must stay <= 1)
    tombstoneApplied, \* BOOLEAN
    inFlightRev0,     \* BOOLEAN (delayed zombie Attempt 1 carrying If-Match: rev=0)
    zombieRejected,   \* BOOLEAN
    releaseState,     \* "PLANNED" | "COMMITTED"
    locksHeld         \* BOOLEAN (held across active/frozen ambiguity)

vars == <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
          mvccState, mvccRev, mvccCommitted, tombstoneApplied, inFlightRev0,
          zombieRejected, releaseState, locksHeld>>

DagAmbiguous ==
    physState \in {"DISPATCHED", "IN_DOUBT"} \/ mvccState \in {"DISPATCHED_1", "IN_DOUBT"}

DagViolated ==
    physState = "VIOLATION"

DagFrozen ==
    DagAmbiguous \/ DagViolated

TypeOK ==
    /\ isoState \in {"PLANNED", "COMMITTED"}
    /\ isoPinVerified \in BOOLEAN
    /\ physState \in {"PLANNED", "DISPATCHED", "IN_DOUBT", "COMMITTED", "VIOLATION"}
    /\ physDispatches \in 0..2
    /\ physPinVerified \in BOOLEAN
    /\ mvccState \in {"PLANNED", "DISPATCHED_1", "IN_DOUBT", "TOMBSTONED", "COMMITTED"}
    /\ mvccRev \in 0..3
    /\ mvccCommitted \in 0..2
    /\ tombstoneApplied \in BOOLEAN
    /\ inFlightRev0 \in BOOLEAN
    /\ zombieRejected \in BOOLEAN
    /\ releaseState \in {"PLANNED", "COMMITTED"}
    /\ locksHeld \in BOOLEAN

Init ==
    /\ isoState = "PLANNED"
    /\ isoPinVerified = FALSE
    /\ physState = "PLANNED"
    /\ physDispatches = 0
    /\ physPinVerified = FALSE
    /\ mvccState = "PLANNED"
    /\ mvccRev = 0
    /\ mvccCommitted = 0
    /\ tombstoneApplied = FALSE
    /\ inFlightRev0 = FALSE
    /\ zombieRejected = FALSE
    /\ releaseState = "PLANNED"
    /\ locksHeld = FALSE

CommitIsolate ==
    /\ isoState = "PLANNED"
    /\ ~DagFrozen
    /\ isoState' = "COMMITTED"
    /\ isoPinVerified' = TRUE
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<physState, physDispatches, physPinVerified, mvccState, mvccRev,
                   mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState>>

DispatchPhysical ==
    /\ physState = "PLANNED"
    /\ isoState = "COMMITTED"
    /\ isoPinVerified = TRUE
    /\ ~DagFrozen
    /\ physDispatches = 0
    /\ physState' = "DISPATCHED"
    /\ physDispatches' = physDispatches + 1
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physPinVerified, mvccState, mvccRev,
                   mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState>>

PhysicalInDoubt ==
    /\ physState = "DISPATCHED"
    /\ physState' = "IN_DOUBT"
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physDispatches, physPinVerified, mvccState, mvccRev,
                   mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState>>

PhysicalVerifyCommit ==
    /\ physState \in {"DISPATCHED", "IN_DOUBT"}
    /\ physState' = "COMMITTED"
    /\ physPinVerified' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physDispatches, mvccState, mvccRev,
                   mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState, locksHeld>>

PhysicalDetectLieViolation ==
    /\ physState \in {"DISPATCHED", "IN_DOUBT"}
    /\ physState' = "VIOLATION"
    /\ physPinVerified' = FALSE
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physDispatches, mvccState, mvccRev,
                   mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState>>

DispatchMvccAttempt1 ==
    /\ mvccState = "PLANNED"
    /\ physState = "COMMITTED"
    /\ physPinVerified = TRUE
    /\ ~DagFrozen
    /\ mvccRev = 0
    /\ mvccState' = "DISPATCHED_1"
    /\ inFlightRev0' = TRUE
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   mvccRev, mvccCommitted, tombstoneApplied, zombieRejected, releaseState>>

MvccAttempt1Timeout ==
    /\ mvccState = "DISPATCHED_1"
    /\ mvccState' = "IN_DOUBT"
    /\ locksHeld' = TRUE
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   mvccRev, mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected, releaseState>>

DelayedZombieAttempt1Arrives ==
    /\ inFlightRev0 = TRUE
    /\ inFlightRev0' = FALSE
    /\ IF mvccRev = 0 /\ mvccCommitted = 0
       THEN /\ mvccRev' = 1
            /\ mvccCommitted' = 1
            /\ UNCHANGED <<zombieRejected>>
       ELSE /\ zombieRejected' = TRUE
            /\ UNCHANGED <<mvccRev, mvccCommitted>>
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   mvccState, tombstoneApplied, releaseState, locksHeld>>

MvccFenceTombstoneCAS ==
    /\ mvccState = "IN_DOUBT"
    /\ IF mvccCommitted = 1
       THEN /\ mvccState' = "COMMITTED"
            /\ UNCHANGED <<mvccRev, tombstoneApplied>>
       ELSE /\ mvccRev = 0
            /\ mvccRev' = 1
            /\ tombstoneApplied' = TRUE
            /\ mvccState' = "TOMBSTONED"
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   mvccCommitted, inFlightRev0, zombieRejected, releaseState, locksHeld>>

MvccAttempt2AfterTombstone ==
    /\ mvccState = "TOMBSTONED"
    /\ tombstoneApplied = TRUE
    /\ mvccRev = 1
    /\ mvccCommitted = 0
    /\ mvccRev' = 2
    /\ mvccCommitted' = 1
    /\ mvccState' = "COMMITTED"
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   tombstoneApplied, inFlightRev0, zombieRejected, releaseState, locksHeld>>

DispatchReleaseInterlock ==
    /\ releaseState = "PLANNED"
    /\ isoState = "COMMITTED"
    /\ isoPinVerified = TRUE
    /\ physState = "COMMITTED"
    /\ mvccState = "COMMITTED"
    /\ ~DagFrozen
    /\ releaseState' = "COMMITTED"
    /\ locksHeld' = FALSE
    /\ UNCHANGED <<isoState, isoPinVerified, physState, physDispatches, physPinVerified,
                   mvccState, mvccRev, mvccCommitted, tombstoneApplied, inFlightRev0, zombieRejected>>

TerminalOrFrozenStutter ==
    /\ (releaseState = "COMMITTED" \/ physState = "VIOLATION")
    /\ inFlightRev0 = FALSE
    /\ UNCHANGED vars

Next ==
    \/ CommitIsolate
    \/ DispatchPhysical
    \/ PhysicalInDoubt
    \/ PhysicalVerifyCommit
    \/ PhysicalDetectLieViolation
    \/ DispatchMvccAttempt1
    \/ MvccAttempt1Timeout
    \/ DelayedZombieAttempt1Arrives
    \/ MvccFenceTombstoneCAS
    \/ MvccAttempt2AfterTombstone
    \/ DispatchReleaseInterlock
    \/ TerminalOrFrozenStutter

Spec == Init /\ [][Next]_vars

(* Five safety invariants *)
ZombieMvccNeverAppliesAfterTombstone ==
    /\ mvccCommitted <= 1
    /\ (tombstoneApplied = TRUE => mvccRev >= 1)

PhysicalActuatorNeverDoubleDispatches ==
    physDispatches <= 1

DownstreamNeverDispatchesWithoutVerifiedParentPin ==
    /\ (physState # "PLANNED" => (isoState = "COMMITTED" /\ isoPinVerified = TRUE))
    /\ (mvccState # "PLANNED" => (physState = "COMMITTED" /\ physPinVerified = TRUE))

NoReleaseInterlockUnderAmbiguityOrViolation ==
    releaseState = "COMMITTED" => (~DagFrozen /\ isoState = "COMMITTED" /\ physState = "COMMITTED" /\ mvccState = "COMMITTED")

LocksHeldAcrossFrozenDagUncertainty ==
    DagFrozen => locksHeld = TRUE

=============================================================================
