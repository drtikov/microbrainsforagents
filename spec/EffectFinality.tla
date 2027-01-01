------------------------- MODULE EffectFinality -------------------------
EXTENDS Naturals

CONSTANTS MaxGen, MaxSends

VARIABLES
    slotState,         \* "PLANNED" | "RESERVED" | "DISPATCHED" | "IN_DOUBT" | "ABORTED_PROVEN" | "COMMITTED"
    disposition,       \* "OPEN" | "COMMITTED_VERIFIED" | "CANCELLED_PRE_DISPATCH" | "ABORTED_RETRIES_CLOSED"
    gen,               \* current host fence generation
    pendingProbeGen,   \* durably persisted probe fence before probing receiver
    absenceWitnessGen, \* generation of unconsumed proven-absence witness (0 if none)
    sendsUsed,         \* total dispatch claims persisted (<= MaxSends)
    lockOwner,         \* 0 = unlocked, 1 = primary slot, 2 = competing slot after closure
    recvFence,         \* receiver installed_fence (monotonically increasing)
    recvCommitted,     \* number of committed business transitions at receiver (must stay <= 1)
    recvOrigGen,       \* generation that committed at receiver (0 if none)
    creditCount,       \* completion credits awarded (must stay <= 1)
    inFlight,          \* set of dispatched attempt generations still possibly in network
    exportReady,       \* TRUE iff committed and export head/cursor pinned
    exportPublished    \* TRUE iff artifact published

vars == <<slotState, disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed,
          lockOwner, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight,
          exportReady, exportPublished>>

HorizonExhausted == gen = MaxGen /\ pendingProbeGen = MaxGen

TypeOK ==
    /\ slotState \in {"PLANNED", "RESERVED", "DISPATCHED", "IN_DOUBT", "ABORTED_PROVEN", "COMMITTED"}
    /\ disposition \in {"OPEN", "COMMITTED_VERIFIED", "CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"}
    /\ gen \in 0..MaxGen
    /\ pendingProbeGen \in 0..MaxGen
    /\ absenceWitnessGen \in 0..MaxGen
    /\ sendsUsed \in 0..MaxSends
    /\ lockOwner \in 0..2
    /\ recvFence \in 0..MaxGen
    /\ recvCommitted \in 0..2
    /\ recvOrigGen \in 0..MaxGen
    /\ creditCount \in 0..2
    /\ inFlight \subseteq 1..MaxGen
    /\ exportReady \in BOOLEAN
    /\ exportPublished \in BOOLEAN

Init ==
    /\ slotState = "PLANNED"
    /\ disposition = "OPEN"
    /\ gen = 0
    /\ pendingProbeGen = 0
    /\ absenceWitnessGen = 0
    /\ sendsUsed = 0
    /\ lockOwner = 0
    /\ recvFence = 0
    /\ recvCommitted = 0
    /\ recvOrigGen = 0
    /\ creditCount = 0
    /\ inFlight = {}
    /\ exportReady = FALSE
    /\ exportPublished = FALSE

Reserve ==
    /\ slotState = "PLANNED"
    /\ disposition = "OPEN"
    /\ lockOwner = 0
    /\ gen + 1 <= MaxGen
    /\ slotState' = "RESERVED"
    /\ gen' = gen + 1
    /\ pendingProbeGen' = gen'
    /\ lockOwner' = 1
    /\ UNCHANGED <<disposition, absenceWitnessGen, sendsUsed, recvFence, recvCommitted,
                   recvOrigGen, creditCount, inFlight, exportReady, exportPublished>>

CancelPreDispatch ==
    /\ slotState = "RESERVED"
    /\ disposition = "OPEN"
    /\ sendsUsed = 0
    /\ lockOwner = 1
    /\ slotState' = "ABORTED_PROVEN"
    /\ disposition' = "CANCELLED_PRE_DISPATCH"
    /\ lockOwner' = 0
    /\ UNCHANGED <<gen, pendingProbeGen, absenceWitnessGen, sendsUsed, recvFence,
                   recvCommitted, recvOrigGen, creditCount, inFlight, exportReady, exportPublished>>

Claim ==
    /\ slotState = "RESERVED"
    /\ disposition = "OPEN"
    /\ lockOwner = 1
    /\ sendsUsed < MaxSends
    /\ slotState' = "DISPATCHED"
    /\ sendsUsed' = sendsUsed + 1
    /\ inFlight' = inFlight \cup {gen}
    /\ absenceWitnessGen' = 0
    /\ UNCHANGED <<disposition, gen, pendingProbeGen, lockOwner, recvFence, recvCommitted,
                   recvOrigGen, creditCount, exportReady, exportPublished>>

ReceiverApply(g) ==
    /\ g \in inFlight
    /\ g >= recvFence
    /\ recvFence' = g
    /\ IF recvCommitted = 0
       THEN /\ recvCommitted' = 1
            /\ recvOrigGen' = g
       ELSE UNCHANGED <<recvCommitted, recvOrigGen>>
    /\ UNCHANGED <<slotState, disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed,
                   lockOwner, creditCount, inFlight, exportReady, exportPublished>>

TransportTimeout ==
    /\ slotState = "DISPATCHED"
    /\ disposition = "OPEN"
    /\ slotState' = "IN_DOUBT"
    /\ UNCHANGED <<disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed, lockOwner,
                   recvFence, recvCommitted, recvOrigGen, creditCount, inFlight,
                   exportReady, exportPublished>>

BumpProbeFence ==
    /\ slotState \in {"DISPATCHED", "IN_DOUBT"}
    /\ disposition = "OPEN"
    /\ ((IF gen > pendingProbeGen THEN gen ELSE pendingProbeGen) + 1) <= MaxGen
    /\ pendingProbeGen' = (IF gen > pendingProbeGen THEN gen ELSE pendingProbeGen) + 1
    /\ slotState' = "IN_DOUBT"
    /\ UNCHANGED <<disposition, gen, absenceWitnessGen, sendsUsed, lockOwner, recvFence,
                   recvCommitted, recvOrigGen, creditCount, inFlight, exportReady, exportPublished>>

FenceAndProbe ==
    /\ slotState = "IN_DOUBT"
    /\ disposition = "OPEN"
    /\ lockOwner = 1
    /\ pendingProbeGen > gen
    /\ pendingProbeGen >= recvFence
    /\ recvFence' = pendingProbeGen
    /\ IF recvCommitted = 1
       THEN /\ slotState' = "COMMITTED"
            /\ disposition' = "COMMITTED_VERIFIED"
            /\ gen' = pendingProbeGen
            /\ lockOwner' = 0
            /\ absenceWitnessGen' = 0
            /\ exportReady' = TRUE
            /\ UNCHANGED <<creditCount>>
       ELSE /\ slotState' = "ABORTED_PROVEN"
            /\ gen' = pendingProbeGen
            /\ absenceWitnessGen' = pendingProbeGen
            /\ UNCHANGED <<disposition, lockOwner, creditCount, exportReady>>
    /\ UNCHANGED <<pendingProbeGen, sendsUsed, recvCommitted, recvOrigGen, inFlight, exportPublished>>

PrepareRetry ==
    /\ slotState = "ABORTED_PROVEN"
    /\ disposition = "OPEN"
    /\ lockOwner = 1
    /\ absenceWitnessGen = gen
    /\ absenceWitnessGen > 0
    /\ sendsUsed < MaxSends
    /\ gen + 1 <= MaxGen
    /\ slotState' = "RESERVED"
    /\ gen' = gen + 1
    /\ pendingProbeGen' = gen'
    /\ absenceWitnessGen' = 0
    /\ UNCHANGED <<disposition, sendsUsed, lockOwner, recvFence, recvCommitted,
                   recvOrigGen, creditCount, inFlight, exportReady, exportPublished>>

CloseRetries ==
    /\ slotState = "ABORTED_PROVEN"
    /\ disposition = "OPEN"
    /\ lockOwner = 1
    /\ disposition' = "ABORTED_RETRIES_CLOSED"
    /\ lockOwner' = 0
    /\ absenceWitnessGen' = 0
    /\ UNCHANGED <<slotState, gen, pendingProbeGen, sendsUsed, recvFence,
                   recvCommitted, recvOrigGen, creditCount, inFlight, exportReady, exportPublished>>

OtherSlotAcquiresLock ==
    /\ lockOwner = 0
    /\ disposition # "OPEN"
    /\ lockOwner' = 2
    /\ UNCHANGED <<slotState, disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed,
                   recvFence, recvCommitted, recvOrigGen, creditCount, inFlight,
                   exportReady, exportPublished>>

SettleDirectAck ==
    /\ slotState = "DISPATCHED"
    /\ disposition = "OPEN"
    /\ lockOwner = 1
    /\ recvCommitted = 1
    /\ recvOrigGen = gen
    /\ slotState' = "COMMITTED"
    /\ disposition' = "COMMITTED_VERIFIED"
    /\ lockOwner' = 0
    /\ exportReady' = TRUE
    /\ UNCHANGED <<gen, pendingProbeGen, absenceWitnessGen, sendsUsed, recvFence,
                   recvCommitted, recvOrigGen, creditCount, inFlight, exportPublished>>

PublishExport ==
    /\ slotState = "COMMITTED"
    /\ exportReady = TRUE
    /\ exportPublished = FALSE
    /\ exportPublished' = TRUE
    /\ UNCHANGED <<slotState, disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed,
                   lockOwner, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, exportReady>>

AwardCredit ==
    /\ slotState = "COMMITTED"
    /\ exportPublished = TRUE
    /\ creditCount = 0
    /\ creditCount' = 1
    /\ UNCHANGED <<slotState, disposition, gen, pendingProbeGen, absenceWitnessGen, sendsUsed,
                   lockOwner, recvFence, recvCommitted, recvOrigGen, inFlight,
                   exportReady, exportPublished>>

TerminalOrHorizonStutter ==
    /\ ((slotState = "COMMITTED" /\ exportPublished /\ creditCount = 1)
        \/ (disposition \in {"CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"} /\ lockOwner \in {0, 2})
        \/ HorizonExhausted)
    /\ UNCHANGED vars

Next ==
    \/ Reserve
    \/ CancelPreDispatch
    \/ Claim
    \/ \E g \in inFlight : ReceiverApply(g)
    \/ TransportTimeout
    \/ BumpProbeFence
    \/ FenceAndProbe
    \/ PrepareRetry
    \/ CloseRetries
    \/ OtherSlotAcquiresLock
    \/ SettleDirectAck
    \/ PublishExport
    \/ AwardCredit
    \/ TerminalOrHorizonStutter

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----
AtMostOnceTransition == recvCommitted <= 1
SingleCompletionCredit == creditCount <= 1
CreditImpliesCommittedAndPublished == (creditCount = 1) => (recvCommitted = 1 /\ exportPublished)
LockRetentionUnderUncertainty == (slotState \in {"RESERVED", "DISPATCHED", "IN_DOUBT"}) => (lockOwner = 1 /\ disposition = "OPEN")
NoBlindRetryUnderAmbiguity == sendsUsed <= MaxSends
ZombieFenceSafety == (slotState = "ABORTED_PROVEN") => (recvFence >= gen /\ recvCommitted = 0) \/ (disposition = "CANCELLED_PRE_DISPATCH" /\ sendsUsed = 0)
ClosedDispositionBlocksPrimaryLock == (disposition \in {"CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"}) => (lockOwner # 1 /\ slotState = "ABORTED_PROVEN")
=============================================================================
