------------------------- MODULE EffectFinality -------------------------
EXTENDS Naturals

CONSTANTS MaxGen, MaxSends

VARIABLES
    slotState,        \* "PLANNED" | "RESERVED" | "DISPATCHED" | "IN_DOUBT" | "ABORTED_PROVEN" | "COMMITTED"
    gen,              \* current host fence generation
    pendingProbeGen,  \* durably persisted probe fence before probing receiver
    sendsUsed,        \* total dispatch claims persisted (<= MaxSends)
    lockHeld,         \* TRUE while effect_locks row exists
    recvFence,        \* receiver installed_fence (monotonically increasing)
    recvCommitted,    \* number of committed business transitions at receiver (must stay <= 1)
    recvOrigGen,      \* generation that committed at receiver (0 if none)
    creditCount,      \* completion credits awarded (must stay <= 1)
    inFlight,         \* set of dispatched attempt generations still possibly in network
    probeProvedAbsent \* TRUE iff a barrier probe >= pendingProbeGen saw no receipt

vars == <<slotState, gen, pendingProbeGen, sendsUsed, lockHeld, recvFence,
          recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

TypeOK ==
    /\ slotState \in {"PLANNED", "RESERVED", "DISPATCHED", "IN_DOUBT", "ABORTED_PROVEN", "COMMITTED"}
    /\ gen \in 0..MaxGen
    /\ pendingProbeGen \in 0..MaxGen
    /\ sendsUsed \in 0..MaxSends
    /\ lockHeld \in BOOLEAN
    /\ recvFence \in 0..MaxGen
    /\ recvCommitted \in 0..2
    /\ recvOrigGen \in 0..MaxGen
    /\ creditCount \in 0..2
    /\ inFlight \subseteq 1..MaxGen
    /\ probeProvedAbsent \in BOOLEAN

Init ==
    /\ slotState = "PLANNED"
    /\ gen = 0
    /\ pendingProbeGen = 0
    /\ sendsUsed = 0
    /\ lockHeld = FALSE
    /\ recvFence = 0
    /\ recvCommitted = 0
    /\ recvOrigGen = 0
    /\ creditCount = 0
    /\ inFlight = {}
    /\ probeProvedAbsent = FALSE

Reserve ==
    /\ slotState = "PLANNED"
    /\ gen + 1 <= MaxGen
    /\ slotState' = "RESERVED"
    /\ gen' = gen + 1
    /\ pendingProbeGen' = gen'
    /\ lockHeld' = TRUE
    /\ UNCHANGED <<sendsUsed, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

Claim ==
    /\ slotState = "RESERVED"
    /\ sendsUsed < MaxSends
    /\ slotState' = "DISPATCHED"
    /\ sendsUsed' = sendsUsed + 1
    /\ inFlight' = inFlight \cup {gen}
    /\ probeProvedAbsent' = FALSE
    /\ UNCHANGED <<gen, pendingProbeGen, lockHeld, recvFence, recvCommitted, recvOrigGen, creditCount>>

\* Receiver fenced apply (idempotent on duplicate slot, rejects g < recvFence).
ReceiverApply(g) ==
    /\ g \in inFlight
    /\ g >= recvFence
    /\ recvFence' = g
    /\ IF recvCommitted = 0
       THEN /\ recvCommitted' = 1
            /\ recvOrigGen' = g
       ELSE UNCHANGED <<recvCommitted, recvOrigGen>>
    /\ UNCHANGED <<slotState, gen, pendingProbeGen, sendsUsed, lockHeld, creditCount, inFlight, probeProvedAbsent>>

TransportTimeout ==
    /\ slotState = "DISPATCHED"
    /\ slotState' = "IN_DOUBT"
    /\ UNCHANGED <<gen, pendingProbeGen, sendsUsed, lockHeld, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

\* Recovery persists pendingProbeGen BEFORE probing the receiver.
BumpProbeFence ==
    /\ slotState \in {"DISPATCHED", "IN_DOUBT"}
    /\ ((IF gen > pendingProbeGen THEN gen ELSE pendingProbeGen) + 1) <= MaxGen
    /\ pendingProbeGen' = (IF gen > pendingProbeGen THEN gen ELSE pendingProbeGen) + 1
    /\ slotState' = "IN_DOUBT"
    /\ UNCHANGED <<gen, sendsUsed, lockHeld, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

\* Atomic fence_and_probe at receiver using bumped pendingProbeGen (> gen).
FenceAndProbe ==
    /\ slotState = "IN_DOUBT"
    /\ pendingProbeGen > gen
    /\ pendingProbeGen >= recvFence
    /\ recvFence' = pendingProbeGen
    /\ IF recvCommitted = 1
       THEN /\ slotState' = "COMMITTED"
            /\ gen' = pendingProbeGen
            /\ lockHeld' = FALSE
            /\ creditCount' = IF creditCount = 0 THEN 1 ELSE creditCount
            /\ probeProvedAbsent' = FALSE
       ELSE /\ slotState' = "ABORTED_PROVEN"
            /\ gen' = pendingProbeGen
            /\ probeProvedAbsent' = TRUE
            /\ UNCHANGED <<lockHeld, creditCount>>
    /\ UNCHANGED <<pendingProbeGen, sendsUsed, recvCommitted, recvOrigGen, inFlight>>

\* Bounded Attempt 2 only after ABORTED_PROVEN with lock still held, sends < MaxSends, and strictly higher generation.
PrepareRetry ==
    /\ slotState = "ABORTED_PROVEN"
    /\ lockHeld = TRUE
    /\ probeProvedAbsent = TRUE
    /\ sendsUsed < MaxSends
    /\ gen + 1 <= MaxGen
    /\ slotState' = "RESERVED"
    /\ gen' = gen + 1
    /\ pendingProbeGen' = gen'
    /\ UNCHANGED <<sendsUsed, lockHeld, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

CloseRetries ==
    /\ slotState = "ABORTED_PROVEN"
    /\ lockHeld = TRUE
    /\ lockHeld' = FALSE
    /\ UNCHANGED <<slotState, gen, pendingProbeGen, sendsUsed, recvFence, recvCommitted, recvOrigGen, creditCount, inFlight, probeProvedAbsent>>

SettleDirectAck ==
    /\ slotState = "DISPATCHED"
    /\ recvCommitted = 1
    /\ recvOrigGen = gen
    /\ slotState' = "COMMITTED"
    /\ lockHeld' = FALSE
    /\ creditCount' = IF creditCount = 0 THEN 1 ELSE creditCount
    /\ UNCHANGED <<gen, pendingProbeGen, sendsUsed, recvFence, recvCommitted, recvOrigGen, inFlight, probeProvedAbsent>>

TerminalOrHorizonStutter ==
    /\ (slotState = "COMMITTED"
        \/ (slotState = "ABORTED_PROVEN" /\ ~lockHeld)
        \/ (gen = MaxGen /\ pendingProbeGen = MaxGen))
    /\ UNCHANGED vars

Next ==
    \/ Reserve
    \/ Claim
    \/ \E g \in inFlight : ReceiverApply(g)
    \/ TransportTimeout
    \/ BumpProbeFence
    \/ FenceAndProbe
    \/ PrepareRetry
    \/ CloseRetries
    \/ SettleDirectAck
    \/ TerminalOrHorizonStutter

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----
AtMostOnceTransition == recvCommitted <= 1
SingleCompletionCredit == creditCount <= 1
CreditImpliesCommitted == (creditCount = 1) => (recvCommitted = 1)
LockRetentionUnderUncertainty == (slotState \in {"RESERVED", "DISPATCHED", "IN_DOUBT"}) => lockHeld
NoBlindRetryUnderAmbiguity == sendsUsed <= MaxSends
ZombieFenceSafety == (slotState = "ABORTED_PROVEN") => (recvFence >= gen /\ recvCommitted = 0)
=============================================================================
