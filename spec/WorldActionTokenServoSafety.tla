-------------------- MODULE WorldActionTokenServoSafety --------------------
EXTENDS Naturals

(* Formal model of v0.61.0 20 Hz (50 ms) World-Action Token Producer <->
   1 kHz (1 ms) APFX v4 Seqlock Servo Consumer safety invariants:
   - Separate committedSeq, shmSeq (odd during write), sampledSeq (reader snapshot),
     pendingCandidateValid (allows bad interior-tail or unconverged candidates to be proposed),
     and monotonic stopGeneration revocation latch.
   - ConcurrentReaderDuringOddWrite proves overlapping readers never commit torn odd sequences.
   - Mid-segment revocation (servoTick < 2) transitions to LOCAL_C1_BRAKE (never jumping to
     future planned tail anchor), whereas planned 50ms expiry (servoTick >= 2) rides SAFE_STOP_TAIL.
   - Regenerative over-voltage critical trip (OVP_CRIT) forces OVP_HALT.
*)

VARIABLES
    visionState,           \* "CLEAN" | "OOD_MILD" | "FROZEN_ENCODER" | "COLLISION_CONTRADICTION"
    shmSeq,                \* 0..6 (even = committed APFX v4 token, odd = write in progress)
    committedSeq,          \* 0..6 (always even, highest completed valid commit)
    sampledSeq,            \* 0..6 (always even, last verified snapshot held by reader)
    pendingCandidateValid, \* BOOLEAN (FALSE models bad interior tail or unconverged derate)
    stopGeneration,        \* 0..2 (monotonic revocation latch bumped on reject/denial)
    activeStopGen,         \* 0..2 (stopGeneration pinned when sampledSeq was committed)
    tokenValid,            \* BOOLEAN
    tailZeroTerminal,      \* BOOLEAN
    servoTick,             \* 0..4 (0..1 = active 50ms, 2..3 = 200ms braking tail, 4 = hold)
    servoMode,             \* "IDLE" | "ACTIVE_SPLINE" | "SAFE_STOP_TAIL" | "LOCAL_C1_BRAKE" | "BALANCED_HOLD" | "OVP_HALT"
    busRegime              \* "NOMINAL" | "REGEN_SURGE_CLAMPED" | "OVP_CRIT"

vars == <<visionState, shmSeq, committedSeq, sampledSeq, pendingCandidateValid,
          stopGeneration, activeStopGen, tokenValid, tailZeroTerminal,
          servoTick, servoMode, busRegime>>

TypeOK ==
    /\ visionState \in {"CLEAN", "OOD_MILD", "FROZEN_ENCODER", "COLLISION_CONTRADICTION"}
    /\ shmSeq \in 0..6
    /\ committedSeq \in 0..6
    /\ (committedSeq % 2) = 0
    /\ sampledSeq \in 0..6
    /\ (sampledSeq % 2) = 0
    /\ pendingCandidateValid \in BOOLEAN
    /\ stopGeneration \in 0..2
    /\ activeStopGen \in 0..2
    /\ tokenValid \in BOOLEAN
    /\ tailZeroTerminal \in BOOLEAN
    /\ servoTick \in 0..4
    /\ servoMode \in {"IDLE", "ACTIVE_SPLINE", "SAFE_STOP_TAIL", "LOCAL_C1_BRAKE", "BALANCED_HOLD", "OVP_HALT"}
    /\ busRegime \in {"NOMINAL", "REGEN_SURGE_CLAMPED", "OVP_CRIT"}

Init ==
    /\ visionState = "CLEAN"
    /\ shmSeq = 0
    /\ committedSeq = 0
    /\ sampledSeq = 0
    /\ pendingCandidateValid = TRUE
    /\ stopGeneration = 0
    /\ activeStopGen = 0
    /\ tokenValid = FALSE
    /\ tailZeroTerminal = TRUE
    /\ servoTick = 0
    /\ servoMode = "IDLE"
    /\ busRegime = "NOMINAL"

VisionDegradesOrFreezes ==
    /\ servoMode # "OVP_HALT"
    /\ \E nextV \in {"CLEAN", "OOD_MILD", "FROZEN_ENCODER", "COLLISION_CONTRADICTION"}:
        /\ nextV # visionState
        /\ visionState' = nextV
        /\ IF nextV \in {"FROZEN_ENCODER", "COLLISION_CONTRADICTION"}
           THEN /\ stopGeneration' = IF stopGeneration < 2 THEN stopGeneration + 1 ELSE stopGeneration
                /\ IF servoMode = "ACTIVE_SPLINE"
                   THEN servoMode' = IF servoTick < 2 THEN "LOCAL_C1_BRAKE" ELSE "SAFE_STOP_TAIL"
                   ELSE UNCHANGED servoMode
           ELSE /\ UNCHANGED stopGeneration
                /\ UNCHANGED servoMode
    /\ UNCHANGED <<shmSeq, committedSeq, sampledSeq, pendingCandidateValid,
                   activeStopGen, tokenValid, tailZeroTerminal, servoTick, busRegime>>

ProposeAndDenyBadCandidate ==
    /\ (shmSeq % 2) = 0
    /\ pendingCandidateValid = TRUE
    /\ stopGeneration < 2
    /\ pendingCandidateValid' = FALSE
    /\ stopGeneration' = stopGeneration + 1
    /\ IF servoMode = "ACTIVE_SPLINE"
       THEN servoMode' = IF servoTick < 2 THEN "LOCAL_C1_BRAKE" ELSE "SAFE_STOP_TAIL"
       ELSE UNCHANGED servoMode
    /\ UNCHANGED <<visionState, shmSeq, committedSeq, sampledSeq,
                   activeStopGen, tokenValid, tailZeroTerminal, servoTick, busRegime>>

BeginSeqlockWrite ==
    /\ (shmSeq % 2) = 0
    /\ shmSeq < 6
    /\ busRegime # "OVP_CRIT"
    /\ visionState \in {"CLEAN", "OOD_MILD"}
    /\ tailZeroTerminal = TRUE
    /\ pendingCandidateValid = TRUE
    /\ shmSeq' = shmSeq + 1
    /\ UNCHANGED <<visionState, committedSeq, sampledSeq, pendingCandidateValid,
                   stopGeneration, activeStopGen, tokenValid, tailZeroTerminal, servoTick, servoMode, busRegime>>

ConcurrentReaderDuringOddWrite ==
    /\ (shmSeq % 2) = 1
    /\ sampledSeq' = committedSeq
    /\ UNCHANGED <<visionState, shmSeq, committedSeq, pendingCandidateValid,
                   stopGeneration, activeStopGen, tokenValid, tailZeroTerminal, servoTick, servoMode, busRegime>>

CommitSeqlockWrite ==
    /\ (shmSeq % 2) = 1
    /\ shmSeq < 6
    /\ shmSeq' = shmSeq + 1
    /\ IF visionState \in {"CLEAN", "OOD_MILD"} /\ busRegime # "OVP_CRIT" /\ tailZeroTerminal /\ pendingCandidateValid
       THEN /\ committedSeq' = shmSeq + 1
            /\ sampledSeq' = shmSeq + 1
            /\ activeStopGen' = stopGeneration
            /\ tokenValid' = TRUE
            /\ servoTick' = 0
            /\ servoMode' = "ACTIVE_SPLINE"
       ELSE /\ UNCHANGED committedSeq
            /\ UNCHANGED sampledSeq
            /\ UNCHANGED activeStopGen
            /\ tokenValid' = FALSE
            /\ IF servoMode = "ACTIVE_SPLINE"
               THEN servoMode' = IF servoTick < 2 THEN "LOCAL_C1_BRAKE" ELSE "SAFE_STOP_TAIL"
               ELSE UNCHANGED servoMode
            /\ UNCHANGED servoTick
    /\ UNCHANGED <<visionState, pendingCandidateValid, stopGeneration, tailZeroTerminal, busRegime>>

VetoFaultedVisionToken ==
    /\ visionState \in {"FROZEN_ENCODER", "COLLISION_CONTRADICTION"}
    /\ servoMode = "ACTIVE_SPLINE"
    /\ servoMode' = IF servoTick < 2 THEN "LOCAL_C1_BRAKE" ELSE "SAFE_STOP_TAIL"
    /\ UNCHANGED <<visionState, shmSeq, committedSeq, sampledSeq, pendingCandidateValid,
                   stopGeneration, activeStopGen, tokenValid, tailZeroTerminal, servoTick, busRegime>>

ServoStep1kHz ==
    /\ servoMode \in {"ACTIVE_SPLINE", "SAFE_STOP_TAIL", "LOCAL_C1_BRAKE"}
    /\ servoTick < 4
    /\ servoTick' = servoTick + 1
    /\ IF stopGeneration > activeStopGen
       THEN servoMode' = IF servoTick' < 2 THEN "LOCAL_C1_BRAKE" ELSE "BALANCED_HOLD"
       ELSE IF servoTick' < 2
               /\ (shmSeq % 2) = 0
               /\ tokenValid
               /\ visionState \in {"CLEAN", "OOD_MILD"}
               /\ busRegime # "OVP_CRIT"
            THEN servoMode' = "ACTIVE_SPLINE"
            ELSE IF servoTick' < 4
                 THEN servoMode' = IF servoMode = "LOCAL_C1_BRAKE" THEN "LOCAL_C1_BRAKE" ELSE "SAFE_STOP_TAIL"
                 ELSE servoMode' = "BALANCED_HOLD"
    /\ UNCHANGED <<visionState, shmSeq, committedSeq, sampledSeq, pendingCandidateValid,
                   stopGeneration, activeStopGen, tokenValid, tailZeroTerminal, busRegime>>

BusRegenEvent ==
    /\ servoMode # "OVP_HALT"
    /\ \/ /\ busRegime = "NOMINAL"
          /\ busRegime' = "REGEN_SURGE_CLAMPED"
          /\ UNCHANGED servoMode
       \/ /\ busRegime' = "OVP_CRIT"
          /\ servoMode' = "OVP_HALT"
    /\ UNCHANGED <<visionState, shmSeq, committedSeq, sampledSeq, pendingCandidateValid,
                   stopGeneration, activeStopGen, tokenValid, tailZeroTerminal, servoTick>>

TerminalStutter ==
    /\ (shmSeq = 6 \/ servoMode \in {"BALANCED_HOLD", "OVP_HALT"} \/ ~pendingCandidateValid)
    /\ UNCHANGED vars

Next ==
    \/ VisionDegradesOrFreezes
    \/ ProposeAndDenyBadCandidate
    \/ BeginSeqlockWrite
    \/ ConcurrentReaderDuringOddWrite
    \/ CommitSeqlockWrite
    \/ VetoFaultedVisionToken
    \/ ServoStep1kHz
    \/ BusRegenEvent
    \/ TerminalStutter

Spec == Init /\ [][Next]_vars

(* Safety Invariants *)
NoTornOddReadInActiveSpline ==
    (servoMode = "ACTIVE_SPLINE") => tokenValid

SampledSnapshotAlwaysCommittedEven ==
    ((sampledSeq % 2) = 0) /\ (sampledSeq <= committedSeq)

NoOpenLoopActiveSplineOnFrozenOrContradictedVision ==
    (visionState \in {"FROZEN_ENCODER", "COLLISION_CONTRADICTION"}) =>
        (servoMode # "ACTIVE_SPLINE")

RevocationLatchBlocksActiveSpline ==
    (stopGeneration > activeStopGen) => (servoMode # "ACTIVE_SPLINE")

ContinuousTailOn50msStall ==
    (servoTick >= 2) => (servoMode # "ACTIVE_SPLINE")

TailAlwaysHasZeroTerminalVelocity ==
    tokenValid => (tailZeroTerminal = TRUE)

NoActiveTorqueUnderOvpCrit ==
    (busRegime = "OVP_CRIT") => (servoMode # "ACTIVE_SPLINE")

=============================================================================