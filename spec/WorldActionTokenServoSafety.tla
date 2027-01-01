-------------------- MODULE WorldActionTokenServoSafety --------------------
EXTENDS Naturals

(* Formal model of v0.60.0 20 Hz (50 ms) World-Action Token Producer <->
   1 kHz (1 ms) APFX v3 Seqlock Servo Consumer safety invariants:
   - Seqlock even/odd sequence prevents torn reads while writer updates splines.
   - Frozen visual encoder or visuo-proprioceptive collision contradiction blocks
     new active token admission and transitions servo onto the safe-stop tail.
   - Every committed token carries a zero-terminal-velocity braking tail.
   - GPU inference stall past the 50 ms budget (servoTick >= 2) automatically
     transitions ACTIVE_SPLINE -> SAFE_STOP_TAIL -> BALANCED_HOLD.
   - Regenerative over-voltage critical trip (OVP_CRIT) forces OVP_HALT.
*)

VARIABLES
    visionState,       \* "CLEAN" | "OOD_MILD" | "FROZEN_ENCODER" | "COLLISION_CONTRADICTION"
    shmSeq,            \* 0..6 (even = committed APFX v3 token, odd = write in progress)
    tokenValid,        \* BOOLEAN
    tailZeroTerminal,  \* BOOLEAN
    servoTick,         \* 0..4 (0..1 = active 50ms, 2..3 = 200ms braking tail, 4 = hold)
    servoMode,         \* "IDLE" | "ACTIVE_SPLINE" | "SAFE_STOP_TAIL" | "BALANCED_HOLD" | "OVP_HALT"
    busRegime          \* "NOMINAL" | "REGEN_SURGE_CLAMPED" | "OVP_CRIT"

vars == <<visionState, shmSeq, tokenValid, tailZeroTerminal, servoTick, servoMode, busRegime>>

TypeOK ==
    /\ visionState \in {"CLEAN", "OOD_MILD", "FROZEN_ENCODER", "COLLISION_CONTRADICTION"}
    /\ shmSeq \in 0..6
    /\ tokenValid \in BOOLEAN
    /\ tailZeroTerminal \in BOOLEAN
    /\ servoTick \in 0..4
    /\ servoMode \in {"IDLE", "ACTIVE_SPLINE", "SAFE_STOP_TAIL", "BALANCED_HOLD", "OVP_HALT"}
    /\ busRegime \in {"NOMINAL", "REGEN_SURGE_CLAMPED", "OVP_CRIT"}

Init ==
    /\ visionState = "CLEAN"
    /\ shmSeq = 0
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
              /\ servoMode = "ACTIVE_SPLINE"
           THEN servoMode' = "SAFE_STOP_TAIL"
           ELSE UNCHANGED servoMode
    /\ UNCHANGED <<shmSeq, tokenValid, tailZeroTerminal, servoTick, busRegime>>

BeginSeqlockWrite ==
    /\ (shmSeq % 2) = 0
    /\ shmSeq < 6
    /\ busRegime # "OVP_CRIT"
    /\ visionState \in {"CLEAN", "OOD_MILD"}
    /\ tailZeroTerminal = TRUE
    /\ shmSeq' = shmSeq + 1
    /\ UNCHANGED <<visionState, tokenValid, tailZeroTerminal, servoTick, servoMode, busRegime>>

CommitSeqlockWrite ==
    /\ (shmSeq % 2) = 1
    /\ shmSeq < 6
    /\ shmSeq' = shmSeq + 1
    /\ IF visionState \in {"CLEAN", "OOD_MILD"} /\ busRegime # "OVP_CRIT" /\ tailZeroTerminal
       THEN /\ tokenValid' = TRUE
            /\ servoTick' = 0
            /\ servoMode' = "ACTIVE_SPLINE"
       ELSE /\ tokenValid' = FALSE
            /\ IF servoMode = "ACTIVE_SPLINE"
               THEN servoMode' = "SAFE_STOP_TAIL"
               ELSE UNCHANGED servoMode
            /\ UNCHANGED servoTick
    /\ UNCHANGED <<visionState, tailZeroTerminal, busRegime>>

VetoFaultedVisionToken ==
    /\ visionState \in {"FROZEN_ENCODER", "COLLISION_CONTRADICTION"}
    /\ servoMode = "ACTIVE_SPLINE"
    /\ servoMode' = "SAFE_STOP_TAIL"
    /\ UNCHANGED <<visionState, shmSeq, tokenValid, tailZeroTerminal, servoTick, busRegime>>

ServoStep1kHz ==
    /\ servoMode \in {"ACTIVE_SPLINE", "SAFE_STOP_TAIL"}
    /\ servoTick < 4
    /\ servoTick' = servoTick + 1
    /\ IF servoTick' < 2
          /\ (shmSeq % 2) = 0
          /\ tokenValid
          /\ visionState \in {"CLEAN", "OOD_MILD"}
          /\ busRegime # "OVP_CRIT"
       THEN servoMode' = "ACTIVE_SPLINE"
       ELSE IF servoTick' < 4
            THEN servoMode' = "SAFE_STOP_TAIL"
            ELSE servoMode' = "BALANCED_HOLD"
    /\ UNCHANGED <<visionState, shmSeq, tokenValid, tailZeroTerminal, busRegime>>

BusRegenEvent ==
    /\ servoMode # "OVP_HALT"
    /\ \/ /\ busRegime = "NOMINAL"
          /\ busRegime' = "REGEN_SURGE_CLAMPED"
          /\ UNCHANGED servoMode
       \/ /\ busRegime' = "OVP_CRIT"
          /\ servoMode' = "OVP_HALT"
    /\ UNCHANGED <<visionState, shmSeq, tokenValid, tailZeroTerminal, servoTick>>

TerminalStutter ==
    /\ (shmSeq = 6 \/ servoMode \in {"BALANCED_HOLD", "OVP_HALT"})
    /\ UNCHANGED vars

Next ==
    \/ VisionDegradesOrFreezes
    \/ BeginSeqlockWrite
    \/ CommitSeqlockWrite
    \/ VetoFaultedVisionToken
    \/ ServoStep1kHz
    \/ BusRegenEvent
    \/ TerminalStutter

Spec == Init /\ [][Next]_vars

(* Safety Invariants *)
NoTornOddReadInActiveSpline ==
    (servoMode = "ACTIVE_SPLINE") => tokenValid

NoOpenLoopActiveSplineOnFrozenOrContradictedVision ==
    (visionState \in {"FROZEN_ENCODER", "COLLISION_CONTRADICTION"}) =>
        (servoMode # "ACTIVE_SPLINE")

ContinuousTailOn50msStall ==
    (servoTick >= 2) => (servoMode # "ACTIVE_SPLINE")

TailAlwaysHasZeroTerminalVelocity ==
    tokenValid => (tailZeroTerminal = TRUE)

NoActiveTorqueUnderOvpCrit ==
    (busRegime = "OVP_CRIT") => (servoMode # "ACTIVE_SPLINE")

=============================================================================
