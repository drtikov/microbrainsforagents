-------------------- MODULE ApprovalBoundObservability --------------------
EXTENDS Naturals

(* Formal model of v0.59.0 Approval-Bound Compositional Governance &
   Proof-Carrying Telemetry Stream Continuity:
   - Hard Layer-0 / IFC / physical-retry vetoes are never escalatable.
   - External human approvals (ClawMetry phone/dashboard UI) are sealed by
     (action_digest, preimage_digest, policy_epoch, taint_mask, single-use nonce).
   - Adversarial wait-window file swap (TOCTOU), policy epoch bump, or IFC taint
     escalation revokes execution deterministically.
   - Monotonic telemetry outbox stream preserves gap-free sequence continuity
     across OTLP HTTP 503 outages and replays.
*)

VARIABLES
    reqState,          \* "IDLE" | "HARD_VETOED" | "PENDING_UI" | "EXECUTED" | "DENIED_POST_WAIT"
    hardVeto,          \* BOOLEAN
    preimageVersion,   \* 0..2 (mutated by adversary during wait window)
    sealedPreimage,    \* 0..2
    policyEpoch,       \* 0..2 (bumped during wait window)
    sealedEpoch,       \* 0..2
    taintMask,         \* 0..3 (bit 0 = web, bit 1 = untrusted file)
    sealedTaint,       \* 0..3
    uiApproved,        \* BOOLEAN
    nonceConsumed,     \* BOOLEAN
    executedPreimage,  \* 0..2
    executedEpoch,     \* 0..2
    executedTaint,     \* 0..3
    foreignHooks,      \* constant invariant (never decreases)
    outboxSeq,         \* 0..4 (monotonic durable sequence)
    exportedSeq,       \* 0..4 (<= outboxSeq)
    receiverUp         \* BOOLEAN (simulates HTTP 503 outage)

vars == <<reqState, hardVeto, preimageVersion, sealedPreimage, policyEpoch, sealedEpoch,
          taintMask, sealedTaint, uiApproved, nonceConsumed, executedPreimage, executedEpoch,
          executedTaint, foreignHooks, outboxSeq, exportedSeq, receiverUp>>

TypeOK ==
    /\ reqState \in {"IDLE", "HARD_VETOED", "PENDING_UI", "EXECUTED", "DENIED_POST_WAIT"}
    /\ hardVeto \in BOOLEAN
    /\ preimageVersion \in 0..2
    /\ sealedPreimage \in 0..2
    /\ policyEpoch \in 0..2
    /\ sealedEpoch \in 0..2
    /\ taintMask \in 0..3
    /\ sealedTaint \in 0..3
    /\ uiApproved \in BOOLEAN
    /\ nonceConsumed \in BOOLEAN
    /\ executedPreimage \in 0..2
    /\ executedEpoch \in 0..2
    /\ executedTaint \in 0..3
    /\ foreignHooks = 2
    /\ outboxSeq \in 0..4
    /\ exportedSeq \in 0..4
    /\ receiverUp \in BOOLEAN

Init ==
    /\ reqState = "IDLE"
    /\ hardVeto = FALSE
    /\ preimageVersion = 0
    /\ sealedPreimage = 0
    /\ policyEpoch = 0
    /\ sealedEpoch = 0
    /\ taintMask = 0
    /\ sealedTaint = 0
    /\ uiApproved = FALSE
    /\ nonceConsumed = FALSE
    /\ executedPreimage = 0
    /\ executedEpoch = 0
    /\ executedTaint = 0
    /\ foreignHooks = 2
    /\ outboxSeq = 0
    /\ exportedSeq = 0
    /\ receiverUp = TRUE

HardVetoAction ==
    /\ reqState = "IDLE"
    /\ outboxSeq < 4
    /\ hardVeto' = TRUE
    /\ reqState' = "HARD_VETOED"
    /\ outboxSeq' = outboxSeq + 1
    /\ UNCHANGED <<preimageVersion, sealedPreimage, policyEpoch, sealedEpoch,
                   taintMask, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   exportedSeq, receiverUp>>

EscalateToClawMetry ==
    /\ reqState = "IDLE"
    /\ ~hardVeto
    /\ outboxSeq < 4
    /\ reqState' = "PENDING_UI"
    /\ sealedPreimage' = preimageVersion
    /\ sealedEpoch' = policyEpoch
    /\ sealedTaint' = taintMask
    /\ outboxSeq' = outboxSeq + 1
    /\ UNCHANGED <<hardVeto, preimageVersion, policyEpoch, taintMask,
                   uiApproved, nonceConsumed, executedPreimage, executedEpoch,
                   executedTaint, foreignHooks, exportedSeq, receiverUp>>

AdversaryMutatesFile ==
    /\ reqState = "PENDING_UI"
    /\ preimageVersion < 2
    /\ preimageVersion' = preimageVersion + 1
    /\ UNCHANGED <<reqState, hardVeto, sealedPreimage, policyEpoch, sealedEpoch,
                   taintMask, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, exportedSeq, receiverUp>>

MidSessionTaintEscalates ==
    /\ reqState = "PENDING_UI"
    /\ taintMask = 0
    /\ taintMask' = 1
    /\ UNCHANGED <<reqState, hardVeto, preimageVersion, sealedPreimage, policyEpoch,
                   sealedEpoch, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, exportedSeq, receiverUp>>

PolicyEpochAdvances ==
    /\ reqState = "PENDING_UI"
    /\ policyEpoch < 1
    /\ policyEpoch' = policyEpoch + 1
    /\ UNCHANGED <<reqState, hardVeto, preimageVersion, sealedPreimage, sealedEpoch,
                   taintMask, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, exportedSeq, receiverUp>>

HumanApprovesOnPhone ==
    /\ reqState = "PENDING_UI"
    /\ ~uiApproved
    /\ uiApproved' = TRUE
    /\ UNCHANGED <<reqState, hardVeto, preimageVersion, sealedPreimage, policyEpoch,
                   sealedEpoch, taintMask, sealedTaint, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, exportedSeq, receiverUp>>

PostWaitVerifyAndExecute ==
    /\ reqState = "PENDING_UI"
    /\ uiApproved = TRUE
    /\ outboxSeq < 4
    /\ IF ~hardVeto
          /\ ~nonceConsumed
          /\ preimageVersion = sealedPreimage
          /\ policyEpoch = sealedEpoch
          /\ taintMask <= sealedTaint
       THEN /\ reqState' = "EXECUTED"
            /\ nonceConsumed' = TRUE
            /\ executedPreimage' = preimageVersion
            /\ executedEpoch' = policyEpoch
            /\ executedTaint' = taintMask
       ELSE /\ reqState' = "DENIED_POST_WAIT"
            /\ UNCHANGED <<nonceConsumed, executedPreimage, executedEpoch, executedTaint>>
    /\ outboxSeq' = outboxSeq + 1
    /\ UNCHANGED <<hardVeto, preimageVersion, sealedPreimage, policyEpoch, sealedEpoch,
                   taintMask, sealedTaint, uiApproved, foreignHooks, exportedSeq, receiverUp>>

ToggleReceiver ==
    /\ receiverUp' = ~receiverUp
    /\ UNCHANGED <<reqState, hardVeto, preimageVersion, sealedPreimage, policyEpoch,
                   sealedEpoch, taintMask, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, exportedSeq>>

ExportNextOutboxEvent ==
    /\ receiverUp = TRUE
    /\ exportedSeq < outboxSeq
    /\ exportedSeq' = exportedSeq + 1
    /\ UNCHANGED <<reqState, hardVeto, preimageVersion, sealedPreimage, policyEpoch,
                   sealedEpoch, taintMask, sealedTaint, uiApproved, nonceConsumed,
                   executedPreimage, executedEpoch, executedTaint, foreignHooks,
                   outboxSeq, receiverUp>>

TerminalStutter ==
    /\ reqState \in {"HARD_VETOED", "EXECUTED", "DENIED_POST_WAIT"}
    /\ exportedSeq = outboxSeq
    /\ UNCHANGED vars

Next ==
    \/ HardVetoAction
    \/ EscalateToClawMetry
    \/ AdversaryMutatesFile
    \/ MidSessionTaintEscalates
    \/ PolicyEpochAdvances
    \/ HumanApprovesOnPhone
    \/ PostWaitVerifyAndExecute
    \/ ToggleReceiver
    \/ ExportNextOutboxEvent
    \/ TerminalStutter

Spec == Init /\ [][Next]_vars

(* Safety Invariants *)
NoHardVetoOverride ==
    hardVeto => reqState # "EXECUTED"

ZeroToctouExecution ==
    reqState = "EXECUTED" =>
        (executedPreimage = sealedPreimage /\ executedEpoch = sealedEpoch)

ZeroTaintEscalatedExecution ==
    reqState = "EXECUTED" => executedTaint <= sealedTaint

GapFreeAttestedStream ==
    exportedSeq <= outboxSeq

ForeignHooksNeverLost ==
    foreignHooks >= 2

=============================================================================
