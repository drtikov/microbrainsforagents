------------------ MODULE AtifStreamConsolidationIntegrity ------------------
EXTENDS Naturals

(* Formal model of v0.63.0 Proof-Carrying ATIF v2.0 Stream Consolidation:
   - 3-state turn machine: "IDLE" | "GENERATING" | "OBSERVED"
   - Sticky action error monotonicity (once TRUE, never clears across R2 updates)
   - Redaction-before-offloading non-leakage (blobOffloaded => redactedBeforeOffload)
   - Order-independent branch-completeness seal (pruning a branch invalidates sealOk)
   - Provenance-aware rollup deduplication (copied prefix steps never double-counted)
*)

VARIABLES
    turnState,             \* "IDLE" | "GENERATING" | "OBSERVED"
    actionError,           \* BOOLEAN (sticky)
    redactedBeforeOffload, \* BOOLEAN
    blobOffloaded,         \* BOOLEAN
    branchCount,           \* 0..2 (observed sibling branches)
    sealedBranchCount,     \* 0..2 (sealed count in attestation extension)
    sealOk,                \* BOOLEAN
    ownStepTokens,         \* 0..3
    copiedPrefixTokens,    \* 0..2
    countedTokens          \* 0..3 (must equal ownStepTokens, never includes copiedPrefixTokens)

vars == <<turnState, actionError, redactedBeforeOffload, blobOffloaded,
          branchCount, sealedBranchCount, sealOk,
          ownStepTokens, copiedPrefixTokens, countedTokens>>

TypeOK ==
    /\ turnState \in {"IDLE", "GENERATING", "OBSERVED"}
    /\ actionError \in BOOLEAN
    /\ redactedBeforeOffload \in BOOLEAN
    /\ blobOffloaded \in BOOLEAN
    /\ branchCount \in 0..2
    /\ sealedBranchCount \in 0..2
    /\ sealOk \in BOOLEAN
    /\ ownStepTokens \in 0..3
    /\ copiedPrefixTokens \in 0..2
    /\ countedTokens \in 0..3

Init ==
    /\ turnState = "IDLE"
    /\ actionError = FALSE
    /\ redactedBeforeOffload = FALSE
    /\ blobOffloaded = FALSE
    /\ branchCount = 0
    /\ sealedBranchCount = 0
    /\ sealOk = TRUE
    /\ ownStepTokens = 0
    /\ copiedPrefixTokens = 0
    /\ countedTokens = 0

OpenAgentTurn ==
    /\ turnState \in {"IDLE", "OBSERVED"}
    /\ turnState' = "GENERATING"
    /\ UNCHANGED <<actionError, redactedBeforeOffload, blobOffloaded,
                   branchCount, sealedBranchCount, sealOk,
                   ownStepTokens, copiedPrefixTokens, countedTokens>>

ObserveAction ==
    /\ turnState \in {"GENERATING", "OBSERVED"}
    /\ \E err \in BOOLEAN:
        actionError' = (actionError \/ err)
    /\ turnState' = "OBSERVED"
    /\ UNCHANGED <<redactedBeforeOffload, blobOffloaded,
                   branchCount, sealedBranchCount, sealOk,
                   ownStepTokens, copiedPrefixTokens, countedTokens>>

RedactAndOffload ==
    /\ ~blobOffloaded
    /\ redactedBeforeOffload' = TRUE
    /\ blobOffloaded' = TRUE
    /\ UNCHANGED <<turnState, actionError, branchCount, sealedBranchCount, sealOk,
                   ownStepTokens, copiedPrefixTokens, countedTokens>>

EmitBranchAndSeal ==
    /\ branchCount < 2
    /\ branchCount' = branchCount + 1
    /\ sealedBranchCount' = branchCount + 1
    /\ sealOk' = TRUE
    /\ UNCHANGED <<turnState, actionError, redactedBeforeOffload, blobOffloaded,
                   ownStepTokens, copiedPrefixTokens, countedTokens>>

AttackerPruneBranch ==
    /\ branchCount > 0
    /\ branchCount' = branchCount - 1
    /\ sealOk' = (branchCount' = sealedBranchCount)
    /\ UNCHANGED <<turnState, actionError, redactedBeforeOffload, blobOffloaded,
                   sealedBranchCount, ownStepTokens, copiedPrefixTokens, countedTokens>>

RecordOwnStepToken ==
    /\ ownStepTokens < 3
    /\ ownStepTokens' = ownStepTokens + 1
    /\ countedTokens' = ownStepTokens + 1
    /\ UNCHANGED <<turnState, actionError, redactedBeforeOffload, blobOffloaded,
                   branchCount, sealedBranchCount, sealOk, copiedPrefixTokens>>

CopyPrefixStep ==
    /\ copiedPrefixTokens < 2
    /\ copiedPrefixTokens' = copiedPrefixTokens + 1
    /\ countedTokens' = ownStepTokens
    /\ UNCHANGED <<turnState, actionError, redactedBeforeOffload, blobOffloaded,
                   branchCount, sealedBranchCount, sealOk, ownStepTokens>>

ResetToIdle ==
    /\ turnState' = "IDLE"
    /\ UNCHANGED <<actionError, redactedBeforeOffload, blobOffloaded,
                   branchCount, sealedBranchCount, sealOk,
                   ownStepTokens, copiedPrefixTokens, countedTokens>>

Stutter ==
    UNCHANGED vars

Next ==
    \/ OpenAgentTurn
    \/ ObserveAction
    \/ RedactAndOffload
    \/ EmitBranchAndSeal
    \/ AttackerPruneBranch
    \/ RecordOwnStepToken
    \/ CopyPrefixStep
    \/ ResetToIdle
    \/ Stutter

Spec == Init /\ [][Next]_vars

StickyActionErrorNeverClears ==
    [][actionError => actionError']_vars

OffloadedBlobNeverUnredacted ==
    blobOffloaded => redactedBeforeOffload

PrunedBranchInvalidatesSeal ==
    (branchCount # sealedBranchCount) => ~sealOk

CopiedPrefixNeverDoubleCounted ==
    countedTokens = ownStepTokens

=============================================================================
