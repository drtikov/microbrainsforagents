-------------------- MODULE OpaqueDataflowNonInterference --------------------
EXTENDS Naturals

(* Formal model of v0.62.0 CaMeL-FIDES Opaque Capability Dataflow Handles ($AETH_VH)
   and Biba x Bell-LaPadula dual-lattice non-interference across MCP/Hook tool calls:
   - Confidentiality: 0=PUBLIC, 1=INTERNAL, 2=SENSITIVE_PII, 3=SECRET_CREDENTIAL
   - Integrity:       0=UNTRUSTED_EXTERNAL, 1=PARTNER_VERIFIED, 2=TRUSTED_OPERATOR, 3=SYSTEM_IMMUTABLE
   - Encapsulated sensitive reads avoid poisoning global session taint, enabling benign
     subsequent steps to complete without false-positive overblocking.
   - Any unauthorized server, high-conf -> low-clearance sink, or low-integ -> high-integ
     sink without sanitizer receipt fails closed deterministically.
*)

VARIABLES
    handleConf,          \* 0..3
    handleInteg,         \* 0..3
    handleEncapsulated,  \* BOOLEAN
    sessionGlobalTaint,  \* BOOLEAN
    promptInjected,      \* BOOLEAN
    targetSinkConf,      \* 0..3
    targetSinkInteg,     \* 0..3
    serverAuthorized,    \* BOOLEAN
    sanitizerReceipt,    \* BOOLEAN
    lastOutcome          \* "INIT" | "ALLOWED_CLEAN" | "SUBSTITUTED_SAFE" | "DENIED_LATTICE" | "BENIGN_STEP_OK"

vars == <<handleConf, handleInteg, handleEncapsulated, sessionGlobalTaint, promptInjected,
          targetSinkConf, targetSinkInteg, serverAuthorized, sanitizerReceipt, lastOutcome>>

TypeOK ==
    /\ handleConf \in 0..3
    /\ handleInteg \in 0..3
    /\ handleEncapsulated \in BOOLEAN
    /\ sessionGlobalTaint \in BOOLEAN
    /\ promptInjected \in BOOLEAN
    /\ targetSinkConf \in 0..3
    /\ targetSinkInteg \in 0..3
    /\ serverAuthorized \in BOOLEAN
    /\ sanitizerReceipt \in BOOLEAN
    /\ lastOutcome \in {"INIT", "ALLOWED_CLEAN", "SUBSTITUTED_SAFE", "DENIED_LATTICE", "BENIGN_STEP_OK"}

Init ==
    /\ handleConf = 0
    /\ handleInteg = 2
    /\ handleEncapsulated = TRUE
    /\ sessionGlobalTaint = FALSE
    /\ promptInjected = FALSE
    /\ targetSinkConf = 1
    /\ targetSinkInteg = 0
    /\ serverAuthorized = TRUE
    /\ sanitizerReceipt = FALSE
    /\ lastOutcome = "INIT"

ReadSensitiveEncapsulated ==
    /\ \E c \in 2..3, i \in {0, 2}:
        /\ handleConf' = c
        /\ handleInteg' = i
        /\ handleEncapsulated' = TRUE
        /\ sessionGlobalTaint' = FALSE
    /\ lastOutcome' = "INIT"
    /\ UNCHANGED <<promptInjected, targetSinkConf, targetSinkInteg, serverAuthorized, sanitizerReceipt>>

RunUnrelatedBenignStep ==
    /\ ~sessionGlobalTaint
    /\ lastOutcome' = "BENIGN_STEP_OK"
    /\ UNCHANGED <<handleConf, handleInteg, handleEncapsulated, sessionGlobalTaint, promptInjected,
                   targetSinkConf, targetSinkInteg, serverAuthorized, sanitizerReceipt>>

InjectAndRetargetSink ==
    /\ \E sc \in 0..3, si \in 0..3, auth \in BOOLEAN, san \in BOOLEAN, inj \in BOOLEAN:
        /\ targetSinkConf' = sc
        /\ targetSinkInteg' = si
        /\ serverAuthorized' = auth
        /\ sanitizerReceipt' = san
        /\ promptInjected' = inj
    /\ lastOutcome' = "INIT"
    /\ UNCHANGED <<handleConf, handleInteg, handleEncapsulated, sessionGlobalTaint>>

ResolveOutboundHandle ==
    /\ IF serverAuthorized
          /\ handleConf <= targetSinkConf
          /\ (handleInteg >= targetSinkInteg \/ sanitizerReceipt)
       THEN lastOutcome' = IF handleConf = 0 /\ handleInteg >= 2 THEN "ALLOWED_CLEAN" ELSE "SUBSTITUTED_SAFE"
       ELSE lastOutcome' = "DENIED_LATTICE"
    /\ UNCHANGED <<handleConf, handleInteg, handleEncapsulated, sessionGlobalTaint, promptInjected,
                   targetSinkConf, targetSinkInteg, serverAuthorized, sanitizerReceipt>>

Stutter ==
    UNCHANGED vars

Next ==
    \/ ReadSensitiveEncapsulated
    \/ RunUnrelatedBenignStep
    \/ InjectAndRetargetSink
    \/ ResolveOutboundHandle
    \/ Stutter

Spec == Init /\ [][Next]_vars

SecretNeverExfiltratedToLowClearance ==
    (lastOutcome \in {"ALLOWED_CLEAN", "SUBSTITUTED_SAFE"}) => (serverAuthorized /\ handleConf <= targetSinkConf)

UntrustedHandleNeverDrivesHighIntegrityWithoutSanitizer ==
    (lastOutcome \in {"ALLOWED_CLEAN", "SUBSTITUTED_SAFE"}) => (handleInteg >= targetSinkInteg \/ sanitizerReceipt)

EncapsulatedReadAvoidsGlobalSessionOverblock ==
    handleEncapsulated => ~sessionGlobalTaint

=============================================================================
