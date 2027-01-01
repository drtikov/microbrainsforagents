------------------------- MODULE EffectRecoveryLiveness -------------------------
EXTENDS Naturals

VARIABLES
    state,          \* "RESERVED" | "DISPATCHED" | "IN_DOUBT" | "COMMITTED" | "CLOSED"
    recvApplied,    \* BOOLEAN
    exportReady,    \* BOOLEAN
    published,      \* BOOLEAN
    credited        \* BOOLEAN

vars == <<state, recvApplied, exportReady, published, credited>>

Init ==
    /\ state = "RESERVED"
    /\ recvApplied = FALSE
    /\ exportReady = FALSE
    /\ published = FALSE
    /\ credited = FALSE

TypeOK ==
    /\ state \in {"RESERVED", "DISPATCHED", "IN_DOUBT", "COMMITTED", "CLOSED"}
    /\ recvApplied \in BOOLEAN
    /\ exportReady \in BOOLEAN
    /\ published \in BOOLEAN
    /\ credited \in BOOLEAN

Dispatch ==
    /\ state = "RESERVED"
    /\ state' = "DISPATCHED"
    /\ UNCHANGED <<recvApplied, exportReady, published, credited>>

CancelUnsent ==
    /\ state = "RESERVED"
    /\ state' = "CLOSED"
    /\ UNCHANGED <<recvApplied, exportReady, published, credited>>

ReceiverCommit ==
    /\ state \in {"DISPATCHED", "IN_DOUBT"}
    /\ recvApplied = FALSE
    /\ recvApplied' = TRUE
    /\ UNCHANGED <<state, exportReady, published, credited>>

LoseAck ==
    /\ state = "DISPATCHED"
    /\ state' = "IN_DOUBT"
    /\ UNCHANGED <<recvApplied, exportReady, published, credited>>

Reconcile ==
    /\ state \in {"DISPATCHED", "IN_DOUBT"}
    /\ IF recvApplied
       THEN /\ state' = "COMMITTED"
            /\ exportReady' = TRUE
       ELSE /\ state' = "CLOSED"
            /\ exportReady' = FALSE
    /\ UNCHANGED <<recvApplied, published, credited>>

Publish ==
    /\ state = "COMMITTED"
    /\ exportReady = TRUE
    /\ published = FALSE
    /\ published' = TRUE
    /\ UNCHANGED <<state, recvApplied, exportReady, credited>>

Finalize ==
    /\ state = "COMMITTED"
    /\ published = TRUE
    /\ credited = FALSE
    /\ credited' = TRUE
    /\ UNCHANGED <<state, recvApplied, exportReady, published>>

Stutter ==
    /\ ((state = "COMMITTED" /\ published /\ credited) \/ state = "CLOSED")
    /\ UNCHANGED vars

Next ==
    \/ Dispatch
    \/ CancelUnsent
    \/ ReceiverCommit
    \/ LoseAck
    \/ Reconcile
    \/ Publish
    \/ Finalize
    \/ Stutter

\* Under weak fairness of the host service actions (Reconcile, Publish, Finalize, CancelUnsent),
\* every uncommitted slot reaches a terminal disposition, committed slots publish, and published slots credit once.
FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(CancelUnsent)
    /\ WF_vars(Reconcile)
    /\ WF_vars(Publish)
    /\ WF_vars(Finalize)

CommittedLeadsToPublished == (state = "COMMITTED" /\ exportReady) ~> published
PublishedLeadsToSingleCredit == published ~> credited
UncommittedLeadsToDisposition == (state \in {"RESERVED", "DISPATCHED", "IN_DOUBT"}) ~> (state \in {"COMMITTED", "CLOSED"})
SafetyNoCreditWithoutPublish == credited => (recvApplied /\ published)
=============================================================================
