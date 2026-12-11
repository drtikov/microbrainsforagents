---------------------------- MODULE SafetyArbiter ----------------------------
\* Abstract model of aetheris_microbrains/core/safety_arbiter.py
\* Guards report a decision, whether they are late, and whether they are hard.
\* A late permissive (allow, soft) guard is ignored; everything else is honored.
\* With nothing honored the arbiter falls back to "escalate".
EXTENDS Naturals, FiniteSets, TLC

Verdicts == [decision: {"allow", "escalate", "deny"}, late: BOOLEAN, hard: BOOLEAN]
GuardSet == 1..3

Rank(d) ==
    CASE d = "allow"    -> 1
      [] d = "escalate" -> 2
      [] d = "deny"     -> 3

Honored(g) == ~g.late \/ g.hard \/ g.decision \in {"deny", "escalate"}

HonoredSet(guards) == { i \in GuardSet : Honored(guards[i]) }

Decision(guards) ==
    LET H == HonoredSet(guards)
    IN IF H = {}
       THEN "escalate"
       ELSE CHOOSE d \in {"allow", "escalate", "deny"} :
                /\ \E i \in H : guards[i].decision = d
                /\ \A i \in H : Rank(guards[i].decision) <= Rank(d)

VARIABLES guards, decision

Init ==
    /\ guards \in [GuardSet -> Verdicts]
    /\ decision = Decision(guards)

Next == UNCHANGED <<guards, decision>>

Spec == Init /\ [][Next]_<<guards, decision>>

\* --- Invariants -------------------------------------------------------------

\* The final decision is never more permissive than any honored guard.
Inv_Dominates ==
    \A i \in HonoredSet(guards) : Rank(guards[i].decision) <= Rank(decision)

\* Any honored deny wins.
Inv_DenyDominates ==
    (\E i \in GuardSet : Honored(guards[i]) /\ guards[i].decision = "deny") => decision = "deny"

\* With no honored guard the fallback is escalate (never allow).
Inv_Fallback ==
    HonoredSet(guards) = {} => decision = "escalate"

\* "allow" is only reported when every honored guard also allowed.
Inv_AllowRequiresUnanimity ==
    decision = "allow" => \A i \in HonoredSet(guards) : guards[i].decision = "allow"

================================================================================
