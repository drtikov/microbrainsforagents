---------------------- MODULE DelegationAttenuation ----------------------
\* Abstract model of the attenuation verifier in core/agent_identity.py.
\* A chain of hops is accepted only if each hop is no wider than its parent:
\* scope subset, expiry non-increasing, use budget non-increasing ("inf" is
\* the unbounded root budget).
EXTENDS Naturals, FiniteSets, Sequences, TLC

Resources == {"a", "b", "c"}
Scopes == SUBSET Resources
Expiries == 0..2
UseTokens == 0..2  \* 0 encodes "unbounded"

LeqUses(a, b) == b = 0 \/ (a # 0 /\ a <= b)

Hops == [scope: Scopes, expiry: Expiries, uses: UseTokens]

Root == [scope |-> Resources, expiry |-> 2, uses |-> 0]

MaxLen == 3

VARIABLE chain

HopsAt(i) == IF i = 1 THEN Root ELSE chain[i - 1]

\* Accumulator-style verifier (mirrors the runtime implementation).
RECURSIVE Check(_, _)
Check(i, prev) ==
    IF i > Len(chain) THEN TRUE
    ELSE LET cur == chain[i] IN
         /\ cur.scope \subseteq prev.scope
         /\ cur.expiry <= prev.expiry
         /\ LeqUses(cur.uses, prev.uses)
         /\ Check(i + 1, cur)

Verify == Check(1, Root)

Init == chain = <<>>

Next ==
    \/ /\ Len(chain) < MaxLen
       /\ \E h \in Hops : chain' = Append(chain, h)
    \/ /\ Len(chain) = MaxLen
       /\ UNCHANGED chain

Spec == Init /\ [][Next]_chain

\* --- Invariants: consequences of adjacent checks -----------------------------

Inv_ScopeContained ==
    Verify => \A i \in 1..Len(chain) : chain[i].scope \subseteq Root.scope

Inv_ExpiryBounded ==
    Verify => \A i \in 1..Len(chain) : chain[i].expiry <= Root.expiry

Inv_UsesBounded ==
    Verify => \A i \in 1..Len(chain) : LeqUses(chain[i].uses, Root.uses)

\* Acceptance implies pairwise monotonicity against the immediate parent.
Inv_PairwiseMonotone ==
    Verify =>
        \A i \in 1..Len(chain) :
            /\ chain[i].scope \subseteq HopsAt(i).scope
            /\ chain[i].expiry <= HopsAt(i).expiry
            /\ LeqUses(chain[i].uses, HopsAt(i).uses)

============================================================================
