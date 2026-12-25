"""Exact Chemical Stoichiometry, Redox Charge & Wegscheider Thermodynamic Cycle Verifier (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``), exact
``Fraction`` atomic/charge conservation and ``Decimal`` thermodynamic checks:
  1. :func:`parse_chemical_species`: Recursive-descent parser supporting elements,
     nested ``(...)`` / ``[...]`` groups, hydrates (``*`` or ``.``), free
     electrons (``e-``), and formal ionic charges (``^3+``, ``^2-``, ``+``, ``-``).
  2. :class:`StoichiometricBalanceVerifier`: Verifies reaction mass & ionic
     charge conservation (``A * nu == 0``) and solves unique minimal integer
     coefficients via exact Gauss-Jordan ``Fraction`` RREF.
  3. :class:`ThermodynamicCycleVerifier`: Verifies Gibbs-Helmholtz
     (``dG = dH - T*dS``), Faraday-Nernst (``dG = -n*F*E``), and Wegscheider
     detailed-balance loop closure (``sum c_r dG_r == 0``).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]
FARADAY_C_PER_MOL = Decimal("96485.33212")

_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")


def _dec(val: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _frac(val: NumericLike, *, label: str = "coefficient") -> Fraction:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return Fraction(str(val))
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Fraction(str(val))
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _merge_counts(dst: Dict[str, int], src: Mapping[str, int], mult: int = 1) -> None:
    for k, v in src.items():
        nv = dst.get(k, 0) + v * mult
        if nv == 0:
            dst.pop(k, None)
        else:
            dst[k] = nv


def _parse_group(s: str, pos: int) -> Tuple[Dict[str, int], int]:
    counts: Dict[str, int] = {}
    n = len(s)
    while pos < n:
        ch = s[pos]
        if ch in (")", "]"):
            break
        if ch in ("(", "["):
            closing = ")" if ch == "(" else "]"
            sub, pos = _parse_group(s, pos + 1)
            if pos >= n or s[pos] != closing:
                raise ValueError(f"unmatched bracket in chemical formula: {s!r}")
            pos += 1
            num_start = pos
            while pos < n and s[pos].isdigit():
                pos += 1
            mult = int(s[num_start:pos]) if pos > num_start else 1
            if mult <= 0:
                raise ValueError("group multiplier must be positive")
            _merge_counts(counts, sub, mult)
        elif ch.isupper():
            sym_end = pos + 1
            if sym_end < n and s[sym_end].islower():
                sym_end += 1
            elem = s[pos:sym_end]
            if not _ELEMENT_RE.match(elem):
                raise ValueError(f"invalid element symbol {elem!r} in {s!r}")
            pos = sym_end
            num_start = pos
            while pos < n and s[pos].isdigit():
                pos += 1
            mult = int(s[num_start:pos]) if pos > num_start else 1
            if mult <= 0:
                raise ValueError("element count must be positive")
            counts[elem] = counts.get(elem, 0) + mult
        else:
            raise ValueError(f"unexpected character {ch!r} in chemical formula {s!r}")
    return counts, pos


def parse_chemical_species(formula: str) -> Dict[str, int]:
    """Parse a chemical species string into atomic counts plus ``__charge__``."""
    raw = str(formula or "").strip()
    if not raw:
        raise ValueError("chemical formula must be non-empty")
    if raw in ("e-", "e^-", "e1-"):
        return {"__charge__": -1}

    # Extract trailing formal ionic charge (e.g., ^3+, ^2-, +, -)
    charge = 0
    body = raw
    m_caret = re.search(r"\^(\d*)([+-])$", body)
    if m_caret:
        mag = int(m_caret.group(1)) if m_caret.group(1) else 1
        sign = 1 if m_caret.group(2) == "+" else -1
        charge = sign * mag
        body = body[: m_caret.start()]
    elif body.endswith(("+", "-")) and not body.endswith(("(+)", "(-)")):
        # Trailing bare + or - without caret (e.g. H+, OH-, Cl-, SO42-)
        m_bare = re.search(r"([+-])$", body)
        if m_bare:
            sign = 1 if m_bare.group(1) == "+" else -1
            body = body[:-1]
            # Only strip digit as charge magnitude if species ends in )<digit> or explicit non-compound suffix? Keep conservative: require ^ for multi-charge or parse single +-
            charge = sign

    if not body:
        if charge != 0:
            return {"__charge__": charge}
        raise ValueError(f"empty formula body: {formula!r}")

    total: Dict[str, int] = {}
    parts = re.split(r"[*·.]", body)
    for part in parts:
        p = part.strip()
        if not p:
            raise ValueError(f"empty hydrate fragment in {formula!r}")
        num_end = 0
        while num_end < len(p) and p[num_end].isdigit():
            num_end += 1
        prefix_mult = int(p[:num_end]) if num_end > 0 else 1
        sub_body = p[num_end:]
        if prefix_mult <= 0 or not sub_body:
            raise ValueError(f"invalid hydrate fragment {part!r} in {formula!r}")
        parsed, end_pos = _parse_group(sub_body, 0)
        if end_pos != len(sub_body) or not parsed:
            raise ValueError(f"malformed chemical fragment {part!r} in {formula!r}")
        _merge_counts(total, parsed, prefix_mult)

    if charge != 0:
        total["__charge__"] = charge
    return total


def _rref_fraction(matrix: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    mat = [list(r) for r in matrix]
    pivot_cols: List[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = None
        for i in range(r, rows):
            if mat[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(rows):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(cols)]
        pivot_cols.append(c)
        r += 1
    return mat, pivot_cols


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 0


class StoichiometricBalanceVerifier:
    """Exact ``Fraction`` element & ionic charge conservation verifier and balancer."""

    @staticmethod
    def verify_reaction(
        reactants: Mapping[str, NumericLike],
        products: Mapping[str, NumericLike],
    ) -> Dict[str, Any]:
        """Verify ``sum_react coeff * species == sum_prod coeff * species`` exactly."""
        if not reactants or not products:
            raise ValueError("reactants and products must both be non-empty mappings")

        lhs: Dict[str, Fraction] = {}
        rhs: Dict[str, Fraction] = {}
        for side_name, side_map, acc in (("reactants", reactants, lhs), ("products", products, rhs)):
            for sp, raw_coeff in side_map.items():
                coeff = _frac(raw_coeff, label=f"{side_name}[{sp!r}]")
                if coeff <= 0:
                    raise ValueError(f"{side_name}[{sp!r}] coefficient must be strictly positive")
                parsed = parse_chemical_species(sp)
                for key, cnt in parsed.items():
                    acc[key] = acc.get(key, Fraction(0)) + coeff * cnt

        all_keys = sorted(set(lhs.keys()) | set(rhs.keys()))
        atom_imbalances: Dict[str, str] = {}
        charge_imbalance: Fraction = lhs.get("__charge__", Fraction(0)) - rhs.get("__charge__", Fraction(0))
        for k in all_keys:
            if k == "__charge__":
                continue
            diff = lhs.get(k, Fraction(0)) - rhs.get(k, Fraction(0))
            if diff != 0:
                atom_imbalances[k] = str(diff)

        if atom_imbalances:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "ATOM_IMBALANCE",
                "reason": "stoichiometric_atom_imbalance",
                "atom_imbalances": atom_imbalances,
                "charge_imbalance": str(charge_imbalance),
            }
        if charge_imbalance != 0:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "CHARGE_IMBALANCE",
                "reason": "redox_charge_conservation_violated",
                "atom_imbalances": {},
                "charge_imbalance": str(charge_imbalance),
            }
        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "STOICHIOMETRY_BALANCED",
            "reason": "mass_and_charge_conserved_exactly",
            "atom_imbalances": {},
            "charge_imbalance": "0",
        }

    @staticmethod
    def balance_nullspace(
        reactant_formulas: Sequence[str],
        product_formulas: Sequence[str],
    ) -> Dict[str, Any]:
        """Compute exact minimal positive integer coefficients via ``Fraction`` RREF."""
        r_list = [str(x).strip() for x in reactant_formulas if str(x).strip()]
        p_list = [str(x).strip() for x in product_formulas if str(x).strip()]
        if not r_list or not p_list:
            raise ValueError("reactant_formulas and product_formulas must be non-empty")

        species = r_list + p_list
        parsed_list = [parse_chemical_species(sp) for sp in species]
        rows_keys = sorted({k for d in parsed_list for k in d.keys()})
        n_cols = len(species)
        mat: List[List[Fraction]] = []
        for k in rows_keys:
            row: List[Fraction] = []
            for j, d in enumerate(parsed_list):
                sign = 1 if j < len(r_list) else -1
                row.append(Fraction(sign * d.get(k, 0), 1))
            mat.append(row)

        rref, pivot_cols = _rref_fraction(mat)
        free_cols = [c for c in range(n_cols) if c not in pivot_cols]
        if not free_cols:
            return {
                "ok": False,
                "status": "INFEASIBLE_STOICHIOMETRY",
                "reason": "no_nonzero_stoichiometric_balance",
                "nullspace_dim": 0,
            }
        if len(free_cols) > 1:
            return {
                "ok": False,
                "status": "MULTI_PATHWAY_UNDERDETERMINED",
                "reason": "multiple_independent_stoichiometric_pathways",
                "nullspace_dim": len(free_cols),
            }

        fc = free_cols[0]
        vec: List[Fraction] = [Fraction(0)] * n_cols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = -rref[row_idx][fc]

        if any(v == 0 for v in vec):
            return {
                "ok": False,
                "status": "INFEASIBLE_STOICHIOMETRY",
                "reason": "zero_coefficient_species_in_balance",
                "nullspace_dim": 1,
            }
        if all(v < 0 for v in vec):
            vec = [-v for v in vec]
        if any(v < 0 for v in vec):
            return {
                "ok": False,
                "status": "INFEASIBLE_STOICHIOMETRY",
                "reason": "negative_stoichiometric_coefficient_required",
                "nullspace_dim": 1,
            }

        denom_lcm = 1
        for v in vec:
            denom_lcm = _lcm(denom_lcm, v.denominator)
        ints = [int(v * denom_lcm) for v in vec]
        g = 0
        for x in ints:
            g = math.gcd(g, abs(x))
        if g > 1:
            ints = [x // g for x in ints]

        return {
            "ok": True,
            "status": "UNIQUE_BALANCE_FOUND",
            "reason": "minimal_integer_stoichiometry_found",
            "nullspace_dim": 1,
            "reactants": dict(zip(r_list, ints[: len(r_list)])),
            "products": dict(zip(p_list, ints[len(r_list) :])),
        }


class ThermodynamicCycleVerifier:
    """Checks Gibbs-Helmholtz, Faraday-Nernst, and Wegscheider detailed-balance loop closure."""

    @staticmethod
    def verify_gibbs_and_wegscheider(
        *,
        reactions: Sequence[Mapping[str, Any]],
        closed_cycles: Sequence[Mapping[str, NumericLike]] = (),
        temperature_k: NumericLike = "298.15",
        energy_tol_j_mol: NumericLike = "100.0",
        cycle_tol_j_mol: NumericLike = "50.0",
    ) -> Dict[str, Any]:
        t_k = _dec(temperature_k, label="temperature_k")
        e_tol = _dec(energy_tol_j_mol, label="energy_tol_j_mol")
        c_tol = _dec(cycle_tol_j_mol, label="cycle_tol_j_mol")
        if t_k <= Decimal("0") or e_tol < Decimal("0") or c_tol < Decimal("0"):
            raise ValueError("temperature_k must be > 0 and tolerances must be >= 0")

        dg_by_id: Dict[str, Decimal] = {}
        for idx, rxn in enumerate(reactions):
            rid = str(rxn.get("reaction_id") or f"r_{idx}").strip()
            dg = _dec(rxn["delta_g_j_mol"], label=f"{rid}.delta_g_j_mol") if "delta_g_j_mol" in rxn else None
            if dg is not None:
                dg_by_id[rid] = dg

            if dg is not None and "delta_h_j_mol" in rxn and "delta_s_j_mol_k" in rxn:
                dh = _dec(rxn["delta_h_j_mol"], label=f"{rid}.delta_h_j_mol")
                ds = _dec(rxn["delta_s_j_mol_k"], label=f"{rid}.delta_s_j_mol_k")
                expected_dg = dh - t_k * ds
                if abs(dg - expected_dg) > e_tol:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "status": "GIBBS_HELMHOLTZ_MISMATCH",
                        "reason": "gibbs_helmholtz_inconsistency",
                        "reaction_id": rid,
                        "delta_g_j_mol": str(dg),
                        "expected_delta_g_j_mol": str(expected_dg),
                    }

            if dg is not None and "cell_potential_v" in rxn and "electrons_n" in rxn:
                e_v = _dec(rxn["cell_potential_v"], label=f"{rid}.cell_potential_v")
                n_e = _dec(rxn["electrons_n"], label=f"{rid}.electrons_n")
                if n_e <= Decimal("0"):
                    raise ValueError(f"{rid}.electrons_n must be > 0")
                expected_nernst = -n_e * FARADAY_C_PER_MOL * e_v
                if abs(dg - expected_nernst) > e_tol:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "status": "NERNST_FARADAY_MISMATCH",
                        "reason": "nernst_faraday_energy_inconsistency",
                        "reaction_id": rid,
                        "delta_g_j_mol": str(dg),
                        "expected_delta_g_j_mol": str(expected_nernst.quantize(Decimal("0.01"))),
                    }

            if rxn.get("claimed_spontaneous_forward") is True and dg is not None:
                q_val = rxn.get("reaction_quotient_q")
                if q_val is not None:
                    q_f = float(_dec(q_val, label=f"{rid}.reaction_quotient_q"))
                    if q_f <= 0.0:
                        raise ValueError(f"{rid}.reaction_quotient_q must be > 0")
                    dg_eff = dg + Decimal(str(8.314462618 * float(t_k) * math.log(q_f)))
                else:
                    dg_eff = dg
                if dg_eff >= Decimal("0"):
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "status": "NON_SPONTANEOUS_FORWARD_CLAIM",
                        "reason": "thermodynamically_unfavorable_forward_reaction",
                        "reaction_id": rid,
                        "effective_delta_g_j_mol": str(dg_eff.quantize(Decimal("0.01"))),
                    }

        for c_idx, cycle in enumerate(closed_cycles):
            loop_sum = Decimal("0")
            for rid, raw_coeff in cycle.items():
                if rid not in dg_by_id:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "reason": f"unknown_reaction_in_cycle:{rid}",
                    }
                loop_sum += _dec(raw_coeff, label=f"cycle[{c_idx}][{rid}]") * dg_by_id[rid]
            if abs(loop_sum) > c_tol:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "WEGSCHEIDER_CYCLE_VIOLATION",
                    "reason": "wegscheider_thermodynamic_cycle_violation",
                    "cycle_index": c_idx,
                    "loop_delta_g_sum_j_mol": str(loop_sum.quantize(Decimal("0.01"))),
                    "cycle_tol_j_mol": str(c_tol),
                }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "THERMODYNAMICS_CONSISTENT",
            "reason": "gibbs_nernst_and_wegscheider_verified",
            "reactions_checked": len(reactions),
            "cycles_checked": len(closed_cycles),
        }


__all__ = [
    "FARADAY_C_PER_MOL",
    "StoichiometricBalanceVerifier",
    "ThermodynamicCycleVerifier",
    "parse_chemical_species",
]
