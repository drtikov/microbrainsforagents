"""Inspect CPU router weights and evaluate or apply constrained edits."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

schema = {
    "name": "wsp_tensor_surgeon",
    "description": "Inspect and edit the local NumPy router, or evaluate proposed changes in memory.",
    "parameters": {"type": "object", "properties": {
        "action": {
            "type": "string",
            "enum": ["inspect_spectrum", "damp_attractor", "apply_column_subtraction", "graft_knowledge", "regularize_spectrum", "list_lenses", "audit_safety", "probe_patch", "diagnose_trace"],
            "description": "Action to perform on model parameter matrices."
        },
        "layer_name": {
            "type": "string",
            "description": "Target weight matrix layer ('W1' or 'W2'). Defaults to 'W1'.",
            "default": "W1"
        },
        "key_concept": {
            "type": "string",
            "description": "Key concept or prompt representation to bind via ROME grafting."
        },
        "target_response": {
            "type": "string",
            "description": "Target response or tool association to graft into weights."
        },
        "attractor_vector": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Target attractor direction vector to excise (for column subtraction or dampening). Optional."
        },
        "candidate_delta": {
            "type": "array", "items": {"type": "array", "items": {"type": "number"}},
            "description": "Complete replacement delta for the selected layer in probe_patch."
        },
        "features": {
            "type": "array", "items": {"type": "array", "items": {"type": "number"}},
            "description": "Sequence of router input vectors for diagnose_trace."
        },
        "beta": {
            "type": "number",
            "description": "Subtractive projection factor for Astra column subtraction (default 0.35).",
            "default": 0.35
        },
        "n_columns": {
            "type": "integer",
            "description": "Number of most aligned columns to surgically modify (default 16).",
            "default": 16
        }
    }, "required": ["action"]}
}


def run(
    action: str = "inspect_spectrum",
    layer_name: str = "W1",
    attractor_vector: Optional[List[float]] = None,
    beta: float = 0.35,
    n_columns: int = 16,
    **kwargs: Any
) -> Dict[str, Any]:
    """Run a local router operation and distinguish failed checks from completed edits."""
    if layer_name not in ("W1", "W2") or action not in schema["parameters"]["properties"]["action"]["enum"]:
        return {"success": False, "error": "Unsupported layer or action"}
    try:
        from ..evolution.wsp_engine import WSPEngine
        return _execute(WSPEngine(), action, layer_name, attractor_vector, beta, n_columns, kwargs)
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _execute(engine, action, layer_name, attractor_vector, beta, n_columns, kwargs):
    router = engine.router
    if action == "probe_patch":
        from ..evolution.wsp_ab_probe import InMemoryABProbe

        delta = np.asarray(kwargs["candidate_delta"], dtype=np.float32)
        base = getattr(router, layer_name + "_base")
        if delta.shape != base.shape:
            raise ValueError("Candidate dimensions must match the selected layer")
        engine.verify_spectral_invariants(base + delta, base, layer_name)
        probe = InMemoryABProbe(router)
        result = probe.evaluate_candidate_patch(
            delta if layer_name == "W1" else router.delta_W1,
            delta if layer_name == "W2" else router.delta_W2,
        )
        return dict(success=True, action=action, result=result, input_source="synthetic")

    if action == "diagnose_trace":
        from ..evolution.wsp_epistemic_oracle import EpistemicOracle
        from ..evolution.wsp_sandbox_tracer import AstraSandboxTracer

        features = np.asarray(kwargs["features"], dtype=np.float32)
        if (features.ndim != 2 or features.shape[1] != router.d_in
                or len(features) < 6 or not np.isfinite(features).all()):
            raise ValueError("Provide at least six finite router inputs with the expected width")
        tracer = AstraSandboxTracer(d_hidden=router.d_hidden)
        for hidden in np.maximum(0, features[-10:] @ router.W1_effective + router.b1_effective):
            tracer.record_activation(hidden)
        diagnosis = tracer.diagnose_attractor()
        diagnosis["v_attractor"] = diagnosis["v_attractor"].tolist()
        oracle = EpistemicOracle(d_in=router.d_in)
        return dict(success=True, action=action, diagnosis=diagnosis,
                    last_input_novelty=oracle.compute_uncertainty(features[-1]))

    if action == "inspect_spectrum":
        profile = engine.inspect_spectrum(layer_name=layer_name)
        return {
            "success": True,
            "action": "inspect_spectrum",
            "profile": profile
        }

    elif action == "damp_attractor":
        result = engine.damp_dominant_eigenvalue(layer_name=layer_name, damping_factor=0.6, svd_surgeon_compensation=True)
        return {
            "success": True,
            "action": "damp_attractor",
            "result": result
        }

    elif action == "graft_knowledge":
        key, val = kwargs["key_concept"], kwargs["target_response"]
        result = engine.graft_rome_knowledge(key, val, layer_target=layer_name)
        return {
            "success": True,
            "action": "graft_knowledge",
            "result": result
        }

    elif action == "regularize_spectrum":
        result = engine.regularize_spectrum(layer_name=layer_name, max_condition=50.0)
        return {
            "success": True,
            "action": "regularize_spectrum",
            "result": result
        }

    elif action == "apply_column_subtraction":
        if attractor_vector is None:
            weights = getattr(router, layer_name + "_effective")
            _, _, vt = np.linalg.svd(weights, full_matrices=False)
            v = vt[0]
            source = "dominant_right_singular_vector"
        else:
            v = np.asarray(attractor_vector, dtype=np.float32)
            source = "provided"

        result = engine.apply_astra_column_subtraction(
            v_attractor=v,
            layer_name=layer_name,
            n_columns=n_columns,
            beta=beta
        )
        return {
            "success": True,
            "action": "apply_column_subtraction",
            "direction_source": source,
            "result": result
        }

    elif action == "list_lenses":
        lenses = engine.lens_manager.list_lenses()
        return dict(success=True, action=action, lenses=lenses, count=len(lenses))

    elif action == "audit_safety":
        top_s1, top_s2 = (float(np.linalg.norm(w, ord=2)) for w in (router.W1_effective, router.W2_effective))
        safe = top_s1 <= 2.0 and top_s2 <= 2.0
        for layer in ("W1", "W2"):
            try:
                engine.verify_spectral_invariants(
                    getattr(router, layer + "_effective"), getattr(router, layer + "_base"), layer
                )
            except ValueError:
                safe = False
        return {
            "success": True,
            "action": "audit_safety",
            "safe": safe,
            "spectral_norm_w1": float(top_s1),
            "spectral_norm_w2": float(top_s2),
            "spectral_bound": 2.0
        }

    return {
        "success": False,
        "error": f"Unknown action: {action}"
    }
