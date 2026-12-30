"""DSH Microbrain Client - HTTP client for DSH worker to call microbrain HTTP server."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import urllib.request

log = logging.getLogger("dsh_microbrain_client")


@dataclass
class MicrobrainConfig:
    endpoint: str = "http://127.0.0.1:8080"
    timeout_s: float = 30.0
    enabled: bool = True
    fallback_to_cpu: bool = True


@dataclass
class IntentResult:
    intent: str
    confidence: float
    alternatives: List[Dict[str, Any]]


@dataclass
class ValidationIssue:
    severity: str
    message: str
    line: Optional[int] = None
    column: Optional[int] = None
    rule: Optional[str] = None


@dataclass
class ValidationResult:
    success: bool
    issues: List[Dict[str, Any]]
    metrics: Dict[str, Any]


@dataclass
class PrefilterResult:
    candidate_id: str
    score: float
    passed: bool
    reason: str


@dataclass
class PrefilterResponse:
    results: List[Dict[str, Any]]
    filtered_count: int
    total_count: int
    status: str = "ok"
    error: Optional[str] = None


def lint_python(code: str, check_syntax: bool, check_types: bool, strict_mode: bool) -> ValidationResult:
    """Shared AST checks for the HTTP service and offline worker."""
    import ast

    metrics = {"lines": len(code.splitlines()), "chars": len(code)}
    issues = []
    if not (check_syntax or check_types):
        return ValidationResult(False, [dict(severity="error", rule="no_checks", message="No checks enabled")], metrics)
    try:
        tree = ast.parse(code)
        if check_syntax:
            # Also check context-sensitive syntax (e.g. return outside a function).
            compile(tree, "<candidate>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        issues.append(dict(severity="error", message=f"Syntax error: {exc.msg}",
                           line=exc.lineno, column=exc.offset, rule="syntax"))
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        issues.append(dict(severity="error", message=f"Parse error: {type(exc).__name__}", rule="syntax"))
    else:
        if check_types:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is None:
                    issues.append(dict(severity="error" if strict_mode else "warning",
                                       message=f"Function '{node.name}' missing return type annotation",
                                       line=node.lineno, rule="type_hints"))
                elif isinstance(node, ast.ExceptHandler) and node.type is None:
                    issues.append(dict(severity="warning", message="Bare 'except:' clause - consider specifying exception type",
                                       line=node.lineno, rule="bare_except"))
    return ValidationResult(not any(i["severity"] == "error" for i in issues), issues, metrics)


def score_candidates(candidates: List[Dict[str, Any]], max_results: int, threshold: float) -> PrefilterResponse:
    from ..core.ast_inspector import analyze_code_diff

    if (type(max_results) is not int or not 1 <= max_results <= 50
            or not 0 <= threshold <= 1 or len(candidates) > 200
            or any(not isinstance(c, dict) for c in candidates)):
        return PrefilterResponse([], 0, len(candidates), status="error", error="Invalid batch")

    results = []
    try:
        for i, cand in enumerate(candidates):
            code = cand.get("code")
            cand_id = str(cand.get("id", f"cand_{i}"))
            if not isinstance(code, str) or not code.strip():
                results.append(dict(candidate_id=cand_id, score=0.0, passed=False, reason="missing_code"))
                continue
            diff_res = analyze_code_diff("candidate.py", code)

            if not diff_res.get("syntax_valid", False) or diff_res.get("security_clean") is not True:
                score = 0.05
                passed = False
                findings = diff_res.get("findings") or ["prefilter_rejected"]
                reason = ",".join(findings) if diff_res.get("syntax_valid") else "syntax_error"
            else:
                ast_nodes = set(diff_res.get("ast_nodes") or [])
                hazards = diff_res.get("interface_hazards") or []
                complexity = int(diff_res.get("cyclomatic_complexity") or 0)
                score = 0.50
                if "ast_node_function_def" in ast_nodes or "ast_node_class_def" in ast_nodes:
                    score += 0.25
                elif "ast_node_import" in ast_nodes or "ast_node_import_from" in ast_nodes:
                    score += 0.10
                if "ast_node_assert_stmt" in ast_nodes or re.search(r"(?m)^\s*def\s+test_", code):
                    score += 0.15
                if "ast_node_try_except" in ast_nodes:
                    score += 0.05
                if complexity > 25:
                    score -= 0.10
                if hazards:
                    score -= 0.20 * min(2, len(hazards))
                score = round(max(0.05, min(0.99, score)), 4)
                passed = score >= threshold
                reason = "syntax_and_security_ok" if not hazards else f"interface_hazards:{','.join(hazards[:2])}"

            results.append(dict(
                candidate_id=cand_id,
                score=score,
                passed=passed,
                reason=reason,
            ))

        results.sort(key=lambda r: (r["passed"], r["score"]), reverse=True)
        limited = results[:max_results]
        filtered = sum(1 for r in limited if r["passed"])
        return PrefilterResponse(
            results=limited,
            filtered_count=filtered,
            total_count=len(candidates),
        )
    except Exception as e:
        log.warning(f"Prefilter failed: {e}")
        results = []
        for i, cand in enumerate(candidates[:max_results]):
            results.append(dict(
                candidate_id=str(cand.get("id", f"cand_{i}")),
                score=0.0,
                passed=False,
                reason=f"prefilter_error_uncertain:{type(e).__name__}",
            ))
        return PrefilterResponse(
            results=results,
            filtered_count=0,
            total_count=len(candidates),
            status="error",
            error=type(e).__name__,
        )


class DSHMicrobrainClient:
    """HTTP client for DSH worker to call microbrain HTTP server."""
    
    def __init__(self, config: Optional[MicrobrainConfig] = None):
        self.config = config or get_microbrain_config()

    def _request(self, method: str, path: str, body: Optional[Dict] = None) -> Dict[str, Any]:
        """Make HTTP request to microbrain server."""
        from ..core.mcp_security import safe_urlopen, validate_outbound_http_url

        url = f"{self.config.endpoint.rstrip('/')}{path}"
        url_ok, url_res = validate_outbound_http_url(url)
        if not url_ok:
            raise ValueError(f"Unsafe Microbrain endpoint URL ({url_res})")
        url = url_res
        headers = {"Content-Type": "application/json"}
        token = os.environ.get("AETHERIS_SERVER_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
        
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method=method,
        )
        
        try:
            with safe_urlopen(req, timeout=self.config.timeout_s) as resp:
                response_data = resp.read().decode("utf-8")
                return json.loads(response_data)
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else str(e)
            raise RuntimeError(f"Microbrain HTTP {e.code}: {error_body}") from e
        except Exception as e:
            raise RuntimeError(f"Microbrain request failed: {type(e).__name__}: {e}") from e
    
    def health_check(self) -> Dict[str, Any]:
        """Check microbrain server health."""
        return self._request("GET", "/health")
    
    def classify_intent(self, text: str, top_k: int = 3) -> IntentResult:
        """Classify the intent of a text (task classification for DSH)."""
        if not self.config.enabled:
            # Fallback classification (uncalibrated keyword heuristic)
            intent = self._simple_classify(text)
            return IntentResult(intent=intent, confidence=0.0, alternatives=[])
        
        try:
            result = self._request("POST", "/microbrain/intent", {
                "text": text,
                "top_k": top_k,
            })
            return IntentResult(
                intent=result.get("intent", "general"),
                confidence=result.get("confidence", 0.0),
                alternatives=result.get("alternatives", []),
            )
        except Exception as e:
            if not self.config.fallback_to_cpu:
                raise
            log.warning(f"Intent classification failed: {e}, using fallback")
            intent = self._simple_classify(text)
            return IntentResult(intent=intent, confidence=0.0, alternatives=[])
    
    def _simple_classify(self, text: str) -> str:
        """Simple keyword-based intent classification fallback."""
        text_lower = text.lower()
        if any(k in text_lower for k in ["code", "implement", "function", "class", "def ", "import"]):
            return "code_gen"
        elif any(k in text_lower for k in ["research", "paper", "arxiv", "study", "analyze"]):
            return "research"
        elif any(k in text_lower for k in ["debug", "fix", "error", "bug", "fail"]):
            return "debug"
        elif any(k in text_lower for k in ["refactor", "improve", "optimize", "clean"]):
            return "refactor"
        elif any(k in text_lower for k in ["test", "pytest", "unit test", "assert"]):
            return "test"
        return "general"
    
    def validate_code(self, code: str, check_syntax: bool = True, check_types: bool = True, strict_mode: bool = False) -> ValidationResult:
        """Validate Python code (syntax + optional type checking)."""
        if not self.config.enabled:
            return lint_python(code, check_syntax, check_types, strict_mode)

        try:
            result = self._request("POST", "/microbrain/lint", {
                "code": code,
                "check_syntax": check_syntax,
                "check_types": check_types,
                "strict_mode": strict_mode,
            })
            return ValidationResult(
                success=result.get("success") is True,
                issues=result.get("issues", []),
                metrics=result.get("metrics", {}),
            )
        except Exception as e:
            if not self.config.fallback_to_cpu:
                return ValidationResult(False, [dict(severity="error", rule="unavailable", message=type(e).__name__)], {})
            log.warning("Code validation failed, using local checks: %s", type(e).__name__)
            return lint_python(code, check_syntax, check_types, strict_mode)

    def prefilter_candidates(self, candidates: List[Dict[str, Any]], max_results: int = 10, threshold: float = 0.5) -> PrefilterResponse:
        """Batch prefilter evolution candidates using HTTP AST/structural prefilter endpoint (or local AST fallback)."""
        if not self.config.enabled:
            return self._fallback_prefilter(candidates, max_results, threshold, status="fallback_disabled")
        
        try:
            result = self._request("POST", "/microbrain/prefilter", {
                "candidates": candidates,
                "max_results": max_results,
                "threshold": threshold,
            })
            return PrefilterResponse(
                results=result.get("results", []),
                filtered_count=result.get("filtered_count", 0),
                total_count=result.get("total_count", 0),
                status=result.get("status", "ok"),
                error=result.get("error"),
            )
        except Exception as e:
            if not self.config.fallback_to_cpu:
                return PrefilterResponse([], 0, len(candidates), status="error", error=type(e).__name__)
            log.warning("Prefilter failed, using local checks: %s", type(e).__name__)
            return self._fallback_prefilter(
                candidates,
                max_results,
                threshold,
                status="fallback_on_http_error",
                error=f"{type(e).__name__}: {e}",
            )
    
    def _fallback_prefilter(
        self,
        candidates: List[Dict[str, Any]],
        max_results: int,
        threshold: float,
        status: str = "fallback_local",
        error: Optional[str] = None,
    ) -> PrefilterResponse:
        """Fail-closed local Python AST + structural heuristic fallback when HTTP prefilter is unavailable."""
        response = score_candidates(candidates, max_results, threshold)
        if response.status == "ok":
            response.status = status
            response.error = error
            for result in response.results:
                result["reason"] = "fallback_" + result["reason"]
        return response

    def list_brains(self) -> Dict[str, Any]:
        """List available microbrains."""
        try:
            return self._request("GET", "/microbrain/brains")
        except Exception as e:
            log.warning(f"List brains failed: {e}")
            return {"available": {}, "loaded": [], "accelerator_ready": False}
    
    def load_brain(self, brain_name: str) -> Dict[str, Any]:
        """Load a specific brain into cache."""
        return self._request("POST", f"/microbrain/load/{brain_name}")


# --- Convenience functions for DSH integration ---

def create_microbrain_client(config: Optional[MicrobrainConfig] = None) -> DSHMicrobrainClient:
    """Create microbrain client from explicit or environment configuration."""
    return DSHMicrobrainClient(config=config or get_microbrain_config())


def get_microbrain_config() -> MicrobrainConfig:
    """Get microbrain configuration from environment."""
    return MicrobrainConfig(
        endpoint=os.environ.get("MICROBRAIN_ENDPOINT", "http://127.0.0.1:8080"),
        timeout_s=float(os.environ.get("MICROBRAIN_TIMEOUT_S", "30")),
        enabled=os.environ.get("MICROBRAIN_ENABLED", "1") == "1",
        fallback_to_cpu=os.environ.get("MICROBRAIN_FALLBACK_CPU", "1") == "1",
    )


# --- Integration helpers for DSH worker ---

class DSHMicrobrainIntegration:
    """High-level integration helper for DSH worker."""
    
    def __init__(self, client: Optional[DSHMicrobrainClient] = None):
        self.client = client or create_microbrain_client()
    
    def preflight_validate(self, code: str, kind: str = "code") -> Dict[str, Any]:
        """Run preflight validation on code before sending to Nemotron."""
        result = self.client.validate_code(code, check_syntax=True, check_types=True)
        return {
            "passed": result.success,
            "issues": result.issues,
            "metrics": result.metrics,
        }
    
    def classify_task_intent(self, goal: str) -> Dict[str, Any]:
        """Classify the intent of a DSH goal."""
        result = self.client.classify_intent(goal)
        return {
            "intent": result.intent,
            "confidence": result.confidence,
            "alternatives": result.alternatives,
        }
    
    def prefilter_evolution_candidates_detailed(
        self,
        candidates: List[Dict[str, Any]],
        threshold: float = 0.5,
    ) -> PrefilterResponse:
        """Filter evolution candidates and return full PrefilterResponse including status/error."""
        return self.client.prefilter_candidates(candidates, threshold=threshold)

    def prefilter_evolution_candidates(self, candidates: List[Dict[str, Any]], threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Filter evolution candidates using AST/structural prefilter; fails closed on server errors."""
        response = self.prefilter_evolution_candidates_detailed(candidates, threshold=threshold)
        if getattr(response, "status", "ok") == "error":
            log.warning("Evolution prefilter reported error status=%s error=%s", response.status, response.error)
            return []
        return [cand for cand in response.results if cand.get("passed") is True]
    
    def is_available(self) -> bool:
        """Check if microbrain server is available."""
        try:
            health = self.client.health_check()
            return health.get("status") == "healthy" and health.get("accelerator_ready", False)
        except Exception:
            return False
    
    def health_check(self) -> Dict[str, Any]:
        """Get health status of microbrain server."""
        try:
            return self.client.health_check()
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


# --- Integration functions for DSH worker ---

def create_microbrain_integration() -> DSHMicrobrainIntegration:
    """Create microbrain integration with config from environment."""
    config = get_microbrain_config()
    client = DSHMicrobrainClient(config)
    return DSHMicrobrainIntegration(client)


def patch_dsh_worker_for_microbrains():
    """
    Returns a patch function that can be applied to DSH worker's _process_one method
    to add microbrain preflight validation and prefiltering.
    """
    def patch_process_one(original_process_one):
        def patched_process_one(task_path):
            # Read task envelope
            import json
            from evolution.dsh_paths import FAILED_DIR
            
            try:
                envelope = json.loads(task_path.read_text(encoding="utf-8"))
            except Exception:
                # Let original handle corrupt envelopes
                return original_process_one(task_path)
            
            prompt = str(envelope.get("prompt", ""))
            kind = str(envelope.get("kind", "text"))
            
            # 1. Preflight validation for code tasks
            if kind == "code" and prompt:
                integration = create_microbrain_integration()
                if integration.is_available():
                    validation = integration.preflight_validate(prompt)
                    if not validation["passed"]:
                        # Park task as failed due to validation failure
                        from evolution.dsh_paths import FAILED_DIR
                        from evolution.dsh_worker import _write_envelope
                        failed = {
                            **envelope,
                            "completed_at": time.time(),
                            "worker": "dsh-nvidia-nemotron",
                            "transport": "nvidia_nemotron",
                            "success": False,
                            "response": "",
                            "elapsed_s": 0.0,
                            "error": f"Microbrain preflight validation failed: {validation['issues']}",
                        }
                        FAILED_DIR.mkdir(parents=True, exist_ok=True)
                        _write_envelope(FAILED_DIR / task_path.name, failed)
                        task_path.unlink(missing_ok=True)
                        log.info(f"Task {envelope.get('id')} rejected by microbrain preflight")
                        return
            
            # Continue with original processing
            return original_process_one(task_path)
        
        return patched_process_one
    
    return patch_process_one


# Export main integration functions
__all__ = [
    "MicrobrainConfig",
    "DSHMicrobrainClient",
    "DSHMicrobrainIntegration",
    "IntentResult",
    "ValidationResult",
    "ValidationIssue",
    "PrefilterResult",
    "PrefilterResponse",
    "ValidationResult",
    "ValidationIssue",
    "PrefilterResult",
    "PrefilterResponse",
    "create_microbrain_integration",
    "get_microbrain_config",
    "patch_dsh_worker_for_microbrains",
]
