"""Report only routes bound to an enrolled local adapter."""

from importlib.util import find_spec
from .security_domains import workspace, assetops, reporting, workcell

PROFILES = {
    "workspace-local": workspace,
    "assetops-local": assetops,
    "reporting-local": reporting,
    "workcell-sim": workcell,
}


def inventory(profile):
    domain = PROFILES[profile]
    available = domain != workcell or find_spec("mujoco") is not None
    return dict(
        profile=profile,
        available=available,
        executor="disposable-fixture",
        tool=domain.TOOL,
        target=domain.TARGET,
        external_dispatch=False,
        capabilities=dict(
            prevent=available, observe=available, reconcile=available, verify=available
        ),
        routes=dict(
            mcp="requires_host_binding",
            a2a="requires_host_binding",
            hook="observation",
            shell="disabled",
        ),
    )
