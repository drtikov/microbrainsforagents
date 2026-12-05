/**
 * Client-side 90-120 Hz WebXR / browser teleoperation shield backed by `aetheris_gate.wasm`.
 *
 * Clamps operator controller twists against workspace/speed polytopes and scales
 * down command authority on WebRTC packet jitter via `watchdogScale`.
 */

export function createWebXRTeleopShield(wasmGate, options = {}) {
  const {
    maxSpeed = 0.8,
    ttlMs = 40.0,
    rampMs = 80.0,
    maxPacketLossPct = 5.0,
    maxJitterMs = 80.0,
    A = [
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
    ],
    b = [-maxSpeed, -maxSpeed, -maxSpeed, -maxSpeed],
    uMin = [-maxSpeed, -maxSpeed, -maxSpeed],
    uMax = [maxSpeed, maxSpeed, maxSpeed],
  } = options;

  let packetsSeen = 0;
  let dampedCount = 0;

  function _linkScale(packetLossPct, jitterMs) {
    const loss = Number(packetLossPct);
    const jitter = Number(jitterMs);
    if (!Number.isFinite(loss) || !Number.isFinite(jitter) || loss < 0.0 || jitter < 0.0) {
      return 0.0;
    }
    const lossScale = maxPacketLossPct > 0.0 ? Math.max(0.0, Math.min(1.0, 1.0 - loss / maxPacketLossPct)) : (loss === 0.0 ? 1.0 : 0.0);
    const jitterScale = maxJitterMs > 0.0 ? Math.max(0.0, Math.min(1.0, 1.0 - jitter / maxJitterMs)) : (jitter === 0.0 ? 1.0 : 0.0);
    return Math.min(lossScale, jitterScale);
  }

  function step(uNominal, { ageMs = 0.0, qDot = null, kd = 2.0, packetLossPct = 0.0, jitterMs = 0.0 } = {}) {
    packetsSeen += 1;
    const scale = wasmGate.watchdogScale(ageMs, ttlMs, rampMs);
    const linkScale = _linkScale(packetLossPct, jitterMs);
    const authorityScale = scale * linkScale;
    if (authorityScale <= 0.0) {
      dampedCount += 1;
      const zeroed = uNominal.map(() => 0.0);
      return {
        status: scale <= 0.0 ? "watchdog_damping_stop" : "link_quality_damping_stop",
        verified_safe: false,
        authority_scale: 0.0,
        link_scale: linkScale,
        u_filtered: zeroed,
        haptic_force: zeroed,
        haptic_intensity: 1.0,
        barrier_proximity: 1.0,
      };
    }

    const scaledNominal = uNominal.map((v) => Number(v) * authorityScale);
    const req = {
      u_nominal: scaledNominal,
      A,
      b,
      u_min: uMin,
      u_max: uMax,
      kd,
    };
    if (qDot) {
      req.q_dot = qDot;
    }
    const res = wasmGate.filterTeleopCbf(req);
    const uFilt = Array.isArray(res.u_filtered) ? res.u_filtered : scaledNominal;
    const hapticForce = uFilt.map((v, idx) => Number(v) - Number(scaledNominal[idx] ?? 0));
    const pushMag = Math.hypot(...hapticForce);
    const slack = Number.isFinite(res.min_barrier_slack) ? res.min_barrier_slack : 0.0;
    const barrierProximity = slack <= 0.0 ? 1.0 : Math.exp(-slack / Math.max(1e-3, maxSpeed));
    const hapticIntensity = Math.min(1.0, Math.max(barrierProximity, pushMag / Math.max(1e-6, maxSpeed)));
    return {
      ...res,
      authority_scale: authorityScale,
      link_scale: linkScale,
      haptic_force: hapticForce,
      haptic_intensity: hapticIntensity,
      barrier_proximity: barrierProximity,
    };
  }

  return {
    step,
    stats: () => ({ packetsSeen, dampedCount }),
  };
}

export default { createWebXRTeleopShield };
