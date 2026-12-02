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

  function step(uNominal, { ageMs = 0.0, qDot = null, kd = 2.0 } = {}) {
    packetsSeen += 1;
    const scale = wasmGate.watchdogScale(ageMs, ttlMs, rampMs);
    if (scale <= 0.0) {
      dampedCount += 1;
      return {
        status: "watchdog_damping_stop",
        verified_safe: false,
        authority_scale: 0.0,
        u_filtered: uNominal.map(() => 0.0),
      };
    }

    const scaledNominal = uNominal.map((v) => Number(v) * scale);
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
    return {
      ...res,
      authority_scale: scale,
    };
  }

  return {
    step,
    stats: () => ({ packetsSeen, dampedCount }),
  };
}

export default { createWebXRTeleopShield };
