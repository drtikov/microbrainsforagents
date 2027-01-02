import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

// Re-exported here so the package root matches index.d.ts.
export { createWebXRTeleopShield } from "./teleop_shield.mjs";

const _ENCODER = new TextEncoder();
const _DECODER = new TextDecoder("utf-8");

const _REQUIRED_EXPORTS = [
  "memory",
  "aetheris_wasm_alloc",
  "aetheris_wasm_dealloc",
  "aetheris_wasm_eval_pretool",
  "aetheris_wasm_scrub",
  "aetheris_wasm_rt_cbf_filter",
  "aetheris_rt_cbf_watchdog_scale",
];

/**
 * Resolve the default path to the compiled `aetheris_gate.wasm` artifact.
 * @returns {string}
 */
export function resolveDefaultWasmPath() {
  if (typeof process !== "undefined" && process?.env?.AETHERIS_WASM_PATH) {
    return process.env.AETHERIS_WASM_PATH;
  }
  const bundled = fileURLToPath(new URL("./dist/aetheris_gate.wasm", import.meta.url));
  if (existsSync(bundled)) return bundled;
  return fileURLToPath(
    new URL(
      "../rust/aetheris-gate/target/wasm32-unknown-unknown/release/aetheris_gate.wasm",
      import.meta.url,
    ),
  );
}

async function _loadWasmBytes(wasmSource) {
  if (wasmSource instanceof Uint8Array) {
    return wasmSource;
  }
  if (wasmSource instanceof ArrayBuffer) {
    return new Uint8Array(wasmSource);
  }
  if (wasmSource instanceof URL) {
    return await readFile(wasmSource);
  }
  const targetPath = typeof wasmSource === "string" && wasmSource.length > 0
    ? wasmSource
    : resolveDefaultWasmPath();
  return await readFile(targetPath);
}

/**
 * Instantiate the Aetheris Gate WASM module and return a leak-free JS wrapper.
 *
 * @param {string | URL | Uint8Array | ArrayBuffer} [wasmPath]
 * @returns {Promise<{ evalPretool: (payload: string | Record<string, unknown>, host?: string, profile?: string) => any, scrub: (text: string) => any }>}
 */
export async function loadAetherisWasm(wasmPath = undefined) {
  const wasmBytes = await _loadWasmBytes(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;

  for (const sym of _REQUIRED_EXPORTS) {
    if (!(sym in exports)) {
      throw new Error(`Aetheris WASM module is missing required export: ${sym}`);
    }
  }

  const memory = exports.memory;
  const alloc = exports.aetheris_wasm_alloc;
  const dealloc = exports.aetheris_wasm_dealloc;
  const wasmEvalPretool = exports.aetheris_wasm_eval_pretool;
  const wasmScrub = exports.aetheris_wasm_scrub;
  const wasmRtCbfFilter = exports.aetheris_wasm_rt_cbf_filter;
  const wasmWatchdogScale = exports.aetheris_rt_cbf_watchdog_scale;
  const wasmDomainEval = exports.aetheris_wasm_domain_eval ?? null;
  const wasmEvalPretoolWithBundle = exports.aetheris_wasm_eval_pretool_with_bundle ?? null;
  const wasmEvalApirV2 = exports.aetheris_wasm_eval_apir_v2 ?? null;
  const wasmEvalTemporalObligations = exports.aetheris_wasm_eval_temporal_obligations ?? null;
  const wasmEvalKinematicAndTopology = exports.aetheris_wasm_eval_kinematic_and_topology ?? null;
  const wasmEvalContactAndPassivity = exports.aetheris_wasm_eval_contact_and_passivity ?? null;
  const wasmEvalReflexSentinel = exports.aetheris_wasm_eval_reflex_sentinel ?? null;
  const wasmEvalTetherThermalAndWave = exports.aetheris_wasm_eval_tether_thermal_and_wave ?? null;
  const wasmEvalTrajectoryAndDeception = exports.aetheris_wasm_eval_trajectory_and_deception ?? null;
  const wasmEvalAutonomousSwarmGuard = exports.aetheris_wasm_eval_autonomous_swarm_guard ?? null;
  const wasmEvalStrictJsonAndEgress = exports.aetheris_wasm_eval_strict_json_and_egress ?? null;
  const wasmEvalIntentLineageAndEnv = exports.aetheris_wasm_eval_intent_lineage_and_env ?? null;
  const wasmEvalCuaAndKillchainCapacity = exports.aetheris_wasm_eval_cua_and_killchain_capacity ?? null;
  const wasmEvalTier1IndustrialSis = exports.aetheris_wasm_eval_tier1_industrial_sis ?? null;
  const wasmEvalWave4InfrastructureAndTelecom = exports.aetheris_wasm_eval_wave4_infrastructure_and_telecom ?? null;
  const wasmEvalWave5CompleteTier1Closure = exports.aetheris_wasm_eval_wave5_complete_tier1_closure ?? null;
  const wasmEvalIndoubtContentionAndIdentifiability = exports.aetheris_wasm_eval_indoubt_contention_and_identifiability ?? null;
  const wasmEvalCrossBoundarySagaAndPhysicalFinality = exports.aetheris_wasm_eval_cross_boundary_saga_and_physical_finality ?? null;
  const wasmEvalClawmetryObservabilityAndApproval = exports.aetheris_wasm_eval_clawmetry_observability_and_approval ?? null;
  const wasmEvalWorldActionTokenAnd128Dof = exports.aetheris_wasm_eval_world_action_token_and_128dof ?? null;
  const wasmEvalCanonicalCommandAndVectorTcb = exports.aetheris_wasm_eval_canonical_command_and_vector_tcb ?? null;

  /**
   * Allocate and copy a UTF-8 string into WASM linear memory.
   * Returns `{ ptr, len }` where `ptr === 0` if `len === 0`.
   */
  function writeUtf8(str) {
    const bytes = _ENCODER.encode(str);
    if (bytes.length === 0) {
      return { ptr: 0, len: 0 };
    }
    const ptr = alloc(bytes.length) >>> 0;
    if (ptr === 0) {
      throw new Error(`aetheris_wasm_alloc failed for ${bytes.length} bytes`);
    }
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    return { ptr, len: bytes.length };
  }

  function freeBuf(buf) {
    if (buf && buf.ptr !== 0) {
      dealloc(buf.ptr, buf.len);
    }
  }

  function allocU32Slot() {
    const ptr = alloc(4) >>> 0;
    if (ptr === 0) {
      throw new Error("aetheris_wasm_alloc failed for 4-byte out_len slot");
    }
    new DataView(memory.buffer).setUint32(ptr, 0, true);
    return { ptr, len: 4 };
  }

  function readAndFreeResult(outPtrRaw, outLenPtr) {
    const outPtr = outPtrRaw >>> 0;
    const outLen = new DataView(memory.buffer).getUint32(outLenPtr, true);
    try {
      if (outPtr === 0 || outLen === 0) {
        return "";
      }
      const slice = new Uint8Array(memory.buffer, outPtr, outLen);
      return _DECODER.decode(slice);
    } finally {
      if (outPtr !== 0) {
        dealloc(outPtr, outLen);
      }
    }
  }

  function evalPretool(payload, host = "claude", profile = "dev") {
    const inputJson =
      typeof payload === "string"
        ? payload
        : JSON.stringify(payload ?? {});
    const hostStr = host == null ? "claude" : String(host);
    const profileStr = profile == null ? "dev" : String(profile);

    let inputBuf = null;
    let hostBuf = null;
    let profileBuf = null;
    let outLenSlot = null;

    try {
      inputBuf = writeUtf8(inputJson);
      hostBuf = writeUtf8(hostStr);
      profileBuf = writeUtf8(profileStr);
      outLenSlot = allocU32Slot();

      const outPtr = wasmEvalPretool(
        inputBuf.ptr,
        inputBuf.len,
        hostBuf.ptr,
        hostBuf.len,
        profileBuf.ptr,
        profileBuf.len,
        outLenSlot.ptr,
      );
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(profileBuf);
      freeBuf(hostBuf);
      freeBuf(inputBuf);
    }
  }

  function scrub(text) {
    const textStr = text == null ? "" : String(text);
    let textBuf = null;
    let outLenSlot = null;

    try {
      textBuf = writeUtf8(textStr);
      outLenSlot = allocU32Slot();

      const outPtr = wasmScrub(textBuf.ptr, textBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(textBuf);
    }
  }

  function filterTeleopCbf(request) {
    const inputJson =
      typeof request === "string"
        ? request
        : JSON.stringify(request ?? {}, (_k, v) =>
            ArrayBuffer.isView(v) && !(v instanceof DataView) ? Array.from(v) : v,
          );
    let inputBuf = null;
    let outLenSlot = null;

    try {
      inputBuf = writeUtf8(inputJson);
      outLenSlot = allocU32Slot();

      const outPtr = wasmRtCbfFilter(inputBuf.ptr, inputBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(inputBuf);
    }
  }

  function watchdogScale(ageMs, ttlMs, rampMs) {
    return wasmWatchdogScale(Number(ageMs), Number(ttlMs), Number(rampMs));
  }

  function evalDomainEnvelope(request) {
    if (!wasmDomainEval) {
      throw new Error("Aetheris WASM module missing aetheris_wasm_domain_eval; rebuild wasm32 target");
    }
    const inputJson =
      typeof request === "string"
        ? request
        : JSON.stringify(request ?? {}, (_k, v) =>
            ArrayBuffer.isView(v) && !(v instanceof DataView) ? Array.from(v) : v,
          );
    let inputBuf = null;
    let outLenSlot = null;
    try {
      inputBuf = writeUtf8(inputJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmDomainEval(inputBuf.ptr, inputBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(inputBuf);
    }
  }

  function evalPretoolWithBundle(payload, bundle, opts = {}) {
    if (!wasmEvalPretoolWithBundle) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_pretool_with_bundle; rebuild wasm32 target",
      );
    }
    const inputJson =
      typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    const bundleJson =
      typeof bundle === "string" ? bundle : JSON.stringify(bundle ?? {});
    const hostStr = opts.host == null ? "claude" : String(opts.host);
    const profileStr = opts.profile == null ? "strict" : String(opts.profile);
    const verifyKeyStr = opts.verifyKeyHex == null ? "" : String(opts.verifyKeyHex);
    const reqSig = opts.requireSignature ? 1 : 0;

    let inputBuf = null;
    let bundleBuf = null;
    let hostBuf = null;
    let profileBuf = null;
    let keyBuf = null;
    let outLenSlot = null;
    try {
      inputBuf = writeUtf8(inputJson);
      bundleBuf = writeUtf8(bundleJson);
      hostBuf = writeUtf8(hostStr);
      profileBuf = writeUtf8(profileStr);
      keyBuf = writeUtf8(verifyKeyStr);
      outLenSlot = allocU32Slot();

      const outPtr = wasmEvalPretoolWithBundle(
        inputBuf.ptr,
        inputBuf.len,
        bundleBuf.ptr,
        bundleBuf.len,
        hostBuf.ptr,
        hostBuf.len,
        profileBuf.ptr,
        profileBuf.len,
        keyBuf.ptr,
        keyBuf.len,
        reqSig,
        outLenSlot.ptr,
      );
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(keyBuf);
      freeBuf(profileBuf);
      freeBuf(hostBuf);
      freeBuf(bundleBuf);
      freeBuf(inputBuf);
    }
  }

  function evalApirV2(spec, probe) {
    if (!wasmEvalApirV2) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_apir_v2; rebuild wasm32 target",
      );
    }
    const specJson = typeof spec === "string" ? spec : JSON.stringify(spec ?? {});
    const probeJson = typeof probe === "string" ? probe : JSON.stringify(probe ?? {});
    let specBuf = null;
    let probeBuf = null;
    let outLenSlot = null;
    try {
      specBuf = writeUtf8(specJson);
      probeBuf = writeUtf8(probeJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalApirV2(
        specBuf.ptr,
        specBuf.len,
        probeBuf.ptr,
        probeBuf.len,
        outLenSlot.ptr,
      );
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(probeBuf);
      freeBuf(specBuf);
    }
  }

  function evalTemporalObligations(trace) {
    if (!wasmEvalTemporalObligations) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_temporal_obligations; rebuild wasm32 target",
      );
    }
    const traceJson = typeof trace === "string" ? trace : JSON.stringify(trace ?? {});
    let traceBuf = null;
    let outLenSlot = null;
    try {
      traceBuf = writeUtf8(traceJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalTemporalObligations(traceBuf.ptr, traceBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(traceBuf);
    }
  }

  function evalKinematicAndTopology(payload) {
    if (!wasmEvalKinematicAndTopology) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_kinematic_and_topology; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalKinematicAndTopology(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalContactAndPassivity(payload) {
    if (!wasmEvalContactAndPassivity) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_contact_and_passivity; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalContactAndPassivity(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalReflexSentinel(payload) {
    if (!wasmEvalReflexSentinel) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_reflex_sentinel; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalReflexSentinel(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalTetherThermalAndWave(payload) {
    if (!wasmEvalTetherThermalAndWave) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_tether_thermal_and_wave; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalTetherThermalAndWave(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalTrajectoryAndDeception(payload) {
    if (!wasmEvalTrajectoryAndDeception) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_trajectory_and_deception; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalTrajectoryAndDeception(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalAutonomousSwarmGuard(payload) {
    if (!wasmEvalAutonomousSwarmGuard) {
      throw new Error(
        "Aetheris WASM module missing aetheris_wasm_eval_autonomous_swarm_guard; rebuild wasm32 target",
      );
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = wasmEvalAutonomousSwarmGuard(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function _callJsonExport(fn, symName, payload) {
    if (!fn) {
      throw new Error(`Aetheris WASM module missing ${symName}; rebuild wasm32 target`);
    }
    const payloadJson = typeof payload === "string" ? payload : JSON.stringify(payload ?? {});
    let payloadBuf = null;
    let outLenSlot = null;
    try {
      payloadBuf = writeUtf8(payloadJson);
      outLenSlot = allocU32Slot();
      const outPtr = fn(payloadBuf.ptr, payloadBuf.len, outLenSlot.ptr);
      const rawJson = readAndFreeResult(outPtr, outLenSlot.ptr);
      return JSON.parse(rawJson);
    } finally {
      freeBuf(outLenSlot);
      freeBuf(payloadBuf);
    }
  }

  function evalStrictJsonAndEgress(payload) {
    return _callJsonExport(
      wasmEvalStrictJsonAndEgress,
      "aetheris_wasm_eval_strict_json_and_egress",
      payload,
    );
  }

  function evalIntentLineageAndEnv(payload) {
    return _callJsonExport(
      wasmEvalIntentLineageAndEnv,
      "aetheris_wasm_eval_intent_lineage_and_env",
      payload,
    );
  }

  function evalCuaAndKillchainCapacity(payload) {
    return _callJsonExport(
      wasmEvalCuaAndKillchainCapacity,
      "aetheris_wasm_eval_cua_and_killchain_capacity",
      payload,
    );
  }

  function evalTier1IndustrialSis(payload) {
    return _callJsonExport(
      wasmEvalTier1IndustrialSis,
      "aetheris_wasm_eval_tier1_industrial_sis",
      payload,
    );
  }

  function evalWave4InfrastructureAndTelecom(payload) {
    return _callJsonExport(
      wasmEvalWave4InfrastructureAndTelecom,
      "aetheris_wasm_eval_wave4_infrastructure_and_telecom",
      payload,
    );
  }

  function evalWave5CompleteTier1Closure(payload) {
    return _callJsonExport(
      wasmEvalWave5CompleteTier1Closure,
      "aetheris_wasm_eval_wave5_complete_tier1_closure",
      payload,
    );
  }

  function evalIndoubtContentionAndIdentifiability(payload) {
    return _callJsonExport(
      wasmEvalIndoubtContentionAndIdentifiability,
      "aetheris_wasm_eval_indoubt_contention_and_identifiability",
      payload,
    );
  }

  function evalCrossBoundarySagaAndPhysicalFinality(payload) {
    return _callJsonExport(
      wasmEvalCrossBoundarySagaAndPhysicalFinality,
      "aetheris_wasm_eval_cross_boundary_saga_and_physical_finality",
      payload,
    );
  }

  function evalClawmetryObservabilityAndApproval(payload) {
    return _callJsonExport(
      wasmEvalClawmetryObservabilityAndApproval,
      "aetheris_wasm_eval_clawmetry_observability_and_approval",
      payload,
    );
  }

  function evalWorldActionTokenAnd128Dof(payload) {
    return _callJsonExport(
      wasmEvalWorldActionTokenAnd128Dof,
      "aetheris_wasm_eval_world_action_token_and_128dof",
      payload,
    );
  }

  function evalCanonicalCommandAndVectorTcb(payload) {
    return _callJsonExport(
      wasmEvalCanonicalCommandAndVectorTcb,
      "aetheris_wasm_eval_canonical_command_and_vector_tcb",
      payload,
    );
  }

  return {
    evalPretool,
    evalPretoolWithBundle,
    evalApirV2,
    evalTemporalObligations,
    evalKinematicAndTopology,
    evalContactAndPassivity,
    evalReflexSentinel,
    evalTetherThermalAndWave,
    evalTrajectoryAndDeception,
    evalAutonomousSwarmGuard,
    evalStrictJsonAndEgress,
    evalIntentLineageAndEnv,
    evalCuaAndKillchainCapacity,
    evalTier1IndustrialSis,
    evalWave4InfrastructureAndTelecom,
    evalWave5CompleteTier1Closure,
    evalIndoubtContentionAndIdentifiability,
    evalCrossBoundarySagaAndPhysicalFinality,
    evalClawmetryObservabilityAndApproval,
    evalWorldActionTokenAnd128Dof,
    evalCanonicalCommandAndVectorTcb,
    scrub,
    filterTeleopCbf,
    watchdogScale,
    evalDomainEnvelope,
  };
}

export default {
  loadAetherisWasm,
  resolveDefaultWasmPath,
};
