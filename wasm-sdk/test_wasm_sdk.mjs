import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { loadAetherisWasm } from "./index.mjs";
import { createWebXRTeleopShield } from "./teleop_shield.mjs";

const DEFAULT_WASM_PATH = fileURLToPath(
  new URL("../rust/aetheris-gate/target/wasm32-unknown-unknown/release/aetheris_gate.wasm", import.meta.url),
);
const WASM_PATH = process.env.AETHERIS_WASM_PATH || DEFAULT_WASM_PATH;
const WASM_MISSING_SKIP =
  process.env.AETHERIS_REQUIRE_WASM === "1" || fs.existsSync(WASM_PATH)
    ? false
    : "wasm32 artifact not built; run cargo build --target wasm32-unknown-unknown --release --lib --manifest-path rust/aetheris-gate/Cargo.toml (set AETHERIS_REQUIRE_WASM=1 to fail)";

describe("@aetheris/gate-wasm SDK", { skip: WASM_MISSING_SKIP }, () => {
  it("loadAetherisWasm evaluates pretool vetoes and scrubs secrets", async () => {
    const gate = await loadAetherisWasm();

    const veto = gate.evalPretool(
      { tool_name: "write_file", tool_input: { file_path: ".env", content: "SECRET=1" } },
      "claude",
      "dev",
    );
    assert.equal(veto.decision, "deny");
    assert.equal(veto.reason_code, "layer0_protected_path_veto");

    const allow = gate.evalPretool(
      { tool_name: "read_file", tool_input: { file_path: "README.md" } },
      "claude",
      "dev",
    );
    assert.equal(allow.decision, "allow");

    const scrubbed = gate.scrub("token=ghp_1234567890abcdefghijklmnopqrstuvwxyz1234");
    assert.equal(scrubbed.secrets_found, true);
    assert.ok(!scrubbed.redacted_text.includes("ghp_1234567890"));
  });

  it("evalDomainEnvelope enforces TOCTOU hash and CBF constraints", async () => {
    const gate = await loadAetherisWasm();

    const toctou = gate.evalDomainEnvelope({
      domain: "robotics",
      expected_hash: "abc123",
      actual_hash: "def456",
    });
    assert.equal(toctou.domain, "robotics");
    assert.equal(toctou.allowed, false);
    assert.equal(toctou.action, "escalate");
    assert.equal(toctou.reason, "toctou_state_mismatch");

    const safe = gate.evalDomainEnvelope({
      domain: "robotics",
      expected_hash: "abc123",
      actual_hash: "abc123",
      u_nominal: [0.2, 0.1, 0.0],
      A: [[1, 0, 0]],
      b: [-1.0],
      u_min: [-1.0, -1.0, -1.0],
      u_max: [1.0, 1.0, 1.0],
    });
    assert.equal(safe.domain, "robotics");
    assert.equal(safe.allowed, true);
  });

  it("TeleopShield clamps velocity and triggers watchdog damping stop on stale packets", async () => {
    const gate = await loadAetherisWasm();
    const shield = createWebXRTeleopShield(gate, {
      maxSpeed: 0.8,
      ttlMs: 40.0,
      rampMs: 80.0,
    });

    const fresh = shield.step([0.2, 0.1, 0.0], { ageMs: 0.0 });
    assert.equal(fresh.verified_safe, true);
    assert.equal(fresh.authority_scale, 1.0);
    assert.equal(fresh.u_filtered.length, 3);

    const stale = shield.step([0.5, 0.5, 0.0], { ageMs: 200.0 });
    assert.equal(stale.status, "watchdog_damping_stop");
    assert.equal(stale.verified_safe, false);
    assert.equal(stale.authority_scale, 0.0);
    assert.deepEqual(stale.u_filtered, [0.0, 0.0, 0.0]);

    const degradedLink = shield.step([0.6, 0.0, 0.0], { ageMs: 0.0, packetLossPct: 2.5, jitterMs: 20.0 });
    assert.equal(degradedLink.verified_safe, true);
    assert.equal(degradedLink.link_scale, 0.5);
    assert.equal(degradedLink.authority_scale, 0.5);

    const droppedLink = shield.step([0.6, 0.0, 0.0], { ageMs: 0.0, packetLossPct: 6.0 });
    assert.equal(droppedLink.status, "link_quality_damping_stop");
    assert.equal(droppedLink.verified_safe, false);
    assert.equal(droppedLink.authority_scale, 0.0);
    assert.equal(droppedLink.link_scale, 0.0);
    assert.deepEqual(shield.stats(), { packetsSeen: 4, dampedCount: 2 });
  });

  it("evalPretoolWithBundle enforces signed .apir overrides and fails closed on tamper", async () => {
    const gate = await loadAetherisWasm();
    const body = {
      ir: { version: 1 },
      overrides: {
        allowed_domains: [],
        blocked_commands: ["terraform destroy"],
        protected_paths: ["secrets/prod.key"],
      },
      schema: "aetheris-policy-bundle/v1",
      vaccines: [{ match_cmd_token: "kubectl delete ns prod", vaccine_id: "v1" }],
    };
    const canon = JSON.stringify(body);
    const sha = crypto.createHash("sha256").update(canon).digest("hex");
    const bundle = { ...body, bundle_sha256: sha, public_key_hex: null, signature_hex: null };

    const blockedPath = gate.evalPretoolWithBundle(
      { tool_name: "Write", tool_input: { file_path: "secrets/prod.key", content: "x" } },
      bundle,
    );
    assert.equal(blockedPath.decision, "deny");
    assert.equal(blockedPath.reason_code, "apir_override_protected_path");

    const blockedVac = gate.evalPretoolWithBundle(
      { tool_name: "Bash", tool_input: { command: "kubectl delete ns prod" } },
      bundle,
    );
    assert.equal(blockedVac.decision, "deny");
    assert.equal(blockedVac.reason_code, "apir_vaccine_blocked");

    const tampered = { ...bundle, vaccines: [] };
    const badRes = gate.evalPretoolWithBundle(
      { tool_name: "Read", tool_input: { file_path: "README.md" } },
      tampered,
    );
    assert.equal(badRes.decision, "deny");
    assert.equal(badRes.reason_code, "apir_bundle_sha256_mismatch");
  });
});
