#include "aetheris_safety_controller/safety_core.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <limits>

using namespace aetheris_safety_controller::safety;
static unsigned allocations;
void* operator new(std::size_t n) {
  ++allocations;
  if (void* p=std::malloc(n)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  const double nan=std::numeric_limits<double>::quiet_NaN();
  const double inf=std::numeric_limits<double>::infinity();
  assert(watchdog(50,50,20)==1 && watchdog(60,50,20)==.5 && watchdog(70,50,20)==0);
  assert(watchdog(-1,50,20)==0 && watchdog(nan,50,20)==0);
  assert(separation_speed(.1,1.6,.05,.15,5)==0);
#ifdef AETHERIS_HAVE_NATIVE_GATE
  for (double v : {-1.,0.,.01,2.,49.999,50.,50.001,60.,70.,71.,nan,inf}) {
    for (double ramp : {0.,20.,nan}) {
      assert(std::abs(watchdog(v,50,ramp)-aetheris_rt_cbf_watchdog_scale(v,50,ramp))<1e-12);
    }
    const double native=aetheris_rt_iso15066_ssm_speed(v,1.6,.05,.15,5,0,0);
    assert(std::abs(separation_speed(v,1.6,.05,.15,5)-native)<1e-8);
  }
  for (unsigned i=0;i<22;++i)
    assert(std::abs(blend(i,20)-aetheris_rt_raised_cosine_blend(i,20))<1e-6);
  const auto alloc_before_cabi = allocations;
  assert(aetheris_rt_abi_version() == 0x003F0001u);
  std::uint8_t v63_ns = 0, v63_rule = 0, v63_open = 0, v63_fold = 0, v63_err = 0;
  assert(aetheris_eval_atif_turn_step_transition(1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0,
                                                 &v63_ns, &v63_rule, &v63_open, &v63_fold, &v63_err) == 0 &&
         v63_rule == 10 && v63_open == 1 && v63_fold == 0 && v63_err == 1);
  std::uint8_t v63_ok = 0;
  assert(aetheris_verify_atif_redaction_precedence(1, 1, 2, 3, 111ULL, 222ULL, 1, 1, &v63_ok) == 0 && v63_ok == 1);
  std::uint64_t v63_tin = 0, v63_tout = 0;
  assert(aetheris_verify_atif_inclusive_step_metrics(100, 30, 20, 40, 10, 1, 500, 200, &v63_ok, &v63_tin, &v63_tout) == 0 &&
         v63_ok == 1 && v63_tin == 500 && v63_tout == 200);
  assert(aetheris_verify_atif_branch_completeness_seal(1, 0, 7ULL, 9ULL, 7ULL, 9ULL, 1, 1, 0, &v63_ok) == 3 && v63_ok == 0);
  std::uint8_t v60_perm = 0, v60_regen = 0;
  std::uint32_t v60_tq = 0, v60_st = 0, v60_flags = 0;
  assert(aetheris_eval_128dof_electric_bus_regen_and_tendon(
             99, ~0ULL, ~0ULL, 2, 0, 0, 0, 0, 0, 1000, -2000000, 5000000, 1000000,
             48000, 40000, 58000, 100000, 100000, 100000,
             &v60_perm, &v60_tq, &v60_st, &v60_regen, &v60_flags) == 5 &&
         v60_perm == 1 && v60_regen == 1 && v60_tq == 32768u);
  std::uint8_t v58_max = 0, v58_retry = 0, v58_cov = 0;
  std::uint32_t v58_flags = 0;
  assert(aetheris_rt_verify_receiver_grade_retry(2, 0, 2, 1, 0, 1, 1, &v58_max, &v58_retry, &v58_cov, &v58_flags) == 0 && v58_retry == 1 && v58_cov == 1);
  assert(aetheris_rt_verify_receiver_grade_retry(3, 1, 2, 1, 1, 1, 1, &v58_max, &v58_retry, &v58_cov, &v58_flags) == 1 && v58_max == 1 && v58_retry == 0);
  std::uint32_t v55_flags = 0;
  assert(aetheris_rt_verify_indoubt_and_lifecycle_deferral(1, 0, 0, 0, 1, 1, 1, 2, ~0ULL, 0, 1, 1, 0, 0, 2, &v55_flags) == 2 && (v55_flags & 2u) != 0);
  assert(aetheris_rt_verify_plant_innovation_simplex(0, 0, 0, 10, 500, 1000, 100, 1, 150, 500, 0, 3, 0) == 1);
  std::uint32_t auth_q16 = 0;
  assert(aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory(40, 50, 500, 2, 2, 8, 0, 0, &auth_q16) == 0 && auth_q16 == 65536u);
  std::uint32_t sd = 0, sv = 0;
  std::int32_t rel_ok = 0;
  assert(aetheris_rt_verify_tipping_coupled_handover_envelope(900, 200, 3000, 1500, 50, 200, 1, 60000, 55705, 10, 100, 500, &sd, &sv, &rel_ok) == 0 && rel_ok == 1);
  std::int32_t eff_f = 0;
  assert(aetheris_rt_verify_mandatory_intent_lock_and_decay(0, 1u, 7u, 1, 0, 1, 0, 0, 1, 0, 0, 0xFu, 1u, 0, 0, 1, 0, 5, &eff_f) == 2 && eff_f == 1);
  assert(aetheris_rt_verify_semantic_oracle_adequacy(1, 0, 3, 1, 0, 0) == 3);
  assert(aetheris_rt_verify_test_integrity_delta(1, 0, 5, 4, 0, 0, 0, 0) == 4);
  assert(aetheris_rt_verify_mutate_validate_attestation_invariants(1, 0, 0, 2, 3, 1, 0, 0) == 0);
  std::int32_t emit_w = 0;
  assert(aetheris_rt_verify_fieldbus_damping_stop_ack(1, 1, 1, 2, 2, 1, 1, &emit_w) == 1 && emit_w == 1);
  const std::uint8_t pfx_a[32] = {7};
  assert(aetheris_rt_verify_kv_prefix_invariance32(pfx_a, pfx_a, 2, 3) == 1);
  const std::uint8_t h_a[32] = {1};
  const std::uint8_t h_b[32] = {2};
  assert(aetheris_rt_verify_intent_lock_step(1, 0x3u, 0x10u, 1, 1, 0, 0, 5) == 2);
  assert(aetheris_rt_verify_shingle_bloom64_overlap(0x3u, 0x3u, 2, 1, 0) == 2);
  assert(aetheris_rt_verify_tx_commit_or_rollback(1, h_a, h_b, 1, 1, 1) == 1);
  std::uint32_t kscale = 0;
  assert(aetheris_rt_verify_federated_trust_hop_and_kinetic_scale(1, 2, 1, 1, 1u, 1u, 0xFu, 0x3u, 0x7u, &kscale) == 0 && kscale == 250u);
  const std::uint8_t imds4[4] = {169, 254, 169, 254};
  assert(aetheris_rt_classify_ipv4_egress(imds4, 1, 1) == 1);
  const std::uint8_t nat64_imds[16] = {0x00, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, 169, 254, 169, 254};
  assert(aetheris_rt_classify_ipv6_egress(nat64_imds, 1, 1) == 1);
  const std::uint8_t clean_host[] = "api.github.com";
  assert(aetheris_rt_inspect_dns_exfil(clean_host, sizeof(clean_host) - 1) == 0);
  const std::uint8_t dup_json[] = "{\"cmd\":\"ls\",\"\\u0063md\":\"id\"}";
  assert(aetheris_rt_verify_json_strict_no_dup_or_nul(dup_json, sizeof(dup_json) - 1, 32) == 5);
  assert(aetheris_rt_verify_subagent_delegation_step(1u, 0u, 3u, 1u, 0u, 4u, 7u, 0) == 2);
  const std::uint8_t ld_env[] = "ld_preload";
  assert(aetheris_rt_inspect_env_var_name(ld_env, sizeof(ld_env) - 1) == 2);
  assert(aetheris_rt_verify_persistent_memory_write_gate(1u, 7u, 1, 0) == 1);
  double qa = -1.0, qda = -1.0, qdda = -1.0;
  assert(aetheris_rt_quintic_blend_c2(0.0, &qa, &qda, &qdda) == 0 && qa == 0.0 && qda == 0.0 && qdda == 0.0);
  assert(aetheris_rt_quintic_blend_c2(1.0, &qa, &qda, &qdda) == 0 && qa == 1.0 && qda == 0.0 && qdda == 0.0);
  assert(aetheris_rt_quintic_blend_c2(-0.1, &qa, &qda, &qdda) == -1);
  assert(aetheris_rt_braking_viability_mm(2000, 100, 800, 50, 4000, 1000, 1000) == 1);
  assert(aetheris_rt_braking_viability_mm(100, 50, 2000, 50, 2000, 500, 200) == 0);
  const double a0[3]={0,0,0}, a1[3]={0,0,1}, b0[3]={1,0,0}, b1[3]={1,0,1};
  double clr = 0.0, nrm[3]={0,0,0};
  assert(aetheris_rt_capsule_pair_clearance(a0, a1, 0.1, b0, b1, 0.1, &clr, nrm) == 0);
  assert(std::abs(clr - 0.8) < 1e-9 && std::abs(nrm[0] + 1.0) < 1e-9);
  assert(aetheris_rt_worst_case_braking_scale_milli(10000, 5000, 700, 350) > 0);
  assert(aetheris_rt_worst_case_braking_scale_milli(0, 5000, 700, 350) == 0);
  assert(allocations == alloc_before_cabi);
#endif
  Config cfg{50,20,1.6,.05,.15,5,2,0};
  Controller<2> gate;
  double u[2]={6,4}, dq[2]={1,2}, out[2]={};
  bool fail=false;
  auto write=[&](std::size_t i,double value) {
    if (fail && i==1 && value!=0) return false;
    out[i]=value;
    return true;
  };
  auto tick=[&](double now,double seq,double stamp,double sep=2.) {
    return gate.tick(cfg,now,seq,stamp,sep,u,dq,2,write);
  };
  gate.reset(0);
  const auto before=allocations;
  assert(tick(0,0,0)==Status::waiting && out[0]==0);
  assert(tick(1,1,1)==Status::recovering && out[0]==0);
  assert(tick(2,2,2)==Status::tracking && out[0]==6);
  assert(tick(52,2,2)==Status::tracking);
  assert(tick(62,2,2)==Status::decaying && out[0]==2);
  assert(tick(72,2,2)==Status::expired && out[0]==-2);
  assert(tick(73,3,73)==Status::recovering);
  assert(tick(74,4,74)==Status::tracking);
  cfg.fade_steps=20;
  assert(tick(75,5,75,.1)==Status::stop && out[0]==0 && out[1]==0);
  assert(tick(76,4,74)==Status::invalid);
  assert(tick(77,6,78)==Status::invalid);
  assert(tick(78,6,78)==Status::recovering);
  u[0]=7;
  assert(tick(79,6,78)==Status::invalid);
  assert(tick(80,7,80,nan)==Status::invalid);
  assert(tick(81,8,81)==Status::recovering);
  assert(tick(80,9,80)==Status::invalid);
  assert(tick(82,9,82)==Status::invalid);
  gate.reset(100);
  assert(tick(100,9,82)==Status::invalid);
  assert(tick(101,9007199254740992.,101)==Status::invalid);
  assert(tick(102,1,102)==Status::recovering);
  assert(tick(170,2,170)==Status::recovering);
  cfg.fade_steps=0;
  fail=true;
  assert(tick(171,3,171)==Status::write_failed && out[0]==0);
  fail=false;
  dq[1]=nan;
  assert(tick(172,4,172)==Status::invalid && out[0]==0);
  dq[1]=0;
  cfg.damping=inf;
  assert(tick(173,5,173)==Status::invalid);
  cfg.damping=2;
  gate.reset(200);
  assert(tick(201,1,201)==Status::recovering);
  assert(tick(202,2,202,.4)==Status::tracking && out[0]==7);
  assert(tick(203,3,203,2.)==Status::tracking && out[0]==7);
  // Fixed unit-inertia proxy plant. A zero effort request does not prove braking.
  // Check an overflowing damping intermediate and reject a malformed configuration.
  cfg.damping=std::numeric_limits<double>::max();
  dq[0]=4;
  assert(tick(253,3,203,2.)==Status::tracking);
  assert(tick(273,3,203,2.)==Status::invalid && out[0]==0 && out[1]==0);
  cfg.damping=2;
  dq[0]=1;
  gate.reset(200);
  assert(tick(201,1,201)==Status::recovering);
  assert(tick(202,2,202)==Status::tracking);
  std::array<double,2000> times{};
  unsigned misses=0;
  double peak=0;
  for (int i=1;i<=2000;++i) {
    auto begin=std::chrono::steady_clock::now();
    const auto status=tick(203+i,3+i,203+i,i<1000?2.:0.);
    assert(status==(i<1000?Status::tracking:Status::stop));
    if (i>=1000) assert(out[0]==0);
    dq[0]+=out[0]*.001;
    peak=std::max(peak,dq[0]);
    times[i-1]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
    if (times[i-1]>1000) ++misses;
  }
  assert(allocations==before);
  std::sort(times.begin(),times.end());
  std::printf("p50 %.3f us, p99 %.3f us, residual effort %.3f Nm after stop request\n",
              times[999],times[1979],out[0]);
  std::printf("2000 simulated ticks, peak %.3f rad/s, misses %u, zero tracked allocations\n",peak,misses);

  // Smooth joint-damping stop fallback dissipates kinetic energy instead of coasting.
  cfg.stop_damping = 3.0;
  dq[0] = 2.0;
  dq[1] = -1.0;
  gate.reset(500);
  assert(tick(501,1,501,2.)==Status::recovering);
  assert(tick(502,2,502,2.)==Status::tracking);
  assert(tick(503,3,503,0.)==Status::stop && out[0]==-6.0 && out[1]==3.0);
  cfg.stop_damping = -1.0;
  assert(tick(504,4,504,2.)==Status::invalid && out[0]==0.0 && out[1]==0.0);

  // Proportional ISO/TS 15066 SSM speed scaling + over-speed back-EMF braking.
  cfg.stop_damping = 0.0;
  cfg.nominal_speed_mps = 10.0;
  cfg.max_link_radius_m = 0.5;
  cfg.over_speed_gain = 4.0;
  const double lim_mid = separation_speed(1.0, cfg.human_mps, cfg.reaction_s, cfg.stop_s, cfg.brake_mps2);
  assert(lim_mid > 0.0 && lim_mid < cfg.nominal_speed_mps);
  u[0] = 10.0;
  u[1] = 0.0;
  dq[0] = 0.0;
  dq[1] = 0.0;
  gate.reset(600);
  assert(tick(601,1,601,1.0)==Status::recovering);
  assert(tick(602,2,602,1.0)==Status::tracking);
  const double expected_ssm = (lim_mid / cfg.nominal_speed_mps) * 10.0;
  assert(std::abs(out[0] - expected_ssm) < 1e-9);
  const double dq_cap = lim_mid / cfg.max_link_radius_m;
  dq[0] = dq_cap + 1.5;
  assert(tick(603,3,603,1.0)==Status::tracking);
  assert(out[0] < expected_ssm - 5.0);

  // Zero-allocation APFX prefix reader matching Python CertifiedPrefixSlot layout.
  std::array<std::uint8_t, 64 + 2 * 2 * 8> apfx{};
  auto put_u64 = [&](std::size_t off, std::uint64_t v) { std::memcpy(apfx.data()+off, &v, 8); };
  auto put_u32 = [&](std::size_t off, std::uint32_t v) { std::memcpy(apfx.data()+off, &v, 4); };
  auto put_f64 = [&](std::size_t off, double v) { std::memcpy(apfx.data()+off, &v, 8); };
  put_u64(0, 2);
  std::memcpy(apfx.data()+8, "APFX", 4);
  put_u32(12, 1);
  put_u64(16, 1000);
  put_u64(24, 20);
  put_u64(32, 2);
  put_f64(40, 0.1);
  put_f64(48, 3.0);
  put_u32(56, 2);
  put_u32(60, 2);
  put_f64(64, 1.0); put_f64(72, 2.0);
  put_f64(80, 3.0); put_f64(88, 4.0);
  double apfx_dq[2] = {1.5, -0.5}, apfx_out[2] = {};
  const auto alloc_pre = allocations;
  assert(sample_apfx_prefix(apfx.data(), apfx.size(), 1005, apfx_dq, 2, apfx_out));
  assert(apfx_out[0]==1.0 && apfx_out[1]==2.0);
  assert(sample_apfx_prefix(apfx.data(), apfx.size(), 1025, apfx_dq, 2, apfx_out));
  assert(apfx_out[0]==3.0 && apfx_out[1]==4.0);
  assert(!sample_apfx_prefix(apfx.data(), apfx.size(), 1040, apfx_dq, 2, apfx_out));
  assert(apfx_out[0]==-4.5 && apfx_out[1]==1.5);
  put_u64(0, 3);  // odd seq => torn read rejected
  assert(!sample_apfx_prefix(apfx.data(), apfx.size(), 1005, apfx_dq, 2, apfx_out));
  assert(allocations == alloc_pre);

  // cuMotion JointTrajectory + nvblox ESDF clearance + SSM velocity gate (zero allocations).
  const double wq_min[2] = {-1.0, -1.0};
  const double wq_max[2] = {1.0, 1.0};
  const double wdq_max[2] = {2.0, 2.0};
  const double wp_ok[6] = {0.0, 0.0, 0.02, 0.01, 0.04, 0.02};
  const double esdf_ok[3] = {0.5, 0.4, 0.3};
  assert(validate_trajectory_waypoints(wp_ok, wq_min, wq_max, wdq_max, esdf_ok, 0.2, 0.02, 2.0, 0.5, 3, 2) == 3);
  const double esdf_bad[3] = {0.5, 0.1, 0.3};
  assert(validate_trajectory_waypoints(wp_ok, wq_min, wq_max, wdq_max, esdf_bad, 0.2, 0.02, 2.0, 0.5, 3, 2) == 1);
  const double wp_fast[6] = {0.0, 0.0, 0.5, 0.0, 0.5, 0.0};
  assert(validate_trajectory_waypoints(wp_fast, wq_min, wq_max, wdq_max, esdf_ok, 0.2, 0.02, 2.0, 0.5, 3, 2) == 1);
  const double wp_nan[4] = {0.0, 0.0, nan, 0.0};
  assert(validate_trajectory_waypoints(wp_nan, wq_min, wq_max, wdq_max, nullptr, 0.0, 0.02, 2.0, 0.5, 2, 2) == 1);
  assert(allocations == alloc_pre);

  // Zero-allocation motor_pd_step (delegates to Rust aetheris_rt_motor_pd_step when linked).
  const double pq[2] = {0.0, 0.0}, pdq[2] = {0.5, 0.0}, pqd[2] = {1.0, 0.0}, pdqd[2] = {0.0, 0.0};
  const double pkp[2] = {100.0, 50.0}, pkd[2] = {2.0, 2.0}, pff[2] = {0.0, 1.0};
  const double perr[2] = {0.2, 0.2}, ptmax[2] = {30.0, 30.0};
  double ptout[2] = {};
  assert(motor_pd_step(pq, pdq, pqd, pdqd, pkp, pkd, pff, perr, ptmax, 2, ptout) == 0);
  // Joint 0: 100 * clamp(1.0, -0.2, 0.2) + 2 * (0 - 0.5) = 19.0 Nm
  assert(std::abs(ptout[0] - 19.0) < 1e-6);
  // Joint 1: 0 + 0 + 1.0 = 1.0 Nm
  assert(std::abs(ptout[1] - 1.0) < 1e-6);
  const double pq_nan[2] = {nan, 0.0};
  assert(motor_pd_step(pq_nan, pdq, pqd, pdqd, pkp, pkd, pff, perr, ptmax, 2, ptout) == -1);
  assert(ptout[0] == 0.0 && ptout[1] == 0.0);
  assert(allocations == alloc_pre);
}
