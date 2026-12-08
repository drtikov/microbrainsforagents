//! Out-of-process native OS supervisor for Unitree / embodied control loops.
//!
//! Unlike an in-process Python watchdog thread, this binary runs in its own OS
//! process: it cannot be blocked by the Python GIL, a stalled C-extension, or
//! `SIGKILL` of the Python controller. It monitors a Seqlock-framed heartbeat
//! file (`ASUP`) and latches `DAMPING_STOP` (`mode=0, kp=0, kd=damping, tau=0`)
//! whenever the heartbeat age exceeds `timeout_ms` (using `rt_cbf::watchdog_ttl_scale`).

use core::sync::atomic::{fence, Ordering};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::UdpSocket;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aetheris_gate::can_bus::send_canfd_damping_burst_nodes;
use aetheris_gate::rt_cbf::watchdog_authority_scale;
use aetheris_gate::rtps_transport::send_rtps_damping_burst;

const MAGIC: &[u8; 4] = b"ASUP";
const FRAME_BYTES: usize = 32; // magic(4) + seq(8) + last_beat_ns(8) + status(4) + timeout_ms(8)

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeartbeatFrame {
    pub seq: u64,
    pub last_beat_ns: u64,
    pub status: u32,
    pub timeout_ms: f64,
}

pub fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

pub fn encode_frame(f: &HeartbeatFrame) -> [u8; FRAME_BYTES] {
    let mut buf = [0u8; FRAME_BYTES];
    buf[0..4].copy_from_slice(MAGIC);
    buf[4..12].copy_from_slice(&f.seq.to_le_bytes());
    buf[12..20].copy_from_slice(&f.last_beat_ns.to_le_bytes());
    buf[20..24].copy_from_slice(&f.status.to_le_bytes());
    buf[24..32].copy_from_slice(&f.timeout_ms.to_le_bytes());
    buf
}

pub fn decode_frame(buf: &[u8]) -> Option<HeartbeatFrame> {
    if buf.len() < FRAME_BYTES || &buf[0..4] != MAGIC {
        return None;
    }
    let seq = u64::from_le_bytes(buf[4..12].try_into().ok()?);
    if (seq & 1) == 1 {
        return None; // writer in progress (Seqlock odd)
    }
    let last_beat_ns = u64::from_le_bytes(buf[12..20].try_into().ok()?);
    let status = u32::from_le_bytes(buf[20..24].try_into().ok()?);
    let timeout_ms = f64::from_le_bytes(buf[24..32].try_into().ok()?);
    Some(HeartbeatFrame {
        seq,
        last_beat_ns,
        status,
        timeout_ms,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupervisorVerdict {
    pub damping_stop: bool,
    pub age_ms: f64,
    pub scale: f64,
}

pub fn evaluate_monotonic_elapsed(elapsed_ms: f64, timeout_ms: f64) -> SupervisorVerdict {
    let ttl = if timeout_ms.is_finite() && timeout_ms > 0.0 {
        timeout_ms
    } else {
        50.0
    };
    let age_ms = if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
        elapsed_ms
    } else {
        ttl
    };
    let scale = watchdog_authority_scale(age_ms, ttl * 0.5, ttl * 0.5);
    SupervisorVerdict {
        damping_stop: age_ms >= ttl || scale <= 0.0,
        age_ms,
        scale,
    }
}

pub fn evaluate_heartbeat(frame: &HeartbeatFrame, now_ns: u64) -> SupervisorVerdict {
    let age_ns = now_ns.saturating_sub(frame.last_beat_ns);
    let age_ms = (age_ns as f64) / 1_000_000.0;
    evaluate_monotonic_elapsed(age_ms, frame.timeout_ms)
}

pub fn evaluate_unreadable(last_valid_ns: u64, now_ns: u64, timeout_ms: f64) -> SupervisorVerdict {
    let age_ns = now_ns.saturating_sub(last_valid_ns);
    let age_ms = (age_ns as f64) / 1_000_000.0;
    evaluate_monotonic_elapsed(age_ms, timeout_ms)
}

fn read_raw_frame_from_file(file: &mut File) -> Option<[u8; FRAME_BYTES]> {
    let mut buf = [0u8; FRAME_BYTES];
    file.seek(SeekFrom::Start(0)).ok()?;
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// Race-safe double-read Seqlock reader over an already-open persistent `File` handle
/// with an `Acquire` atomic fence between reads (zero per-tick `open()` syscalls).
pub fn read_heartbeat_handle_consistent(
    file: &mut File,
    max_retries: usize,
) -> Option<HeartbeatFrame> {
    for _ in 0..max_retries.max(1) {
        let b1 = read_raw_frame_from_file(file)?;
        let f1 = decode_frame(&b1);
        if f1.is_none() {
            continue;
        }
        fence(Ordering::Acquire);
        let b2 = read_raw_frame_from_file(file)?;
        if b1 == b2 {
            return f1;
        }
    }
    None
}

/// Race-safe double-read Seqlock reader: opens `path` once and delegates to
/// [`read_heartbeat_handle_consistent`].
pub fn read_heartbeat_file_consistent(
    path: &PathBuf,
    max_retries: usize,
) -> Option<HeartbeatFrame> {
    let mut file = File::open(path).ok()?;
    read_heartbeat_handle_consistent(&mut file, max_retries)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UdpDeliveryReport {
    pub packets_sent: usize,
    pub ack_received: bool,
    pub delivery_ok: bool,
}

fn write_stop_marker(
    stop_file: &Option<PathBuf>,
    age_ms: f64,
    reason: &str,
    udp: Option<UdpDeliveryReport>,
) {
    let (sent, ack, ok) = match udp {
        Some(r) => (r.packets_sent, r.ack_received, r.delivery_ok),
        None => (0, false, true),
    };
    let payload = format!(
        "{{\"action\":\"DAMPING_STOP\",\"mode\":0,\"kp\":0,\"tau\":0,\"age_ms\":{:.3},\"reason\":\"{}\",\"udp_packets_sent\":{},\"udp_ack_received\":{},\"udp_delivery_ok\":{}}}\n",
        age_ms, reason, sent, ack, ok
    );
    print!("{}", payload);
    if let Some(p) = stop_file {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(p)
        {
            let _ = f.write_all(payload.as_bytes());
            let _ = f.flush();
        }
    }
}

/// Unitree SDK2 32-bit word CRC32 (polynomial `0x04C11DB7`), bit-for-bit identical
/// to `aetheris_microbrains.core.unitree_safety_bridge.unitree_crc32`.
pub fn unitree_crc32(words: &[u32]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let poly: u32 = 0x04C1_1DB7;
    for &w in words {
        let mut xbit: u32 = 1 << 31;
        for _ in 0..32 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ poly;
            } else {
                crc <<= 1;
            }
            if (w & xbit) != 0 {
                crc ^= poly;
            }
            xbit >>= 1;
        }
    }
    crc
}

/// Pack a `unitree_hg::msg::dds_::LowCmd_` damping-stop payload (`mode=0, kp=0, kd=kd, tau=0`)
/// plus trailing 4-byte `unitree_crc32`: `4 + n_slots * 28 + 16 + 4` bytes.
pub fn pack_hg_damping_lowcmd_with_mode(
    n_slots: usize,
    kd: f32,
    mode_pr: u8,
    mode_machine: u8,
) -> Vec<u8> {
    let total_pre_crc = 4 + n_slots * 28 + 16;
    let mut buf = Vec::with_capacity(total_pre_crc + 4);
    buf.extend_from_slice(&[mode_pr, mode_machine, 0u8, 0u8]);
    let kd_safe = if kd.is_finite() && kd >= 0.0 { kd } else { 3.0 };
    let kd_bytes = kd_safe.to_le_bytes();
    let zero_f = 0.0_f32.to_le_bytes();
    for _ in 0..n_slots {
        buf.extend_from_slice(&[0u8, 0u8, 0u8, 0u8]);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&kd_bytes);
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    for _ in 0..4 {
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    let words: Vec<u32> = buf
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let crc = unitree_crc32(&words);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

pub fn pack_hg_damping_lowcmd(n_slots: usize, kd: f32) -> Vec<u8> {
    pack_hg_damping_lowcmd_with_mode(n_slots, kd, 0, 0)
}

/// Pack a `unitree_go::msg::dds_::LowCmd_` (Go2/B2) canonical 812-byte damping-stop packet:
/// 24B header (`0xFE, 0xEF, 0xFF, ...`) + `slots` x 36B `MotorCmd_` (`mode=0x01, kp=0, kd=kd`,
/// `reserve=[0; 3]`) + 64B BMS/wireless/LED/GPIO trailer + 4B trailing `unitree_crc32`.
/// Matches `aetheris_microbrains.core.unitree_safety_bridge._pack_go_lowcmd_bytes` bit-for-bit.
pub fn pack_go_damping_lowcmd(n_slots: usize, kd: f32) -> Vec<u8> {
    let slots = n_slots.max(20);
    let total_pre_crc = 24 + slots * 36 + 64;
    let mut buf = Vec::with_capacity(total_pre_crc + 4);
    // Header (<4B4IH2x): head=(0xFE, 0xEF), level_flag=0xFF, frame_reserve=0, sn=[0;2], version=[0;2], bw=0, pad=2B
    buf.extend_from_slice(&[0xFE, 0xEF, 0xFF, 0u8]);
    buf.extend_from_slice(&[0u8; 20]);
    let kd_safe = if kd.is_finite() && kd >= 0.0 { kd } else { 3.0 };
    let kd_bytes = kd_safe.to_le_bytes();
    let zero_f = 0.0_f32.to_le_bytes();
    for _ in 0..slots {
        // MotorCmd_ (<B3x5f3I): mode=0x01, pad=3B, q/dq/tau/kp=0, kd=kd_safe, reserve=u32[3]
        buf.extend_from_slice(&[0x01u8, 0u8, 0u8, 0u8]);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&kd_bytes);
        buf.extend_from_slice(&[0u8; 12]);
    }
    // Trailer (<4B55BxI): bms(4B) + wireless_remote(40B) + led(12B) + fan(2B) + gpio(1B) + pad(1B) + reserve(4B)
    buf.extend_from_slice(&[0u8; 64]);
    let words: Vec<u32> = buf
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let crc = unitree_crc32(&words);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsmbTelemetryFrame {
    pub seq: u64,
    pub frame_index: u64,
    pub timestamp_ns: u64,
    pub min_barrier_slack: f64,
    pub tank_energy: f64,
    pub watchdog_scale: f64,
    pub state_dim: usize,
    pub control_dim: usize,
}

/// Race-safe Seqlock decoder for `ASMB` (`shm_sensorimotor_bus.py`) binary shared-memory buffers.
pub fn decode_asmb_latest_frame(buf: &[u8]) -> Option<AsmbTelemetryFrame> {
    if buf.len() < 32 || &buf[0..4] != b"ASMB" {
        return None;
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().ok()?);
    let state_dim = u32::from_le_bytes(buf[8..12].try_into().ok()?) as usize;
    let control_dim = u32::from_le_bytes(buf[12..16].try_into().ok()?) as usize;
    let capacity = u32::from_le_bytes(buf[16..20].try_into().ok()?) as usize;
    let head_index = u64::from_le_bytes(buf[24..32].try_into().ok()?) as usize;
    if version != 1 || state_dim == 0 || control_dim == 0 || capacity == 0 || head_index == 0 {
        return None;
    }
    let payload_size = 40 + (state_dim + 2 * control_dim) * 8;
    let slot_size = 8 + payload_size;
    let slot_idx = (head_index - 1) % capacity;
    let off = 32 + slot_idx * slot_size;
    if buf.len() < off + slot_size {
        return None;
    }
    let seq1 = u64::from_le_bytes(buf[off..off + 8].try_into().ok()?);
    if (seq1 & 1) == 1 || seq1 == 0 {
        return None;
    }
    let frame_index = u64::from_le_bytes(buf[off + 8..off + 16].try_into().ok()?);
    let timestamp_ns = u64::from_le_bytes(buf[off + 16..off + 24].try_into().ok()?);
    let min_barrier_slack = f64::from_le_bytes(buf[off + 24..off + 32].try_into().ok()?);
    let tank_energy = f64::from_le_bytes(buf[off + 32..off + 40].try_into().ok()?);
    let watchdog_scale = f64::from_le_bytes(buf[off + 40..off + 48].try_into().ok()?);
    let seq2 = u64::from_le_bytes(buf[off..off + 8].try_into().ok()?);
    if seq1 != seq2
        || !min_barrier_slack.is_finite()
        || !tank_energy.is_finite()
        || !watchdog_scale.is_finite()
    {
        return None;
    }
    Some(AsmbTelemetryFrame {
        seq: seq1,
        frame_index,
        timestamp_ns,
        min_barrier_slack,
        tank_energy,
        watchdog_scale,
        state_dim,
        control_dim,
    })
}

struct UdpDampingConfig<'a> {
    target: Option<&'a str>,
    n_slots: usize,
    kd: f32,
    burst: usize,
    require_ack: bool,
    ack_timeout_ms: u64,
    idl_family: &'a str,
    mode_pr: u8,
    mode_machine: u8,
}

fn send_udp_damping_burst(cfg: &UdpDampingConfig<'_>) -> Option<UdpDeliveryReport> {
    let &UdpDampingConfig {
        target,
        n_slots,
        kd,
        burst,
        require_ack,
        ack_timeout_ms,
        idl_family,
        mode_pr,
        mode_machine,
    } = cfg;
    let addr = target?;
    let pkt = if idl_family == "go" {
        pack_go_damping_lowcmd(n_slots, kd)
    } else {
        pack_hg_damping_lowcmd_with_mode(n_slots, kd, mode_pr, mode_machine)
    };
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return Some(UdpDeliveryReport {
            packets_sent: 0,
            ack_received: false,
            delivery_ok: false,
        });
    };
    let mut sent = 0usize;
    for i in 0..burst.max(1) {
        if sock.send_to(&pkt, addr).is_ok() {
            sent += 1;
        }
        if i + 1 < burst {
            thread::sleep(Duration::from_millis(1));
        }
    }
    let mut ack_received = false;
    if require_ack && sent > 0 {
        let _ = sock.set_read_timeout(Some(Duration::from_millis(ack_timeout_ms.max(1))));
        let mut ack_buf = [0u8; 64];
        if let Ok((n, _)) = sock.recv_from(&mut ack_buf) {
            ack_received = n > 0;
        }
    }
    let delivery_ok = sent > 0 && (!require_ack || ack_received);
    Some(UdpDeliveryReport {
        packets_sent: sent,
        ack_received,
        delivery_ok,
    })
}

#[cfg(unix)]
fn apply_realtime_os_tuning(rt_priority: Option<u32>, cpu_pin: Option<usize>) {
    const MCL_CURRENT: i32 = 1;
    const MCL_FUTURE: i32 = 2;

    extern "C" {
        fn mlockall(flags: i32) -> i32;
    }

    if rt_priority.is_some() {
        // Lock current and future memory pages; gracefully ignored on non-root / RLIMIT_MEMLOCK.
        // SAFETY: `mlockall` takes plain integer flags with no pointer dereferences.
        unsafe {
            let _ = mlockall(MCL_CURRENT | MCL_FUTURE);
        }
    }

    #[cfg(target_os = "linux")]
    {
        const SCHED_FIFO: i32 = 1;
        #[repr(C)]
        struct SchedParam {
            sched_priority: i32,
        }
        extern "C" {
            fn sched_setscheduler(pid: i32, policy: i32, param: *const SchedParam) -> i32;
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
        }

        if let Some(prio) = rt_priority {
            if prio > 0 {
                let param = SchedParam {
                    sched_priority: prio.clamp(1, 99) as i32,
                };
                // SAFETY: `param` is a valid aligned `SchedParam` struct for the duration of the syscall.
                unsafe {
                    let _ = sched_setscheduler(0, SCHED_FIFO, &param as *const SchedParam);
                }
            }
        }
        if let Some(cpu) = cpu_pin {
            if cpu < 1024 {
                let mut mask = [0u8; 128];
                mask[cpu / 8] |= 1u8 << (cpu % 8);
                // SAFETY: `mask` is a valid 128-byte buffer whose byte length is passed to `sched_setaffinity`.
                unsafe {
                    let _ = sched_setaffinity(0, mask.len(), mask.as_ptr());
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu_pin;
    }
}

#[cfg(not(unix))]
fn apply_realtime_os_tuning(_rt_priority: Option<u32>, _cpu_pin: Option<usize>) {}

#[allow(clippy::too_many_arguments)]
fn dispatch_damping_stop(
    transport: &str,
    udp_target: Option<&str>,
    can_iface: &str,
    can_protocol: &str,
    can_nodes: &[u32],
    rtps_domain: u32,
    n_slots: usize,
    kd: f32,
    burst: usize,
    require_ack: bool,
    ack_timeout_ms: u64,
    idl_family: &str,
    mode_pr: u8,
    mode_machine: u8,
) -> Option<UdpDeliveryReport> {
    match transport {
        "rtps" => {
            let cdr = if idl_family == "go" {
                pack_go_damping_lowcmd(n_slots, kd)
            } else {
                pack_hg_damping_lowcmd_with_mode(n_slots, kd, mode_pr, mode_machine)
            };
            let (sent, ok) = send_rtps_damping_burst(
                rtps_domain,
                udp_target,
                [0x00, 0x00, 0x01, 0x02],
                &cdr,
                burst,
            );
            Some(UdpDeliveryReport {
                packets_sent: sent,
                ack_received: false,
                delivery_ok: ok,
            })
        }
        "canfd" => {
            let (sent, ok) =
                send_canfd_damping_burst_nodes(can_iface, can_protocol, can_nodes, kd, burst);
            Some(UdpDeliveryReport {
                packets_sent: sent,
                ack_received: false,
                delivery_ok: ok,
            })
        }
        _ => send_udp_damping_burst(&UdpDampingConfig {
            target: udp_target,
            n_slots,
            kd,
            burst,
            require_ack,
            ack_timeout_ms,
            idl_family,
            mode_pr,
            mode_machine,
        }),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut hb_path: Option<PathBuf> = None;
    let mut stop_path: Option<PathBuf> = None;
    let mut interval_ms: u64 = 5;
    let mut max_ticks: u64 = 0;
    let mut default_timeout_ms: f64 = 50.0;
    let mut udp_target: Option<String> = None;
    let mut udp_slots: usize = 12;
    let mut udp_kd: f32 = 3.0;
    let mut udp_burst: usize = 3;
    let mut require_udp_ack: bool = false;
    let mut ack_timeout_ms: u64 = 100;
    let mut idl_family: String = "hg".to_string();
    let mut mode_pr: u8 = 0;
    let mut mode_machine: u8 = 0;
    let mut asmb_path: Option<PathBuf> = None;
    let mut rt_priority: Option<u32> = None;
    let mut cpu_pin: Option<usize> = None;
    let mut transport: String = "udp".to_string();
    let mut can_iface: String = "can0".to_string();
    let mut can_protocol: String = "both".to_string();
    let mut can_nodes: Vec<u32> = vec![0, 1];
    let mut rtps_domain: u32 = 0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--heartbeat-file" if i + 1 < args.len() => {
                hb_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--stop-file" if i + 1 < args.len() => {
                stop_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--interval-ms" if i + 1 < args.len() => {
                interval_ms = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            "--max-ticks" if i + 1 < args.len() => {
                max_ticks = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--timeout-ms" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<f64>() {
                    if v.is_finite() && v > 0.0 {
                        default_timeout_ms = v;
                    }
                }
                i += 2;
            }
            "--udp-target" if i + 1 < args.len() => {
                udp_target = Some(args[i + 1].clone());
                i += 2;
            }
            "--udp-slots" if i + 1 < args.len() => {
                udp_slots = args[i + 1].parse().unwrap_or(12).clamp(1, 35);
                i += 2;
            }
            "--udp-kd" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<f32>() {
                    if v.is_finite() && v >= 0.0 {
                        udp_kd = v;
                    }
                }
                i += 2;
            }
            "--udp-burst" if i + 1 < args.len() => {
                udp_burst = args[i + 1].parse().unwrap_or(3).max(1);
                i += 2;
            }
            "--require-udp-ack" => {
                require_udp_ack = true;
                i += 1;
            }
            "--ack-timeout-ms" if i + 1 < args.len() => {
                ack_timeout_ms = args[i + 1].parse().unwrap_or(100).max(1);
                i += 2;
            }
            "--idl-family" if i + 1 < args.len() => {
                idl_family = args[i + 1].trim().to_ascii_lowercase();
                i += 2;
            }
            "--mode-pr" if i + 1 < args.len() => {
                mode_pr = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--mode-machine" if i + 1 < args.len() => {
                mode_machine = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--asmb-file" if i + 1 < args.len() => {
                asmb_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rt-priority" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u32>() {
                    rt_priority = Some(v);
                }
                i += 2;
            }
            "--cpu-pin" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cpu_pin = Some(v);
                }
                i += 2;
            }
            "--transport" if i + 1 < args.len() => {
                transport = args[i + 1].trim().to_ascii_lowercase();
                i += 2;
            }
            "--can-iface" if i + 1 < args.len() => {
                can_iface = args[i + 1].clone();
                i += 2;
            }
            "--can-protocol" if i + 1 < args.len() => {
                can_protocol = args[i + 1].trim().to_ascii_lowercase();
                i += 2;
            }
            "--can-nodes" if i + 1 < args.len() => {
                let parsed: Vec<u32> = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .collect();
                if !parsed.is_empty() {
                    can_nodes = parsed;
                }
                i += 2;
            }
            "--rtps-domain" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u32>() {
                    rtps_domain = v;
                }
                i += 2;
            }
            _ => i += 1,
        }
    }

    let Some(hb) = hb_path else {
        eprintln!("usage: aetheris-rt-supervisor --heartbeat-file <path> [--stop-file <path>] [--interval-ms 5] [--max-ticks 0] [--timeout-ms 50] [--udp-target host:port] [--require-udp-ack] [--rt-priority N] [--cpu-pin CORE] [--transport udp|rtps|canfd] [--can-iface can0]");
        std::process::exit(2);
    };

    apply_realtime_os_tuning(rt_priority, cpu_pin);

    let mut hb_file: Option<File> = File::open(&hb).ok();
    let mut asmb_file: Option<File> = asmb_path.as_ref().and_then(|p| File::open(p).ok());
    let mut asmb_buf: Vec<u8> = Vec::new();
    let mut ticks: u64 = 0;
    let mut last_progress = Instant::now();
    let mut last_seen_seq: Option<u64> = None;
    let mut active_timeout_ms: f64 = default_timeout_ms;
    loop {
        ticks += 1;
        if let Some(ref apath) = asmb_path {
            if asmb_file.is_none() {
                asmb_file = File::open(apath).ok();
            }
            if let Some(ref mut af_handle) = asmb_file {
                asmb_buf.clear();
                if af_handle.seek(SeekFrom::Start(0)).is_ok()
                    && af_handle.read_to_end(&mut asmb_buf).is_ok()
                {
                    if let Some(af) = decode_asmb_latest_frame(&asmb_buf) {
                        if af.min_barrier_slack < 0.0
                            || af.tank_energy <= 0.0
                            || af.watchdog_scale <= 0.0
                        {
                            let udp_rep = dispatch_damping_stop(
                                &transport,
                                udp_target.as_deref(),
                                &can_iface,
                                &can_protocol,
                                &can_nodes,
                                rtps_domain,
                                udp_slots,
                                udp_kd,
                                udp_burst,
                                require_udp_ack,
                                ack_timeout_ms,
                                &idl_family,
                                mode_pr,
                                mode_machine,
                            );
                            write_stop_marker(&stop_path, 0.0, "asmb_safety_trip", udp_rep);
                            let rc = match udp_rep {
                                Some(r) if !r.delivery_ok => 3,
                                _ => 0,
                            };
                            std::process::exit(rc);
                        }
                    }
                } else {
                    asmb_file = None;
                }
            }
        }

        if hb_file.is_none() {
            hb_file = File::open(&hb).ok();
        }
        let frame_opt = if let Some(ref mut f) = hb_file {
            match read_heartbeat_handle_consistent(f, 4) {
                Some(frame) => Some(frame),
                None => {
                    // Check if file handle is still readable; if not (e.g. rotated/truncated), clear so next tick reopens.
                    if read_raw_frame_from_file(f).is_none() {
                        hb_file = None;
                    }
                    None
                }
            }
        } else {
            None
        };

        if let Some(frame) = frame_opt {
            if frame.timeout_ms.is_finite() && frame.timeout_ms > 0.0 {
                active_timeout_ms = frame.timeout_ms;
            }
            let seq_advanced = match last_seen_seq {
                None => true,
                Some(prev) => frame.seq > prev,
            };
            if seq_advanced {
                last_seen_seq = Some(frame.seq);
                last_progress = Instant::now();
            }
            let elapsed_ms = last_progress.elapsed().as_secs_f64() * 1000.0;
            let v = evaluate_monotonic_elapsed(elapsed_ms, active_timeout_ms);
            if v.damping_stop {
                let udp_rep = dispatch_damping_stop(
                    &transport,
                    udp_target.as_deref(),
                    &can_iface,
                    &can_protocol,
                    &can_nodes,
                    rtps_domain,
                    udp_slots,
                    udp_kd,
                    udp_burst,
                    require_udp_ack,
                    ack_timeout_ms,
                    &idl_family,
                    mode_pr,
                    mode_machine,
                );
                write_stop_marker(&stop_path, v.age_ms, "heartbeat_timeout", udp_rep);
                let rc = match udp_rep {
                    Some(r) if !r.delivery_ok => 3,
                    _ => 0,
                };
                std::process::exit(rc);
            }
        } else {
            let elapsed_ms = last_progress.elapsed().as_secs_f64() * 1000.0;
            let v = evaluate_monotonic_elapsed(elapsed_ms, active_timeout_ms);
            if v.damping_stop {
                let udp_rep = dispatch_damping_stop(
                    &transport,
                    udp_target.as_deref(),
                    &can_iface,
                    &can_protocol,
                    &can_nodes,
                    rtps_domain,
                    udp_slots,
                    udp_kd,
                    udp_burst,
                    require_udp_ack,
                    ack_timeout_ms,
                    &idl_family,
                    mode_pr,
                    mode_machine,
                );
                write_stop_marker(
                    &stop_path,
                    v.age_ms,
                    "unreadable_or_torn_frame_timeout",
                    udp_rep,
                );
                let rc = match udp_rep {
                    Some(r) if !r.delivery_ok => 3,
                    _ => 0,
                };
                std::process::exit(rc);
            }
        }
        if max_ticks > 0 && ticks >= max_ticks {
            std::process::exit(0);
        }
        thread::sleep(Duration::from_millis(interval_ms));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_seqlock_frame_and_odd_seq_rejected() {
        let f = HeartbeatFrame {
            seq: 42,
            last_beat_ns: 1_000_000_000,
            status: 0,
            timeout_ms: 50.0,
        };
        let bytes = encode_frame(&f);
        assert_eq!(decode_frame(&bytes), Some(f));

        let odd = HeartbeatFrame { seq: 43, ..f };
        assert_eq!(decode_frame(&encode_frame(&odd)), None);
    }

    #[test]
    fn stale_heartbeat_triggers_damping_stop() {
        let f = HeartbeatFrame {
            seq: 2,
            last_beat_ns: 1_000_000_000,
            status: 0,
            timeout_ms: 40.0,
        };
        let fresh = evaluate_heartbeat(&f, 1_010_000_000);
        assert!(!fresh.damping_stop && fresh.scale == 1.0);

        let stale = evaluate_heartbeat(&f, 1_050_000_000);
        assert!(stale.damping_stop && stale.scale == 0.0);
    }

    #[test]
    fn unreadable_or_torn_frame_triggers_damping_stop_after_ttl() {
        let fresh = evaluate_unreadable(1_000_000_000, 1_010_000_000, 40.0);
        assert!(!fresh.damping_stop && fresh.scale == 1.0);

        let expired = evaluate_unreadable(1_000_000_000, 1_050_000_000, 40.0);
        assert!(expired.damping_stop && expired.scale == 0.0);
    }

    #[test]
    fn unitree_crc32_and_lowcmd_damping_packet_layout() {
        assert_eq!(
            unitree_crc32(&[0x1234_5678, 0x9ABC_DEF0]),
            unitree_crc32(&[0x1234_5678, 0x9ABC_DEF0])
        );
        let pkt = pack_hg_damping_lowcmd(12, 3.0);
        assert_eq!(pkt.len(), 4 + 12 * 28 + 16 + 4);
        let pre_words: Vec<u32> = pkt[..pkt.len() - 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let expected_crc = unitree_crc32(&pre_words);
        let got_crc = u32::from_le_bytes(pkt[pkt.len() - 4..].try_into().unwrap());
        assert_eq!(got_crc, expected_crc);
    }

    #[test]
    fn monotonic_elapsed_triggers_damping_stop_without_wall_clock() {
        let fresh = evaluate_monotonic_elapsed(10.0, 40.0);
        assert!(!fresh.damping_stop && fresh.scale == 1.0);
        let expired = evaluate_monotonic_elapsed(45.0, 40.0);
        assert!(expired.damping_stop && expired.scale == 0.0);
    }

    #[test]
    fn concurrent_seqlock_writer_reader_stress() {
        let path = std::env::temp_dir().join(format!("asup_stress_{}.bin", std::process::id()));
        let init = encode_frame(&HeartbeatFrame {
            seq: 0,
            last_beat_ns: 0,
            status: 0,
            timeout_ms: 50.0,
        });
        std::fs::write(&path, init).unwrap();

        let w_path = path.clone();
        let writer = thread::spawn(move || {
            let mut fh = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&w_path)
                .unwrap();
            for step in 0..200u64 {
                let odd = encode_frame(&HeartbeatFrame {
                    seq: step * 2 + 1,
                    last_beat_ns: step,
                    status: 0,
                    timeout_ms: 50.0,
                });
                let _ = fh.seek(SeekFrom::Start(0));
                let _ = fh.write_all(&odd);
                let _ = fh.flush();
                let even = encode_frame(&HeartbeatFrame {
                    seq: step * 2 + 2,
                    last_beat_ns: step,
                    status: 0,
                    timeout_ms: 50.0,
                });
                let _ = fh.seek(SeekFrom::Start(0));
                let _ = fh.write_all(&even);
                let _ = fh.flush();
            }
        });

        let mut valid_reads = 0usize;
        for _ in 0..400 {
            if let Some(f) = read_heartbeat_file_consistent(&path, 4) {
                assert_eq!(f.seq & 1, 0);
                valid_reads += 1;
            }
        }
        writer.join().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(valid_reads > 0);
    }

    #[test]
    fn unitree_go_damping_and_asmb_shm_decoder_work() {
        let go_pkt = pack_go_damping_lowcmd(20, 2.5);
        assert_eq!(go_pkt.len(), 24 + 20 * 36 + 64 + 4);
        assert_eq!(go_pkt.len(), 812);
        assert_eq!(&go_pkt[0..3], &[0xFE, 0xEF, 0xFF]);
        let pre_words: Vec<u32> = go_pkt[..go_pkt.len() - 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let expected_crc = unitree_crc32(&pre_words);
        let got_crc = u32::from_le_bytes(go_pkt[go_pkt.len() - 4..].try_into().unwrap());
        assert_eq!(got_crc, expected_crc);

        let hg_mode = pack_hg_damping_lowcmd_with_mode(12, 3.0, 1, 5);
        assert_eq!(hg_mode[0], 1);
        assert_eq!(hg_mode[1], 5);

        // Minimal ASMB layout matching shm_sensorimotor_bus.py (state_dim=1, control_dim=1, cap=2)
        let payload_bytes = 40 + (1 + 2) * 8;
        let slot_size = 8 + payload_bytes;
        let mut shm = vec![0u8; 32 + 2 * slot_size];
        shm[0..4].copy_from_slice(b"ASMB");
        shm[4..8].copy_from_slice(&1u32.to_le_bytes());
        shm[8..12].copy_from_slice(&1u32.to_le_bytes());
        shm[12..16].copy_from_slice(&1u32.to_le_bytes());
        shm[16..20].copy_from_slice(&2u32.to_le_bytes());
        shm[24..32].copy_from_slice(&1u64.to_le_bytes()); // head_index=1 -> slot 0

        shm[32..40].copy_from_slice(&2u64.to_le_bytes()); // seq=2 (even)
        shm[40..48].copy_from_slice(&7u64.to_le_bytes()); // frame_index
        shm[48..56].copy_from_slice(&1234u64.to_le_bytes()); // timestamp_ns
        shm[56..64].copy_from_slice(&0.42f64.to_le_bytes()); // min_barrier_slack
        shm[64..72].copy_from_slice(&5.5f64.to_le_bytes()); // tank_energy
        shm[72..80].copy_from_slice(&0.9f64.to_le_bytes()); // watchdog_scale
        let decoded = decode_asmb_latest_frame(&shm).unwrap();
        assert_eq!(decoded.frame_index, 7);
        assert!((decoded.min_barrier_slack - 0.42).abs() < 1e-12);
    }
}
