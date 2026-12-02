//! Out-of-process native OS supervisor for Unitree / embodied control loops.
//!
//! Unlike an in-process Python watchdog thread, this binary runs in its own OS
//! process: it cannot be blocked by the Python GIL, a stalled C-extension, or
//! `SIGKILL` of the Python controller. It monitors a Seqlock-framed heartbeat
//! file (`ASUP`) and latches `DAMPING_STOP` (`mode=0, kp=0, kd=damping, tau=0`)
//! whenever the heartbeat age exceeds `timeout_ms` (using `rt_cbf::watchdog_ttl_scale`).

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::UdpSocket;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aetheris_gate::rt_cbf::watchdog_authority_scale;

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

pub fn evaluate_heartbeat(frame: &HeartbeatFrame, now_ns: u64) -> SupervisorVerdict {
    let age_ns = now_ns.saturating_sub(frame.last_beat_ns);
    let age_ms = (age_ns as f64) / 1_000_000.0;
    let ttl = if frame.timeout_ms.is_finite() && frame.timeout_ms > 0.0 {
        frame.timeout_ms
    } else {
        50.0
    };
    let scale = watchdog_authority_scale(age_ms, ttl * 0.5, ttl * 0.5);
    SupervisorVerdict {
        damping_stop: age_ms >= ttl || scale <= 0.0,
        age_ms,
        scale,
    }
}

pub fn evaluate_unreadable(last_valid_ns: u64, now_ns: u64, timeout_ms: f64) -> SupervisorVerdict {
    let age_ns = now_ns.saturating_sub(last_valid_ns);
    let age_ms = (age_ns as f64) / 1_000_000.0;
    let ttl = if timeout_ms.is_finite() && timeout_ms > 0.0 {
        timeout_ms
    } else {
        50.0
    };
    let scale = watchdog_authority_scale(age_ms, ttl * 0.5, ttl * 0.5);
    SupervisorVerdict {
        damping_stop: age_ms >= ttl || scale <= 0.0,
        age_ms,
        scale,
    }
}

fn read_heartbeat_file(path: &PathBuf) -> Option<HeartbeatFrame> {
    let mut file = File::open(path).ok()?;
    let mut buf = [0u8; FRAME_BYTES];
    file.seek(SeekFrom::Start(0)).ok()?;
    file.read_exact(&mut buf).ok()?;
    decode_frame(&buf)
}

fn write_stop_marker(stop_file: &Option<PathBuf>, age_ms: f64, reason: &str) {
    let payload = format!(
        "{{\"action\":\"DAMPING_STOP\",\"mode\":0,\"kp\":0,\"tau\":0,\"age_ms\":{:.3},\"reason\":\"{}\"}}\n",
        age_ms, reason
    );
    print!("{}", payload);
    if let Some(p) = stop_file {
        if let Ok(mut f) = OpenOptions::new().create(true).write(true).truncate(true).open(p) {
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
pub fn pack_hg_damping_lowcmd(n_slots: usize, kd: f32) -> Vec<u8> {
    let total_pre_crc = 4 + n_slots * 28 + 16;
    let mut buf = Vec::with_capacity(total_pre_crc + 4);
    // <2B2x: mode_pr=0, mode_machine=0, 2 padding bytes
    buf.extend_from_slice(&[0u8, 0u8, 0u8, 0u8]);
    let kd_safe = if kd.is_finite() && kd >= 0.0 { kd } else { 3.0 };
    let kd_bytes = kd_safe.to_le_bytes();
    let zero_f = 0.0_f32.to_le_bytes();
    for _ in 0..n_slots {
        // <B3x5fI: mode=0, 3 pad, q=0, dq=0, tau=0, kp=0, kd=kd_safe, reserve=0
        buf.extend_from_slice(&[0u8, 0u8, 0u8, 0u8]);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&zero_f);
        buf.extend_from_slice(&kd_bytes);
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    // <4I reserve
    for _ in 0..4 {
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    let words: Vec<u32> = buf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let crc = unitree_crc32(&words);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

fn send_udp_damping_burst(target: Option<&str>, n_slots: usize, kd: f32, burst: usize) {
    let Some(addr) = target else {
        return;
    };
    let pkt = pack_hg_damping_lowcmd(n_slots, kd);
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        for i in 0..burst.max(1) {
            let _ = sock.send_to(&pkt, addr);
            if i + 1 < burst {
                thread::sleep(Duration::from_millis(1));
            }
        }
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
            _ => i += 1,
        }
    }

    let Some(hb) = hb_path else {
        eprintln!("usage: aetheris-rt-supervisor --heartbeat-file <path> [--stop-file <path>] [--interval-ms 5] [--max-ticks 0] [--timeout-ms 50] [--udp-target host:port]");
        std::process::exit(2);
    };

    let mut ticks: u64 = 0;
    let mut last_valid_ns: u64 = now_unix_ns();
    let mut active_timeout_ms: f64 = default_timeout_ms;
    loop {
        ticks += 1;
        let now_ns = now_unix_ns();
        if let Some(frame) = read_heartbeat_file(&hb) {
            last_valid_ns = now_ns;
            if frame.timeout_ms.is_finite() && frame.timeout_ms > 0.0 {
                active_timeout_ms = frame.timeout_ms;
            }
            let v = evaluate_heartbeat(&frame, now_ns);
            if v.damping_stop {
                send_udp_damping_burst(udp_target.as_deref(), udp_slots, udp_kd, udp_burst);
                write_stop_marker(&stop_path, v.age_ms, "heartbeat_timeout");
                std::process::exit(0);
            }
        } else {
            let v = evaluate_unreadable(last_valid_ns, now_ns, active_timeout_ms);
            if v.damping_stop {
                send_udp_damping_burst(udp_target.as_deref(), udp_slots, udp_kd, udp_burst);
                write_stop_marker(&stop_path, v.age_ms, "unreadable_or_torn_frame_timeout");
                std::process::exit(0);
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
        assert_eq!(unitree_crc32(&[0x1234_5678, 0x9ABC_DEF0]), unitree_crc32(&[0x1234_5678, 0x9ABC_DEF0]));
        let pkt = pack_hg_damping_lowcmd(12, 3.0);
        assert_eq!(pkt.len(), 4 + 12 * 28 + 16 + 4);
        let pre_words: Vec<u32> = pkt[..pkt.len() - 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let expected_crc = unitree_crc32(&pre_words);
        let got_crc = u32::from_le_bytes(pkt[pkt.len() - 4..].try_into().unwrap());
        assert_eq!(got_crc, expected_crc);
    }
}
