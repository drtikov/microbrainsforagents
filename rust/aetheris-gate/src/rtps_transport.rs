//! Minimal zero-dependency RTPS v2.3 (CycloneDDS-compatible) UDP multicast transport (R11).

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const RTPS_MAGIC: &[u8; 4] = b"RTPS";
pub const RTPS_PROTOCOL_VERSION: [u8; 2] = [2, 3];
pub const RTPS_VENDOR_CYCLONEDDS: [u8; 2] = [0x01, 0x10];
pub const RTPS_SUBMSG_DATA: u8 = 0x15;
pub const RTPS_SUBMSG_INFO_TS: u8 = 0x09;
pub const CDR_LE_ENCAPSULATION: [u8; 4] = [0x00, 0x01, 0x00, 0x00];

/// Compute the CycloneDDS default RTPS multicast socket address (`239.255.0.1:7400 + 250*domain_id`).
pub fn cyclone_rtps_multicast_addr(domain_id: u32) -> SocketAddr {
    let port = 7400u32
        .saturating_add(250u32.saturating_mul(domain_id))
        .min(u16::MAX as u32) as u16;
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(239, 255, 0, 1), port))
}

fn current_rtps_timestamp() -> (i32, u32) {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => {
            let secs = (d.as_secs().min(i32::MAX as u64)) as i32;
            let frac = (((d.subsec_nanos() as u64) << 32) / 1_000_000_000) as u32;
            (secs, frac)
        }
        Err(_) => (0, 0),
    }
}

/// Pack a valid RTPS v2.3 packet containing an `INFO_TS` submessage and a `DATA` submessage
/// with CDR little-endian encapsulation (`0x00010000`) carrying `cdr_payload`.
pub fn pack_rtps_data_packet(
    domain_id: u32,
    writer_entity_id: [u8; 4],
    cdr_payload: &[u8],
) -> Vec<u8> {
    pack_rtps_data_packet_with_seq(domain_id, writer_entity_id, 1, cdr_payload)
}

/// Pack an RTPS v2.3 `INFO_TS` + `DATA` packet with an explicit 64-bit writer sequence number.
pub fn pack_rtps_data_packet_with_seq(
    domain_id: u32,
    writer_entity_id: [u8; 4],
    seq_num: u64,
    cdr_payload: &[u8],
) -> Vec<u8> {
    let data_body_len = 20usize.saturating_add(4).saturating_add(cdr_payload.len());
    let mut pkt = Vec::with_capacity(20 + 12 + 4 + data_body_len);

    // 1. RTPS Header (20 bytes)
    pkt.extend_from_slice(RTPS_MAGIC);
    pkt.extend_from_slice(&RTPS_PROTOCOL_VERSION);
    pkt.extend_from_slice(&RTPS_VENDOR_CYCLONEDDS);
    let dom_be = domain_id.to_be_bytes();
    let pid_be = std::process::id().to_be_bytes();
    let guid_prefix: [u8; 12] = [
        RTPS_VENDOR_CYCLONEDDS[0],
        RTPS_VENDOR_CYCLONEDDS[1],
        dom_be[0],
        dom_be[1],
        dom_be[2],
        dom_be[3],
        pid_be[0],
        pid_be[1],
        pid_be[2],
        pid_be[3],
        0x41,
        0x47,
    ];
    pkt.extend_from_slice(&guid_prefix);

    // 2. INFO_TS Submessage (12 bytes: 4B header + 8B Time_t)
    let (sec, frac) = current_rtps_timestamp();
    pkt.push(RTPS_SUBMSG_INFO_TS);
    pkt.push(0x01); // E=1 (little-endian), I=0 (timestamp present)
    pkt.extend_from_slice(&8u16.to_le_bytes());
    pkt.extend_from_slice(&sec.to_le_bytes());
    pkt.extend_from_slice(&frac.to_le_bytes());

    // 3. DATA Submessage (4B header + 20B fixed fields + 4B CDR encap + cdr_payload)
    pkt.push(RTPS_SUBMSG_DATA);
    pkt.push(0x05); // E=1 (little-endian) | D=1 (serializedData present)
    let octets_to_next: u16 = if data_body_len <= u16::MAX as usize {
        data_body_len as u16
    } else {
        0 // RTPS allows 0 for the final submessage when length exceeds u16
    };
    pkt.extend_from_slice(&octets_to_next.to_le_bytes());
    pkt.extend_from_slice(&[0x00, 0x00]); // extraFlags
    pkt.extend_from_slice(&16u16.to_le_bytes()); // octetsToInlineQos
    pkt.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // readerEntityId = ENTITYID_UNKNOWN
    pkt.extend_from_slice(&writer_entity_id);
    let seq_hi = ((seq_num >> 32) & 0xFFFF_FFFF) as i32;
    let seq_lo = (seq_num & 0xFFFF_FFFF) as u32;
    pkt.extend_from_slice(&seq_hi.to_le_bytes());
    pkt.extend_from_slice(&seq_lo.to_le_bytes());

    // CDR encapsulation header (0x00010000 = CDR_LE) + payload
    pkt.extend_from_slice(&CDR_LE_ENCAPSULATION);
    pkt.extend_from_slice(cdr_payload);
    pkt
}

/// Send an RTPS v2.3 DATA burst to `target_override` or the CycloneDDS domain multicast address.
/// Returns `(packets_sent, ok)`.
pub fn send_rtps_damping_burst(
    domain_id: u32,
    target_override: Option<&str>,
    writer_entity_id: [u8; 4],
    cdr_payload: &[u8],
    burst: usize,
) -> (usize, bool) {
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return (0, false);
    };
    let dest: SocketAddr = match target_override {
        Some(raw) => match raw.parse::<SocketAddr>() {
            Ok(addr) => addr,
            Err(_) => return (0, false),
        },
        None => cyclone_rtps_multicast_addr(domain_id),
    };
    let mut sent = 0usize;
    let count = burst.max(1);
    for i in 0..count {
        let pkt = pack_rtps_data_packet_with_seq(
            domain_id,
            writer_entity_id,
            (i + 1) as u64,
            cdr_payload,
        );
        if sock.send_to(&pkt, dest).is_ok() {
            sent += 1;
        }
        if i + 1 < count {
            thread::sleep(Duration::from_millis(1));
        }
    }
    (sent, sent > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtps_packet_has_valid_header_submessages_and_multicast_port() {
        let addr0 = cyclone_rtps_multicast_addr(0);
        assert_eq!(addr0.to_string(), "239.255.0.1:7400");
        let addr3 = cyclone_rtps_multicast_addr(3);
        assert_eq!(addr3.to_string(), "239.255.0.1:8150");

        let writer_id = [0x00, 0x00, 0x01, 0x02];
        let payload = [0xAA, 0xBB, 0xCC, 0xDD];
        let pkt = pack_rtps_data_packet(2, writer_id, &payload);

        // RTPS header
        assert_eq!(&pkt[0..4], b"RTPS");
        assert_eq!(&pkt[4..6], &[2, 3]);
        assert_eq!(&pkt[6..8], &[0x01, 0x10]);

        // INFO_TS submessage at offset 20
        assert_eq!(pkt[20], RTPS_SUBMSG_INFO_TS);
        assert_eq!(pkt[21], 0x01);
        assert_eq!(u16::from_le_bytes([pkt[22], pkt[23]]), 8);

        // DATA submessage at offset 32
        assert_eq!(pkt[32], RTPS_SUBMSG_DATA);
        assert_eq!(pkt[33], 0x05);
        assert_eq!(u16::from_le_bytes([pkt[34], pkt[35]]), 28);
        assert_eq!(&pkt[44..48], &writer_id);
        assert_eq!(&pkt[56..60], &CDR_LE_ENCAPSULATION);
        assert_eq!(&pkt[60..64], &payload);
    }
}
