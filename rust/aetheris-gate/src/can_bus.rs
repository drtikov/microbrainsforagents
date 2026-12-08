//! CAN-FD 64-byte frame encoder and Linux SocketCAN raw socket transport (R12).

pub const CANFD_MAX_DLEN: usize = 64;
pub const CANFD_FRAME_LEN: usize = 72;
pub const CANFD_BRS: u8 = 0x01;

/// Pack a `can_id` and up to 64 payload bytes into a 72-byte Linux `struct canfd_frame`
/// layout: `can_id(u32) + len(u8) + flags(u8) + res0(u8) + res1(u8) + data[64]`.
pub fn pack_canfd_frame(can_id: u32, payload: &[u8]) -> [u8; CANFD_FRAME_LEN] {
    pack_canfd_frame_with_flags(can_id, payload, 0)
}

/// Pack a 72-byte `struct canfd_frame` with explicit CAN-FD `flags` (e.g. `CANFD_BRS`).
pub fn pack_canfd_frame_with_flags(
    can_id: u32,
    payload: &[u8],
    flags: u8,
) -> [u8; CANFD_FRAME_LEN] {
    let mut frame = [0u8; CANFD_FRAME_LEN];
    frame[0..4].copy_from_slice(&can_id.to_ne_bytes());
    let len = payload.len().min(CANFD_MAX_DLEN);
    frame[4] = len as u8;
    frame[5] = flags;
    frame[6] = 0; // __res0
    frame[7] = 0; // __res1
    frame[8..8 + len].copy_from_slice(&payload[..len]);
    frame
}

/// Encode an ODrive CANSimple damping-stop frame (`Set_Input_Vel`, `cmd_id = 0x00D`):
/// `vel_sp = 0.0f32`, `torque_ff = 0.0f32`, and damping gain `kd` in bytes `8..12`.
pub fn pack_canfd_odrive_damping(node_id: u32, kd: f32) -> [u8; CANFD_FRAME_LEN] {
    let can_id = ((node_id & 0x3F) << 5) | 0x00D;
    let kd_safe = if kd.is_finite() && kd >= 0.0 { kd } else { 3.0 };
    let mut payload = [0u8; 12];
    payload[0..4].copy_from_slice(&0.0_f32.to_le_bytes());
    payload[4..8].copy_from_slice(&0.0_f32.to_le_bytes());
    payload[8..12].copy_from_slice(&kd_safe.to_le_bytes());
    pack_canfd_frame(can_id, &payload)
}

/// Encode a Damiao MIT-mode damping-stop frame (`p_des = 0`, `v_des = 0`, `kp = 0`, `kd = kd`, `t_ff = 0`).
pub fn pack_canfd_damiao_damping(node_id: u32, kd: f32) -> [u8; CANFD_FRAME_LEN] {
    let can_id = node_id & 0x7FF;
    let kd_safe = if kd.is_finite() && kd >= 0.0 {
        kd.min(5.0)
    } else {
        3.0
    };
    let p_int: u16 = 0x8000;
    let v_int: u16 = 0x0800;
    let kp_int: u16 = 0x0000;
    let kd_int: u16 = ((kd_safe / 5.0) * 4095.0).round().clamp(0.0, 4095.0) as u16;
    let t_int: u16 = 0x0800;

    let payload: [u8; 8] = [
        (p_int >> 8) as u8,
        (p_int & 0xFF) as u8,
        (v_int >> 4) as u8,
        (((v_int & 0x0F) << 4) | (kp_int >> 8)) as u8,
        (kp_int & 0xFF) as u8,
        (kd_int >> 4) as u8,
        (((kd_int & 0x0F) << 4) | (t_int >> 8)) as u8,
        (t_int & 0xFF) as u8,
    ];
    pack_canfd_frame(can_id, &payload)
}

#[cfg(target_os = "linux")]
pub mod socketcan {
    use super::{pack_canfd_damiao_damping, pack_canfd_odrive_damping, CANFD_FRAME_LEN};
    use std::ffi::CString;

    const AF_CAN: i32 = 29;
    const SOCK_RAW: i32 = 3;
    const CAN_RAW: i32 = 1;
    const SOL_CAN_RAW: i32 = 101;
    const CAN_RAW_FD_FRAMES: i32 = 5;
    const SIOCGIFINDEX: u64 = 0x8933;

    #[repr(C)]
    struct IfReq {
        ifr_name: [u8; 16],
        ifr_ifindex: i32,
        _pad: [u8; 20],
    }

    #[repr(C)]
    struct SockAddrCan {
        can_family: u16,
        can_ifindex: i32,
        rx_id: u32,
        tx_id: u32,
    }

    extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn ioctl(fd: i32, request: u64, ...) -> i32;
        fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const i32, optlen: u32) -> i32;
        fn bind(fd: i32, addr: *const SockAddrCan, addrlen: u32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }

    /// Raw Linux SocketCAN-FD socket wrapper.
    pub struct SocketCanFd {
        fd: i32,
    }

    impl SocketCanFd {
        /// Open and bind a raw CAN-FD socket on `iface` (e.g. `"can0"` or `"vcan0"`).
        pub fn open(iface: &str) -> Result<Self, i32> {
            let c_iface = CString::new(iface).map_err(|_| -1)?;
            let name_bytes = c_iface.as_bytes();
            if name_bytes.is_empty() || name_bytes.len() >= 16 {
                return Err(-1);
            }
            // SAFETY: Standard POSIX `socket(AF_CAN, SOCK_RAW, CAN_RAW)` takes integer constants with no pointers.
            let fd = unsafe { socket(AF_CAN, SOCK_RAW, CAN_RAW) };
            if fd < 0 {
                return Err(fd);
            }
            let enable_fd: i32 = 1;
            // SAFETY: `fd` is a valid open socket fd and `enable_fd` points to an aligned `i32` for `size_of::<i32>()` bytes.
            let rc_opt = unsafe {
                setsockopt(
                    fd,
                    SOL_CAN_RAW,
                    CAN_RAW_FD_FRAMES,
                    &enable_fd as *const i32,
                    core::mem::size_of::<i32>() as u32,
                )
            };
            if rc_opt < 0 {
                // SAFETY: `fd` is a valid open socket fd not yet closed or transferred.
                unsafe { close(fd) };
                return Err(rc_opt);
            }

            let mut ifr = IfReq {
                ifr_name: [0u8; 16],
                ifr_ifindex: 0,
                _pad: [0u8; 20],
            };
            ifr.ifr_name[..name_bytes.len()].copy_from_slice(name_bytes);
            // SAFETY: `fd` is an open CAN socket and `ifr` is a NUL-terminated `IfReq` valid for `SIOCGIFINDEX`.
            let rc_ioctl = unsafe { ioctl(fd, SIOCGIFINDEX, &mut ifr as *mut IfReq) };
            if rc_ioctl < 0 {
                // SAFETY: `fd` is a valid open socket fd not yet closed or transferred.
                unsafe { close(fd) };
                return Err(rc_ioctl);
            }

            let addr = SockAddrCan {
                can_family: AF_CAN as u16,
                can_ifindex: ifr.ifr_ifindex,
                rx_id: 0,
                tx_id: 0,
            };
            // SAFETY: `fd` is an open CAN socket and `addr` is a valid `SockAddrCan` matching the passed size.
            let rc_bind = unsafe {
                bind(
                    fd,
                    &addr as *const SockAddrCan,
                    core::mem::size_of::<SockAddrCan>() as u32,
                )
            };
            if rc_bind < 0 {
                // SAFETY: `fd` is a valid open socket fd not yet closed or transferred.
                unsafe { close(fd) };
                return Err(rc_bind);
            }
            Ok(Self { fd })
        }

        /// Write a 72-byte `canfd_frame` to the SocketCAN interface.
        pub fn write_frame(&self, frame: &[u8; CANFD_FRAME_LEN]) -> bool {
            // SAFETY: `self.fd` is an open SocketCAN fd and `frame` points to `CANFD_FRAME_LEN` readable bytes.
            let n = unsafe {
                write(
                    self.fd,
                    frame.as_ptr().cast::<core::ffi::c_void>(),
                    CANFD_FRAME_LEN,
                )
            };
            n == CANFD_FRAME_LEN as isize
        }
    }

    impl Drop for SocketCanFd {
        fn drop(&mut self) {
            if self.fd >= 0 {
                // SAFETY: `self.fd` is owned uniquely by this `SocketCanFd` and closed once on drop.
                unsafe { close(self.fd) };
            }
        }
    }

    /// Build damping-stop frames for `protocol` (`"odrive"`, `"damiao"`, `"both"`) and `node_ids`.
    pub fn build_damping_frames_for_nodes(
        protocol: &str,
        node_ids: &[u32],
        kd: f32,
    ) -> Vec<[u8; CANFD_FRAME_LEN]> {
        let proto = protocol.trim().to_ascii_lowercase();
        let nodes = if node_ids.is_empty() {
            &[0u32][..]
        } else {
            node_ids
        };
        let mut out = Vec::new();
        for &nid in nodes {
            match proto.as_str() {
                "odrive" => out.push(pack_canfd_odrive_damping(nid, kd)),
                "damiao" => out.push(pack_canfd_damiao_damping(nid, kd)),
                _ => {
                    out.push(pack_canfd_odrive_damping(nid, kd));
                    out.push(pack_canfd_damiao_damping(nid, kd));
                }
            }
        }
        out
    }

    /// Send configurable ODrive/Damiao CAN-FD damping-stop frames over `iface`.
    pub fn send_canfd_damping_burst_nodes(
        iface: &str,
        protocol: &str,
        node_ids: &[u32],
        kd: f32,
        burst: usize,
    ) -> (usize, bool) {
        let Ok(sock) = SocketCanFd::open(iface) else {
            return (0, false);
        };
        let frames = build_damping_frames_for_nodes(protocol, node_ids, kd);
        let mut sent = 0usize;
        for _ in 0..burst.max(1) {
            for f in &frames {
                if sock.write_frame(f) {
                    sent += 1;
                }
            }
        }
        (sent, sent > 0)
    }

    /// Send ODrive + Damiao CAN-FD damping-stop frames over `iface`.
    pub fn send_canfd_damping_burst(iface: &str, kd: f32, burst: usize) -> (usize, bool) {
        send_canfd_damping_burst_nodes(iface, "both", &[0, 1], kd, burst)
    }
}

/// Cross-platform CAN-FD damping-stop frame builder for `protocol` (`odrive|damiao|both`) and `node_ids`.
pub fn build_canfd_damping_frames(
    protocol: &str,
    node_ids: &[u32],
    kd: f32,
) -> Vec<[u8; CANFD_FRAME_LEN]> {
    let proto = protocol.trim().to_ascii_lowercase();
    let nodes = if node_ids.is_empty() {
        &[0u32][..]
    } else {
        node_ids
    };
    let mut out = Vec::new();
    for &nid in nodes {
        match proto.as_str() {
            "odrive" => out.push(pack_canfd_odrive_damping(nid, kd)),
            "damiao" => out.push(pack_canfd_damiao_damping(nid, kd)),
            _ => {
                out.push(pack_canfd_odrive_damping(nid, kd));
                out.push(pack_canfd_damiao_damping(nid, kd));
            }
        }
    }
    out
}

/// Cross-platform configurable CAN-FD damping-stop burst dispatcher (uses SocketCAN on Linux).
pub fn send_canfd_damping_burst_nodes(
    iface: &str,
    protocol: &str,
    node_ids: &[u32],
    kd: f32,
    burst: usize,
) -> (usize, bool) {
    #[cfg(target_os = "linux")]
    {
        socketcan::send_canfd_damping_burst_nodes(iface, protocol, node_ids, kd, burst)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (iface, protocol, node_ids, kd, burst);
        (0, false)
    }
}

/// Cross-platform CAN-FD damping-stop burst dispatcher (uses SocketCAN on Linux).
pub fn send_canfd_damping_burst(iface: &str, kd: f32, burst: usize) -> (usize, bool) {
    send_canfd_damping_burst_nodes(iface, "both", &[0, 1], kd, burst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canfd_frame_matches_linux_struct_layout() {
        let f = pack_canfd_frame(0x123, &[1, 2, 3, 4, 5]);
        assert_eq!(f.len(), 72);
        assert_eq!(u32::from_ne_bytes(f[0..4].try_into().unwrap()), 0x123);
        assert_eq!(f[4], 5);
        assert_eq!(f[5], 0);
        assert_eq!(f[6], 0);
        assert_eq!(f[7], 0);
        assert_eq!(&f[8..13], &[1, 2, 3, 4, 5]);
        assert_eq!(&f[13..72], &[0u8; 59]);
    }

    #[test]
    fn odrive_and_damiao_damping_frames_encode_zero_kp_and_kd() {
        let od = pack_canfd_odrive_damping(3, 2.5);
        let expected_id = (3u32 << 5) | 0x00D;
        assert_eq!(
            u32::from_ne_bytes(od[0..4].try_into().unwrap()),
            expected_id
        );
        assert_eq!(od[4], 12);
        assert_eq!(f32::from_le_bytes(od[8..12].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(od[12..16].try_into().unwrap()), 0.0);
        assert!((f32::from_le_bytes(od[16..20].try_into().unwrap()) - 2.5).abs() < 1e-6);

        let dm = pack_canfd_damiao_damping(7, 2.5);
        assert_eq!(u32::from_ne_bytes(dm[0..4].try_into().unwrap()), 7);
        assert_eq!(dm[4], 8);
        // kp = 0 => byte 11 low nibble (dm[8+3] & 0x0F) == 0 and byte 12 (dm[8+4]) == 0
        assert_eq!(dm[11] & 0x0F, 0);
        assert_eq!(dm[12], 0);
        // kd > 0 => non-zero in dm[13..15]
        let kd_int = ((dm[13] as u16) << 4) | ((dm[14] >> 4) as u16);
        assert!(kd_int > 1000);
    }

    #[test]
    fn configurable_canfd_node_ids_and_protocol_selection() {
        let od_frames = build_canfd_damping_frames("odrive", &[2, 5, 9], 3.0);
        assert_eq!(od_frames.len(), 3);
        assert_eq!(
            u32::from_ne_bytes(od_frames[2][0..4].try_into().unwrap()),
            (9 << 5) | 0x00D
        );

        let dm_frames = build_canfd_damping_frames("damiao", &[4, 8], 2.0);
        assert_eq!(dm_frames.len(), 2);
        assert_eq!(
            u32::from_ne_bytes(dm_frames[1][0..4].try_into().unwrap()),
            8
        );

        let both_frames = build_canfd_damping_frames("both", &[1, 2], 2.0);
        assert_eq!(both_frames.len(), 4);
    }
}
