//! `aetheris-kernel`: Native Rust JSON-RPC 2.0 security microkernel daemon.
//!
//! Binds a loopback `TcpListener` (and optional Unix domain socket `--uds`) and
//! atomically publishes `<state_dir>/aetheris_kernel.json` for `MicrokernelClient`.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use aetheris_gate::ipc::resolve_state_dir;
use aetheris_gate::json::{obj, to_json_string, JsonValue};
use aetheris_gate::microkernel::MicrokernelState;

const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;
const MAX_CONCURRENT_CONNS: usize = 32;
const IO_TIMEOUT_SECS: u64 = 10;

struct ConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn print_help() {
    println!(
        "aetheris-kernel - Native Aetheris Microbrains JSON-RPC 2.0 microkernel daemon\n\n\
         USAGE:\n\
         \taetheris-kernel [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--port <u16>           Loopback TCP port to bind (default: 0 for ephemeral)\n\
         \t--uds <path>           Optional Unix domain socket path (Unix only)\n\
         \t--state-dir <path>     State directory for aetheris_kernel.json\n\
         \t--wal <path>           Hash-chained WAL path (default: <state_dir>/aetheris_kernel_wal.jsonl)\n\
         \t--no-wal               Disable WAL persistence (in-memory only)\n\
         \t--auth <token>         Shared auth token required on each JSON-RPC request (prefer --auth-file or AETHERIS_KERNEL_AUTH)\n\
         \t--auth-file <path>     Read shared auth token from file (avoids /proc/cmdline exposure)\n\
         \t--max-requests <usize> Exit cleanly after serving N requests (0 = unlimited)\n\
         \t-h, --help             Print this help message"
    );
}

fn os_random_bytes(out: &mut [u8]) -> bool {
    #[cfg(unix)]
    {
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            if f.read_exact(out).is_ok() {
                return true;
            }
        }
        false
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        // SAFETY: `out` is a valid mutable slice of `out.len()` bytes (`out.len() <= u32::MAX` for 16-byte token).
        let status = unsafe {
            BCryptGenRandom(
                core::ptr::null_mut(),
                out.as_mut_ptr(),
                out.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        status == 0
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = out;
        false
    }
}

fn generate_auth_token() -> String {
    let mut entropy = [0u8; 16];
    if !os_random_bytes(&mut entropy) {
        eprintln!(
            "aetheris-kernel: fatal: OS CSPRNG unavailable; refusing weak fallback auth token"
        );
        std::process::exit(2);
    }
    let mut hex = String::with_capacity(32);
    for b in entropy {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

fn set_owner_only_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn atomic_write_state_file(state_dir: &Path, payload: &str) -> std::io::Result<PathBuf> {
    fs::create_dir_all(state_dir)?;
    let target = state_dir.join("aetheris_kernel.json");
    let tmp = state_dir.join(format!(".aetheris_kernel.{}.tmp", std::process::id()));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        set_owner_only_perms(&tmp);
        f.write_all(payload.as_bytes())?;
        f.write_all(b"\n")?;
        f.flush()?;
    }
    fs::rename(&tmp, &target)?;
    set_owner_only_perms(&target);
    Ok(target)
}

fn handle_stream<S: Read + Write>(
    mut stream: S,
    state: &Arc<Mutex<MicrokernelState>>,
    auth: &str,
    served: &Arc<AtomicUsize>,
    max_requests: usize,
    shutdown: &Arc<AtomicBool>,
) {
    let mut line = String::new();
    let mut reader = BufReader::new(&mut stream);
    loop {
        line.clear();
        let read_res = (&mut reader)
            .take((MAX_RPC_LINE_BYTES + 1) as u64)
            .read_line(&mut line);
        match read_res {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.len() > MAX_RPC_LINE_BYTES {
            let err_resp = to_json_string(&obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_string())),
                ("id", JsonValue::Null),
                (
                    "error",
                    obj(vec![
                        ("code", JsonValue::Number(-32600.0)),
                        ("message", JsonValue::Str("request_too_large".to_string())),
                    ]),
                ),
            ]));
            let writer = reader.get_mut();
            let _ = writer.write_all(err_resp.as_bytes());
            let _ = writer.write_all(b"\n");
            let _ = writer.flush();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = {
            let mut guard = match state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.handle_json_rpc_line(trimmed, auth)
        };
        let writer = reader.get_mut();
        if writer.write_all(resp.as_bytes()).is_err()
            || writer.write_all(b"\n").is_err()
            || writer.flush().is_err()
        {
            break;
        }
        let total = served.fetch_add(1, Ordering::AcqRel) + 1;
        if max_requests > 0 && total >= max_requests {
            shutdown.store(true, Ordering::Release);
            break;
        }
    }
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut port: u16 = 0;
    let mut uds_path: Option<PathBuf> = None;
    let mut state_dir: Option<PathBuf> = None;
    let mut wal_opt: Option<PathBuf> = None;
    let mut no_wal = false;
    let mut auth_opt: Option<String> = None;
    let mut auth_file_opt: Option<PathBuf> = None;
    let mut max_requests: usize = 0;

    let mut i = 0usize;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            "--port" if i + 1 < raw_args.len() => {
                port = match raw_args[i + 1].parse::<u16>() {
                    Ok(p) => p,
                    Err(_) => {
                        eprintln!("aetheris-kernel: invalid --port '{}'", raw_args[i + 1]);
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            "--uds" if i + 1 < raw_args.len() => {
                uds_path = Some(PathBuf::from(&raw_args[i + 1]));
                i += 2;
            }
            "--state-dir" if i + 1 < raw_args.len() => {
                state_dir = Some(PathBuf::from(&raw_args[i + 1]));
                i += 2;
            }
            "--wal" if i + 1 < raw_args.len() => {
                wal_opt = Some(PathBuf::from(&raw_args[i + 1]));
                i += 2;
            }
            "--no-wal" => {
                no_wal = true;
                i += 1;
            }
            "--auth" if i + 1 < raw_args.len() => {
                auth_opt = Some(raw_args[i + 1].clone());
                i += 2;
            }
            "--auth-file" if i + 1 < raw_args.len() => {
                auth_file_opt = Some(PathBuf::from(&raw_args[i + 1]));
                i += 2;
            }
            "--max-requests" if i + 1 < raw_args.len() => {
                max_requests = match raw_args[i + 1].parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!(
                            "aetheris-kernel: invalid --max-requests '{}'",
                            raw_args[i + 1]
                        );
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            other => {
                eprintln!("aetheris-kernel: unknown argument '{other}'");
                std::process::exit(2);
            }
        }
    }

    #[cfg(not(unix))]
    if uds_path.is_some() {
        eprintln!("aetheris-kernel: --uds is only supported on Unix; using loopback TCP");
    }

    let resolved_state_dir = state_dir.unwrap_or_else(resolve_state_dir);
    let auth = if let Some(ref af_path) = auth_file_opt {
        match fs::read_to_string(af_path) {
            Ok(raw_tok) => {
                let trimmed = raw_tok.trim().to_string();
                if trimmed.len() < 16 {
                    eprintln!("aetheris-kernel: fatal: --auth-file token must be at least 16 bytes");
                    std::process::exit(2);
                }
                trimmed
            }
            Err(e) => {
                eprintln!(
                    "aetheris-kernel: fatal: failed to read --auth-file {}: {e}",
                    af_path.display()
                );
                std::process::exit(2);
            }
        }
    } else if let Some(tok) = auth_opt {
        eprintln!("aetheris-kernel: warning: --auth exposes token in /proc/cmdline; prefer --auth-file <path> or AETHERIS_KERNEL_AUTH");
        tok
    } else if let Ok(env_tok) = std::env::var("AETHERIS_KERNEL_AUTH") {
        std::env::remove_var("AETHERIS_KERNEL_AUTH");
        let trimmed = env_tok.trim().to_string();
        if trimmed.is_empty() {
            generate_auth_token()
        } else if trimmed.len() < 16 {
            eprintln!("aetheris-kernel: fatal: AETHERIS_KERNEL_AUTH must be at least 16 bytes");
            std::process::exit(2);
        } else {
            trimmed
        }
    } else {
        generate_auth_token()
    };
    let root_secret = std::env::var("AETHERIS_CAPABILITY_SECRET").unwrap_or_default();

    let tcp_listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("aetheris-kernel: failed to bind 127.0.0.1:{port}: {e}");
            std::process::exit(1);
        }
    };
    let bound_port = match tcp_listener.local_addr() {
        Ok(addr) => addr.port(),
        Err(e) => {
            eprintln!("aetheris-kernel: failed to inspect local_addr: {e}");
            std::process::exit(1);
        }
    };

    #[cfg(unix)]
    let uds_listener_opt = if let Some(ref upath) = uds_path {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        if let Some(parent) = upath.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    eprintln!(
                        "aetheris-kernel: failed to create UDS parent dir {}: {e}",
                        parent.display()
                    );
                    std::process::exit(1);
                }
                match fs::symlink_metadata(parent) {
                    Ok(pmeta) => {
                        if !pmeta.file_type().is_dir() || pmeta.file_type().is_symlink() {
                            eprintln!(
                                "aetheris-kernel: refusing UDS bind in non-directory or symlink parent {}",
                                parent.display()
                            );
                            std::process::exit(1);
                        }
                        let mode = pmeta.mode();
                        if (mode & 0o002) != 0 && (mode & 0o1000) == 0 {
                            eprintln!(
                                "aetheris-kernel: refusing UDS bind in world-writable non-sticky dir {}",
                                parent.display()
                            );
                            std::process::exit(1);
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "aetheris-kernel: failed to stat UDS parent dir {}: {e}",
                            parent.display()
                        );
                        std::process::exit(1);
                    }
                }
            }
        }
        if let Ok(existing_meta) = fs::symlink_metadata(upath) {
            if existing_meta.file_type().is_symlink() || !existing_meta.file_type().is_socket() {
                eprintln!(
                    "aetheris-kernel: refusing to unlink non-socket or symlink at {}",
                    upath.display()
                );
                std::process::exit(1);
            }
            if let Err(e) = fs::remove_file(upath) {
                eprintln!(
                    "aetheris-kernel: failed to remove stale UDS {}: {e}",
                    upath.display()
                );
                std::process::exit(1);
            }
        }
        match std::os::unix::net::UnixListener::bind(upath) {
            Ok(ul) => {
                set_owner_only_perms(upath);
                Some(ul)
            }
            Err(e) => {
                eprintln!(
                    "aetheris-kernel: failed to bind UDS {}: {e}",
                    upath.display()
                );
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let socket_path_json = if cfg!(unix) {
        match &uds_path {
            Some(p) => JsonValue::Str(p.to_string_lossy().to_string()),
            None => JsonValue::Null,
        }
    } else {
        JsonValue::Null
    };

    let state_payload = to_json_string(&obj(vec![
        ("port", JsonValue::Number(bound_port as f64)),
        ("socket_path", socket_path_json),
        ("pid", JsonValue::Number(std::process::id() as f64)),
        ("auth", JsonValue::Str(auth.clone())),
        ("version", JsonValue::Number(1.0)),
    ]));

    let state_file_path = match atomic_write_state_file(&resolved_state_dir, &state_payload) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("aetheris-kernel: failed to write state file: {e}");
            std::process::exit(1);
        }
    };

    let effective_wal = if no_wal {
        None
    } else {
        Some(wal_opt.unwrap_or_else(|| resolved_state_dir.join("aetheris_kernel_wal.jsonl")))
    };
    let kernel_state = Arc::new(Mutex::new(MicrokernelState::with_wal(
        root_secret,
        effective_wal,
    )));
    let served = Arc::new(AtomicUsize::new(0));
    let shutdown = Arc::new(AtomicBool::new(false));
    let active_conns = Arc::new(AtomicUsize::new(0));
    let workers: Arc<Mutex<Vec<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

    #[cfg(unix)]
    let uds_thread = uds_listener_opt.map(|ul| {
        let _ = ul.set_nonblocking(true);
        let st = Arc::clone(&kernel_state);
        let auth_c = auth.clone();
        let served_c = Arc::clone(&served);
        let shut_c = Arc::clone(&shutdown);
        let active_c = Arc::clone(&active_conns);
        let workers_c = Arc::clone(&workers);
        thread::spawn(move || {
            while !shut_c.load(Ordering::Acquire) {
                match ul.accept() {
                    Ok((stream, _)) => {
                        let prev = active_c.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CONNS {
                            active_c.fetch_sub(1, Ordering::AcqRel);
                            drop(stream);
                            continue;
                        }
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(IO_TIMEOUT_SECS)));
                        let _ =
                            stream.set_write_timeout(Some(Duration::from_secs(IO_TIMEOUT_SECS)));
                        let st_w = Arc::clone(&st);
                        let auth_w = auth_c.clone();
                        let served_w = Arc::clone(&served_c);
                        let shut_w = Arc::clone(&shut_c);
                        let guard = ConnGuard {
                            counter: Arc::clone(&active_c),
                        };
                        let h = thread::spawn(move || {
                            let _conn_guard = guard;
                            handle_stream(stream, &st_w, &auth_w, &served_w, max_requests, &shut_w);
                        });
                        if let Ok(mut w) = workers_c.lock() {
                            w.retain(|jh| !jh.is_finished());
                            w.push(h);
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        })
    });

    // Always non-blocking on TCP accept loop so shutdown flag set by worker threads is observed quickly.
    let _ = tcp_listener.set_nonblocking(true);

    while !shutdown.load(Ordering::Acquire) {
        match tcp_listener.accept() {
            Ok((stream, _)) => {
                let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNS {
                    active_conns.fetch_sub(1, Ordering::AcqRel);
                    drop(stream);
                    continue;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(IO_TIMEOUT_SECS)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(IO_TIMEOUT_SECS)));
                let st_w = Arc::clone(&kernel_state);
                let auth_w = auth.clone();
                let served_w = Arc::clone(&served);
                let shut_w = Arc::clone(&shutdown);
                let guard = ConnGuard {
                    counter: Arc::clone(&active_conns),
                };
                let h = thread::spawn(move || {
                    let _conn_guard = guard;
                    handle_stream(stream, &st_w, &auth_w, &served_w, max_requests, &shut_w);
                });
                if let Ok(mut w) = workers.lock() {
                    w.retain(|jh| !jh.is_finished());
                    w.push(h);
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break,
        }
    }

    if let Ok(mut w) = workers.lock() {
        for h in w.drain(..) {
            let _ = h.join();
        }
    }
    #[cfg(unix)]
    if let Some(h) = uds_thread {
        let _ = h.join();
    }
    #[cfg(unix)]
    if let Some(ref upath) = uds_path {
        let _ = fs::remove_file(upath);
    }
    let _ = fs::remove_file(&state_file_path);
}
