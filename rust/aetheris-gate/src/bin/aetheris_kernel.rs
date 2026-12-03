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
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aetheris_gate::ipc::resolve_state_dir;
use aetheris_gate::json::{obj, to_json_string, JsonValue};
use aetheris_gate::microkernel::MicrokernelState;

fn print_help() {
    println!(
        "aetheris-kernel - Native Aetheris Microbrains JSON-RPC 2.0 microkernel daemon\n\n\
         USAGE:\n\
         \taetheris-kernel [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--port <u16>           Loopback TCP port to bind (default: 0 for ephemeral)\n\
         \t--uds <path>           Optional Unix domain socket path (Unix only)\n\
         \t--state-dir <path>     State directory for aetheris_kernel.json\n\
         \t--auth <token>         Shared auth token required on each JSON-RPC request\n\
         \t--max-requests <usize> Exit cleanly after serving N requests (0 = unlimited)\n\
         \t-h, --help             Print this help message"
    );
}

fn generate_auth_token() -> String {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let stack_addr = (&pid as *const u128) as u128;
    let mixed = ns ^ (pid << 48) ^ (stack_addr.rotate_left(17));
    format!("{:032x}", mixed)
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
        f.write_all(payload.as_bytes())?;
        f.write_all(b"\n")?;
        f.flush()?;
    }
    fs::rename(&tmp, &target)?;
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
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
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
    let mut auth_opt: Option<String> = None;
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
            "--auth" if i + 1 < raw_args.len() => {
                auth_opt = Some(raw_args[i + 1].clone());
                i += 2;
            }
            "--max-requests" if i + 1 < raw_args.len() => {
                max_requests = match raw_args[i + 1].parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("aetheris-kernel: invalid --max-requests '{}'", raw_args[i + 1]);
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

    let resolved_state_dir = state_dir.unwrap_or_else(resolve_state_dir);
    let auth = auth_opt.unwrap_or_else(generate_auth_token);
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
        if let Some(parent) = upath.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::remove_file(upath);
        match std::os::unix::net::UnixListener::bind(upath) {
            Ok(ul) => Some(ul),
            Err(e) => {
                eprintln!("aetheris-kernel: failed to bind UDS {}: {e}", upath.display());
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

    let kernel_state = Arc::new(Mutex::new(MicrokernelState::new(root_secret)));
    let served = Arc::new(AtomicUsize::new(0));
    let shutdown = Arc::new(AtomicBool::new(false));

    #[cfg(unix)]
    let uds_thread = uds_listener_opt.map(|ul| {
        let _ = ul.set_nonblocking(true);
        let st = Arc::clone(&kernel_state);
        let auth_c = auth.clone();
        let served_c = Arc::clone(&served);
        let shut_c = Arc::clone(&shutdown);
        thread::spawn(move || {
            while !shut_c.load(Ordering::Acquire) {
                match ul.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_stream(stream, &st, &auth_c, &served_c, max_requests, &shut_c);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        })
    });

    if max_requests > 0 {
        let _ = tcp_listener.set_nonblocking(true);
    }

    while !shutdown.load(Ordering::Acquire) {
        match tcp_listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                handle_stream(
                    stream,
                    &kernel_state,
                    &auth,
                    &served,
                    max_requests,
                    &shutdown,
                );
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break,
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
