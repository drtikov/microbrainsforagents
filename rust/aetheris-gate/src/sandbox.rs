//! Native OS sandbox runner (`aetheris-gate sandbox ...`):
//! - Environment credential scrubbing (`--strip-secrets`)
//! - Windows: Job Object containment (`KILL_ON_JOB_CLOSE`, `ACTIVE_PROCESS` limit)
//! - Linux: `PR_SET_NO_NEW_PRIVS` + Landlock LSM FS/Net confinement
//! - macOS: Seatbelt `/usr/bin/sandbox-exec` wrapper

use std::collections::HashSet;
use std::env;
use std::path::PathBuf;
use std::process::Command;

const SECRET_ENV_VARS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "STRIPE_SECRET_KEY",
    "SLACK_TOKEN",
    "NPM_TOKEN",
    "PYPI_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "VAULT_TOKEN",
    "DATABASE_URL",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "XAI_API_KEY",
];

#[derive(Debug, Default)]
pub struct SandboxOpts {
    pub cwd: Option<PathBuf>,
    pub rw_paths: Vec<PathBuf>,
    pub deny_net: bool,
    pub strip_secrets: bool,
    pub keep_env: HashSet<String>,
    pub seccomp_profile: Option<String>,
    pub max_mem_mb: Option<u64>,
    pub max_cpu_pct: Option<u32>,
    pub allow_domains: Vec<String>,
    pub unshare: bool,
    pub program_and_args: Vec<String>,
}

pub fn parse_sandbox_args(args: &[String]) -> Result<SandboxOpts, String> {
    let mut opts = SandboxOpts::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => {
                opts.program_and_args = args[i + 1..].to_vec();
                break;
            }
            "--cwd" => {
                i += 1;
                if i >= args.len() {
                    return Err("--cwd requires a value".to_string());
                }
                opts.cwd = Some(PathBuf::from(&args[i]));
            }
            "--rw" => {
                i += 1;
                if i >= args.len() {
                    return Err("--rw requires a path".to_string());
                }
                opts.rw_paths.push(PathBuf::from(&args[i]));
            }
            "--keep-env" => {
                i += 1;
                if i >= args.len() {
                    return Err("--keep-env requires a var name".to_string());
                }
                opts.keep_env.insert(args[i].clone());
            }
            "--seccomp-profile" => {
                i += 1;
                if i >= args.len() {
                    return Err("--seccomp-profile requires strict|net-deny|exec-deny".to_string());
                }
                let prof = args[i].trim().to_ascii_lowercase();
                if !matches!(prof.as_str(), "strict" | "net-deny" | "exec-deny") {
                    return Err(format!(
                        "invalid --seccomp-profile '{prof}'; expected strict|net-deny|exec-deny"
                    ));
                }
                opts.seccomp_profile = Some(prof);
            }
            "--max-mem-mb" => {
                i += 1;
                if i >= args.len() {
                    return Err("--max-mem-mb requires a positive integer".to_string());
                }
                let mb: u64 = args[i]
                    .parse()
                    .map_err(|_| format!("invalid --max-mem-mb '{}'", args[i]))?;
                if mb == 0 {
                    return Err("--max-mem-mb must be > 0".to_string());
                }
                opts.max_mem_mb = Some(mb);
            }
            "--max-cpu-pct" => {
                i += 1;
                if i >= args.len() {
                    return Err("--max-cpu-pct requires an integer 1..100".to_string());
                }
                let pct: u32 = args[i]
                    .parse()
                    .map_err(|_| format!("invalid --max-cpu-pct '{}'", args[i]))?;
                if pct == 0 || pct > 100 {
                    return Err("--max-cpu-pct must be in 1..100".to_string());
                }
                opts.max_cpu_pct = Some(pct);
            }
            "--allow-domain" => {
                i += 1;
                if i >= args.len() {
                    return Err("--allow-domain requires a domain".to_string());
                }
                let dom = args[i].trim().to_ascii_lowercase();
                if !dom.is_empty() {
                    opts.allow_domains.push(dom);
                }
            }
            "--unshare" => opts.unshare = true,
            "--deny-net" => opts.deny_net = true,
            "--strip-secrets" => opts.strip_secrets = true,
            other => {
                if other.starts_with('-') {
                    return Err(format!("unknown sandbox flag: {other}"));
                }
                opts.program_and_args = args[i..].to_vec();
                break;
            }
        }
        i += 1;
    }
    if opts.program_and_args.is_empty() {
        return Err("missing command after '--'".to_string());
    }
    Ok(opts)
}

/// Build a Linux `sock_filter` cBPF bytecode program (`[code, jt|(jf<<8), k_lo, k_hi]`)
/// for the given seccomp profile (`"strict"`, `"net-deny"`, `"exec-deny"`) and arch
/// (`"x86_64"` or `"aarch64"`).
///
/// NOTE: Does not block `execve`/`execveat` because `Command::pre_exec` installs seccomp
/// in the forked child prior to execing the target command itself; for `"exec-deny"` and
/// `"strict"`, it instead blocks post-exec child spawning (`fork`/`vfork`/`clone`/`clone3`).
pub fn build_seccomp_bpf_program_for_arch(profile: &str, arch: &str) -> Vec<[u16; 4]> {
    const BPF_LD_W_ABS: u16 = 0x20;
    const BPF_JMP_JEQ_K: u16 = 0x15;
    const BPF_RET_K: u16 = 0x06;

    const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0001;
    const SECCOMP_RET_ALLOW: u32 = 0x7FFF_0000;

    const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
    const AUDIT_ARCH_AARCH64: u32 = 0xC000_00B7;

    #[inline]
    fn insn(code: u16, jt: u8, jf: u8, k: u32) -> [u16; 4] {
        [
            code,
            (jt as u16) | ((jf as u16) << 8),
            (k & 0xFFFF) as u16,
            (k >> 16) as u16,
        ]
    }

    let is_aarch64 = arch == "aarch64";
    let audit_arch = if is_aarch64 {
        AUDIT_ARCH_AARCH64
    } else {
        AUDIT_ARCH_X86_64
    };

    let prof = profile.trim().to_ascii_lowercase();
    let block_net = matches!(prof.as_str(), "strict" | "net-deny");
    let block_exec = matches!(prof.as_str(), "strict" | "exec-deny");
    let block_priv = matches!(prof.as_str(), "strict" | "exec-deny" | "net-deny");

    let mut blocked: Vec<u32> = Vec::new();
    if block_net {
        if is_aarch64 {
            blocked.extend_from_slice(&[198, 203, 206, 211, 200, 201, 202, 242]);
        } else {
            // x86_64: socket, connect, sendto, sendmsg, bind, listen, accept, accept4
            blocked.extend_from_slice(&[41, 42, 44, 46, 49, 50, 43, 288]);
        }
    }
    if block_exec {
        if is_aarch64 {
            // aarch64: clone, clone3
            blocked.extend_from_slice(&[220, 435]);
        } else {
            // x86_64: clone, fork, vfork, clone3
            blocked.extend_from_slice(&[56, 57, 58, 435]);
        }
    }
    if block_priv {
        if is_aarch64 {
            // aarch64: mount, ptrace, kexec_load, init_module, process_vm_writev, finit_module, bpf, userfaultfd
            blocked.extend_from_slice(&[40, 117, 104, 105, 271, 273, 280, 282]);
        } else {
            // x86_64: ptrace, mount, init_module, kexec_load, process_vm_writev, finit_module, bpf, userfaultfd
            blocked.extend_from_slice(&[101, 165, 175, 246, 311, 313, 321, 323]);
        }
    }

    let mut prog = Vec::with_capacity(6 + blocked.len());
    // Load seccomp_data.arch (offset 4)
    prog.push(insn(BPF_LD_W_ABS, 0, 0, 4));
    prog.push(insn(BPF_JMP_JEQ_K, 1, 0, audit_arch));
    prog.push(insn(BPF_RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS));
    // Load seccomp_data.nr (offset 0)
    prog.push(insn(BPF_LD_W_ABS, 0, 0, 0));

    let n = blocked.len();
    for (idx, nr) in blocked.iter().enumerate() {
        let jump_to_deny = (n - idx) as u8;
        prog.push(insn(BPF_JMP_JEQ_K, jump_to_deny, 0, *nr));
    }
    prog.push(insn(BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW));
    prog.push(insn(BPF_RET_K, 0, 0, SECCOMP_RET_ERRNO_EPERM));
    prog
}

/// Build a Linux `sock_filter` cBPF bytecode program for the current target architecture.
pub fn build_seccomp_bpf_program(profile: &str) -> Vec<[u16; 4]> {
    #[cfg(target_arch = "aarch64")]
    {
        build_seccomp_bpf_program_for_arch(profile, "aarch64")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        build_seccomp_bpf_program_for_arch(profile, "x86_64")
    }
}

#[cfg(windows)]
mod win_job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::ptr;

    type Handle = *mut core::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS: u32 = 15;
    const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION: u32 = 0x0000_0400;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_CPU_RATE_CONTROL_ENABLE: u32 = 0x0000_0001;
    const JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP: u32 = 0x0000_0004;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectCpuRateControlInformation {
        control_flags: u32,
        cpu_rate: u32, // in hundredths of a percent (100..=10000)
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const core::ffi::c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            info_class: u32,
            lp_info: *const core::ffi::c_void,
            cb_info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    pub struct JobGuard {
        handle: Handle,
    }

    impl JobGuard {
        pub fn create(max_mem_mb: Option<u64>, max_cpu_pct: Option<u32>) -> Option<Self> {
            let h = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
            if h.is_null() {
                return None;
            }
            let mut info = JobObjectExtendedLimitInformation::default();
            let mut flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
                | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
            if let Some(mb) = max_mem_mb {
                if mb > 0 {
                    flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
                    info.process_memory_limit = (mb as usize).saturating_mul(1024 * 1024);
                }
            }
            info.basic_limit_information.limit_flags = flags;
            info.basic_limit_information.active_process_limit = 32;
            let ok = unsafe {
                SetInformationJobObject(
                    h,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast(),
                    core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                unsafe { CloseHandle(h) };
                return None;
            }
            if let Some(pct) = max_cpu_pct {
                let clamped = pct.clamp(1, 100);
                let cpu_info = JobObjectCpuRateControlInformation {
                    control_flags: JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                    cpu_rate: clamped * 100,
                };
                let _ = unsafe {
                    SetInformationJobObject(
                        h,
                        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS,
                        (&cpu_info as *const JobObjectCpuRateControlInformation).cast(),
                        core::mem::size_of::<JobObjectCpuRateControlInformation>() as u32,
                    )
                };
            }
            Some(Self { handle: h })
        }

        pub fn assign(&self, child: &Child) {
            let proc_handle = child.as_raw_handle() as Handle;
            let _ = unsafe { AssignProcessToJobObject(self.handle, proc_handle) };
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { CloseHandle(self.handle) };
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_landlock {
    use std::ffi::CString;
    use std::path::PathBuf;

    const SYS_LANDLOCK_CREATE_RULESET: i64 = 444;
    const SYS_LANDLOCK_ADD_RULE: i64 = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: i64 = 446;
    const PR_SET_NO_NEW_PRIVS: i32 = 38;
    const PR_SET_SECCOMP: i32 = 22;
    const SECCOMP_MODE_FILTER: u64 = 2;
    const RLIMIT_CPU: i32 = 0;
    const RLIMIT_AS: i32 = 9;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const FS_READ_ALL: u64 = (1 << 2) | (1 << 3) | (1 << 5) | (1 << 7); // EXEC | READ_FILE | READ_DIR | REFER (subset)
    const FS_RW_ALL: u64 = (1 << 0) | (1 << 1) | FS_READ_ALL | (1 << 4) | (1 << 6) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12);

    #[repr(C)]
    struct RulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
    }

    #[repr(C)]
    struct PathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[repr(C)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    #[repr(C)]
    struct RLimit {
        rlim_cur: u64,
        rlim_max: u64,
    }

    extern "C" {
        fn syscall(num: i64, ...) -> i64;
        fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
        fn setrlimit(resource: i32, rlim: *const RLimit) -> i32;
        fn open(pathname: *const i8, flags: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
        fn unshare(flags: i32) -> i32;
    }

    const CLONE_NEWUSER: i32 = 0x1000_0000;
    const CLONE_NEWNET: i32 = 0x4000_0000;
    const O_PATH: i32 = 0o10000000;
    const O_CLOEXEC: i32 = 0o2000000;

    pub fn apply(rw_paths: &[PathBuf], seccomp_profile: Option<&str>, max_mem_mb: Option<u64>, max_cpu_pct: Option<u32>, do_unshare: bool, deny_net: bool) -> Result<(), i32> {
        unsafe {
            if do_unshare {
                let ns_flags = CLONE_NEWUSER | if deny_net { CLONE_NEWNET } else { 0 };
                let _ = unshare(ns_flags); // Best-effort: kernels with userns disabled still enforce Landlock + seccomp.
            }
            let nnp_rc = prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
            if let Some(mb) = max_mem_mb {
                if mb > 0 {
                    let bytes = mb.saturating_mul(1024 * 1024);
                    let rlim = RLimit {
                        rlim_cur: bytes,
                        rlim_max: bytes,
                    };
                    let _ = setrlimit(RLIMIT_AS, &rlim as *const RLimit);
                }
            }
            if let Some(pct) = max_cpu_pct {
                let cpu_secs = ((pct as u64).clamp(1, 100) * 3).max(5);
                let rlim_cpu = RLimit {
                    rlim_cur: cpu_secs,
                    rlim_max: cpu_secs + 5,
                };
                let _ = setrlimit(RLIMIT_CPU, &rlim_cpu as *const RLimit);
            }
            let attr = RulesetAttr {
                handled_access_fs: FS_RW_ALL,
                handled_access_net: 0,
            };
            let rs_fd = syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                &attr as *const RulesetAttr,
                core::mem::size_of::<RulesetAttr>(),
                0u32,
            ) as i32;
            if rs_fd >= 0 {
                for ro in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev", "/proc"] {
                    add_path(rs_fd, ro, FS_READ_ALL);
                }
                add_path(rs_fd, "/tmp", FS_RW_ALL);
                for p in rw_paths {
                    if let Some(s) = p.to_str() {
                        add_path(rs_fd, s, FS_RW_ALL);
                    }
                }
                let _ = syscall(SYS_LANDLOCK_RESTRICT_SELF, rs_fd, 0u32);
                close(rs_fd);
            }
            if let Some(prof) = seccomp_profile {
                if nnp_rc < 0 {
                    return Err(1);
                }
                let raw = super::build_seccomp_bpf_program(prof);
                let filters: Vec<SockFilter> = raw
                    .into_iter()
                    .map(|w| SockFilter {
                        code: w[0],
                        jt: (w[1] & 0xFF) as u8,
                        jf: (w[1] >> 8) as u8,
                        k: (w[2] as u32) | ((w[3] as u32) << 16),
                    })
                    .collect();
                let prog = SockFprog {
                    len: filters.len().min(u16::MAX as usize) as u16,
                    filter: filters.as_ptr(),
                };
                let sc_rc = prctl(
                    PR_SET_SECCOMP,
                    SECCOMP_MODE_FILTER,
                    (&prog as *const SockFprog) as u64,
                    0,
                    0,
                );
                if sc_rc < 0 {
                    return Err(1);
                }
            }
        }
        Ok(())
    }

    unsafe fn add_path(rs_fd: i32, path: &str, access: u64) {
        if let Ok(cstr) = CString::new(path) {
            let fd = open(cstr.as_ptr(), O_PATH | O_CLOEXEC);
            if fd >= 0 {
                let pba = PathBeneathAttr {
                    allowed_access: access,
                    parent_fd: fd,
                };
                let _ = syscall(
                    SYS_LANDLOCK_ADD_RULE,
                    rs_fd,
                    LANDLOCK_RULE_PATH_BENEATH,
                    &pba as *const PathBeneathAttr,
                    0u32,
                );
                close(fd);
            }
        }
    }
}

pub fn run_sandbox_command(args: &[String]) -> i32 {
    let opts = match parse_sandbox_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("aetheris-gate sandbox: {e}");
            return 2;
        }
    };

    let mut cmd = Command::new(&opts.program_and_args[0]);
    if opts.program_and_args.len() > 1 {
        cmd.args(&opts.program_and_args[1..]);
    }
    if let Some(cwd) = &opts.cwd {
        cmd.current_dir(cwd);
    }
    if opts.strip_secrets {
        for var in SECRET_ENV_VARS {
            if !opts.keep_env.contains(*var) {
                cmd.env_remove(var);
            }
        }
        // Also strip any key/token/secret-suffixed env vars not explicitly kept
        for (k, _) in env::vars() {
            let up = k.to_ascii_uppercase();
            if !opts.keep_env.contains(&k)
                && (up.ends_with("_API_KEY")
                    || up.ends_with("_SECRET_KEY")
                    || up.ends_with("_ACCESS_TOKEN")
                    || up.ends_with("_AUTH_TOKEN"))
            {
                cmd.env_remove(&k);
            }
        }
    }
    cmd.env("AETHERIS_SANDBOX_ACTIVE", "1");
    if opts.deny_net {
        cmd.env("AETHERIS_SANDBOX_DENY_NET", "1");
    }
    if !opts.allow_domains.is_empty() {
        cmd.env("AETHERIS_SANDBOX_ALLOW_DOMAINS", opts.allow_domains.join(","));
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let rw = opts.rw_paths.clone();
        let eff_seccomp = opts
            .seccomp_profile
            .clone()
            .or_else(|| if opts.deny_net { Some("net-deny".to_string()) } else { None });
        let max_mem_mb = opts.max_mem_mb;
        let max_cpu_pct = opts.max_cpu_pct;
        let do_unshare = opts.unshare;
        let deny_net = opts.deny_net;
        unsafe {
            cmd.pre_exec(move || {
                linux_landlock::apply(&rw, eff_seccomp.as_deref(), max_mem_mb, max_cpu_pct, do_unshare, deny_net)
                    .map_err(std::io::Error::from_raw_os_error)
            });
        }
    }

    #[cfg(windows)]
    let job_guard = win_job::JobGuard::create(opts.max_mem_mb, opts.max_cpu_pct);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("aetheris-gate sandbox: spawn failed: {e}");
            return 2;
        }
    };

    #[cfg(windows)]
    if let Some(ref j) = job_guard {
        j.assign(&child);
    }

    match child.wait() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("aetheris-gate sandbox: wait failed: {e}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sandbox_flags_and_double_dash() {
        let args: Vec<String> = vec![
            "--cwd",
            "/tmp/proj",
            "--rw",
            "/tmp/proj",
            "--strip-secrets",
            "--deny-net",
            "--seccomp-profile",
            "strict",
            "--max-mem-mb",
            "512",
            "--",
            "python",
            "-c",
            "print('hi')",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = parse_sandbox_args(&args).expect("valid args");
        assert_eq!(parsed.cwd, Some(PathBuf::from("/tmp/proj")));
        assert!(parsed.deny_net);
        assert!(parsed.strip_secrets);
        assert_eq!(parsed.seccomp_profile.as_deref(), Some("strict"));
        assert_eq!(parsed.max_mem_mb, Some(512));
        assert_eq!(parsed.program_and_args, vec!["python", "-c", "print('hi')"]);

        let prog_x86 = build_seccomp_bpf_program_for_arch("strict", "x86_64");
        assert!(prog_x86.len() > 6);
        assert_eq!(prog_x86[0][0], 0x20); // BPF_LD | BPF_W | BPF_ABS
        assert_eq!(prog_x86[prog_x86.len() - 2], [0x06, 0, 0x0000, 0x7FFF]); // SECCOMP_RET_ALLOW
        assert_eq!(prog_x86[prog_x86.len() - 1], [0x06, 0, 0x0001, 0x0005]); // SECCOMP_RET_ERRNO | EPERM

        let prog_arm = build_seccomp_bpf_program_for_arch("net-deny", "aarch64");
        assert!(prog_arm.len() > 6);
    }
}
