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
    pub win_ui_restrict: bool,
    pub win_appcontainer: bool,
    pub allow_degraded_sandbox: bool,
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
            "--win-ui-restrict" => opts.win_ui_restrict = true,
            "--win-appcontainer" => opts.win_appcontainer = true,
            "--deny-net" => opts.deny_net = true,
            "--strip-secrets" => opts.strip_secrets = true,
            "--allow-no-landlock" | "--allow-degraded-sandbox" => {
                opts.allow_degraded_sandbox = true
            }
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
            // aarch64: socket, bind, listen, accept, connect, sendto, sendmsg, accept4, recvmmsg, sendmmsg, io_uring_*
            blocked.extend_from_slice(&[
                198, 200, 201, 202, 203, 206, 211, 242, 243, 269, 425, 426, 427,
            ]);
        } else {
            // x86_64: socket, connect, accept, sendto, sendmsg, bind, listen, accept4, recvmmsg, sendmmsg, io_uring_*
            blocked.extend_from_slice(&[41, 42, 43, 44, 46, 49, 50, 288, 299, 307, 425, 426, 427]);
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

pub const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
pub const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
pub const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
pub const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
pub const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
pub const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
pub const LANDLOCK_ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
pub const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
pub const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
pub const LANDLOCK_ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
pub const LANDLOCK_ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
pub const LANDLOCK_ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
pub const LANDLOCK_ACCESS_FS_MAKE_SYM: u64 = 1 << 12;
pub const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
pub const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;

pub const FS_READ_ALL: u64 =
    LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
pub const FS_RW_ALL: u64 = FS_READ_ALL
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
    | LANDLOCK_ACCESS_FS_REFER
    | LANDLOCK_ACCESS_FS_TRUNCATE;

pub fn landlock_abi_mask(abi_version: i64) -> u64 {
    let v1_mask: u64 = FS_RW_ALL & !(LANDLOCK_ACCESS_FS_REFER | LANDLOCK_ACCESS_FS_TRUNCATE);
    if abi_version <= 1 {
        v1_mask
    } else if abi_version == 2 {
        v1_mask | LANDLOCK_ACCESS_FS_REFER
    } else {
        FS_RW_ALL
    }
}

#[cfg(windows)]
pub(crate) mod win_job {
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

    const JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS: u32 = 4;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS: u32 = 15;
    const JOB_OBJECT_UILIMIT_ALL: u32 = 0x0000_00FF;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicUiRestrictions {
        ui_restrictions_class: u32,
    }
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
        fn CreateJobObjectW(
            lp_job_attributes: *const core::ffi::c_void,
            lp_name: *const u16,
        ) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            info_class: u32,
            lp_info: *const core::ffi::c_void,
            cb_info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn QueryInformationJobObject(
            h_job: Handle,
            info_class: u32,
            lp_info: *mut core::ffi::c_void,
            cb_info_len: u32,
            lp_return_len: *mut u32,
        ) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    pub(crate) struct JobGuard {
        handle: Handle,
    }

    // SAFETY: Win32 Job Object kernel handles are thread-safe kernel objects valid to transfer/share until closed.
    unsafe impl Send for JobGuard {}
    // SAFETY: `JobGuard` only performs kernel API queries/assignments on its immutable owned Job handle (`&self`).
    unsafe impl Sync for JobGuard {}

    impl core::fmt::Debug for JobGuard {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("JobGuard")
                .field("active", &(!self.handle.is_null()))
                .finish()
        }
    }

    impl JobGuard {
        pub fn create(
            max_mem_mb: Option<u64>,
            max_cpu_pct: Option<u32>,
            win_ui_restrict: bool,
        ) -> Result<Self, String> {
            // SAFETY: Passing null security attributes and null name creates an unnamed Win32 Job object.
            let h = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
            if h.is_null() {
                return Err("CreateJobObjectW returned null handle".to_string());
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
            // SAFETY: `h` is a non-null Job handle and `info` is a stack-allocated `#[repr(C)]` struct matching the passed size.
            let ok = unsafe {
                SetInformationJobObject(
                    h,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast(),
                    core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                // SAFETY: `h` is an open Win32 Job handle being cleaned up on setup failure.
                unsafe { CloseHandle(h) };
                return Err("SetInformationJobObject(ExtendedLimit) failed".to_string());
            }
            if let Some(pct) = max_cpu_pct {
                let clamped = pct.clamp(1, 100);
                let cpu_info = JobObjectCpuRateControlInformation {
                    control_flags: JOB_OBJECT_CPU_RATE_CONTROL_ENABLE
                        | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                    cpu_rate: clamped * 100,
                };
                // SAFETY: `h` is a valid Job handle and `cpu_info` is a stack-allocated `#[repr(C)]` struct matching the passed size.
                let cpu_ok = unsafe {
                    SetInformationJobObject(
                        h,
                        JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS,
                        (&cpu_info as *const JobObjectCpuRateControlInformation).cast(),
                        core::mem::size_of::<JobObjectCpuRateControlInformation>() as u32,
                    )
                };
                if cpu_ok == 0 {
                    // SAFETY: `h` is an open Win32 Job handle being cleaned up on setup failure.
                    unsafe { CloseHandle(h) };
                    return Err("SetInformationJobObject(CpuRateControl) failed".to_string());
                }
            }
            if win_ui_restrict {
                let ui_info = JobObjectBasicUiRestrictions {
                    ui_restrictions_class: JOB_OBJECT_UILIMIT_ALL,
                };
                // SAFETY: `h` is a valid Job handle and `ui_info` is a stack-allocated `#[repr(C)]` struct matching the passed size.
                let ui_ok = unsafe {
                    SetInformationJobObject(
                        h,
                        JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS,
                        (&ui_info as *const JobObjectBasicUiRestrictions).cast(),
                        core::mem::size_of::<JobObjectBasicUiRestrictions>() as u32,
                    )
                };
                if ui_ok == 0 {
                    // SAFETY: `h` is an open Win32 Job handle being cleaned up on setup failure.
                    unsafe { CloseHandle(h) };
                    return Err("SetInformationJobObject(BasicUIRestrictions) failed".to_string());
                }
            }
            Ok(Self { handle: h })
        }

        pub fn assign(&self, child: &Child) -> bool {
            let proc_handle = child.as_raw_handle() as Handle;
            // SAFETY: `self.handle` is a valid owned Job handle and `proc_handle` is a live `Child` process handle.
            unsafe { AssignProcessToJobObject(self.handle, proc_handle) != 0 }
        }

        pub fn query_peak_memory_bytes(&self) -> Option<u64> {
            let mut info = JobObjectExtendedLimitInformation::default();
            let mut ret_len: u32 = 0;
            // SAFETY: `self.handle` is valid, and `info` / `ret_len` are valid stack locals writable for their passed sizes.
            let ok = unsafe {
                QueryInformationJobObject(
                    self.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&mut info as *mut JobObjectExtendedLimitInformation).cast(),
                    core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                    &mut ret_len,
                )
            };
            if ok != 0 {
                Some(info.peak_process_memory_used as u64)
            } else {
                None
            }
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is non-null, uniquely owned by `JobGuard`, and closed once on drop.
                unsafe { CloseHandle(self.handle) };
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod linux_landlock {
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
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;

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

    pub fn apply(
        rw_paths: &[PathBuf],
        seccomp_profile: Option<&str>,
        max_mem_mb: Option<u64>,
        max_cpu_pct: Option<u32>,
        do_unshare: bool,
        deny_net: bool,
        allow_degraded_sandbox: bool,
    ) -> Result<(), i32> {
        // SAFETY: Runs inside `Command::pre_exec` after `fork`; all stack structs (`RLimit`, `RulesetAttr`,
        // `SockFprog`), owned ruleset fds, and kernel syscall arguments are valid for their respective calls.
        unsafe {
            if do_unshare {
                let ns_flags = CLONE_NEWUSER | if deny_net { CLONE_NEWNET } else { 0 };
                let _ = unshare(ns_flags); // Best-effort: kernels with userns disabled still enforce Landlock + seccomp.
            }
            let nnp_rc = prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
            if nnp_rc < 0 {
                return Err(1);
            }
            if let Some(mb) = max_mem_mb {
                if mb > 0 {
                    let bytes = mb.saturating_mul(1024 * 1024);
                    let rlim = RLimit {
                        rlim_cur: bytes,
                        rlim_max: bytes,
                    };
                    if setrlimit(RLIMIT_AS, &rlim as *const RLimit) < 0 && !allow_degraded_sandbox {
                        return Err(1);
                    }
                }
            }
            if let Some(pct) = max_cpu_pct {
                let cpu_secs = ((pct as u64).clamp(1, 100) * 3).max(5);
                let rlim_cpu = RLimit {
                    rlim_cur: cpu_secs,
                    rlim_max: cpu_secs + 5,
                };
                if setrlimit(RLIMIT_CPU, &rlim_cpu as *const RLimit) < 0 && !allow_degraded_sandbox
                {
                    return Err(1);
                }
            }
            let abi_ver = syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                core::ptr::null::<RulesetAttr>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            ) as i64;
            if abi_ver <= 0 {
                if !allow_degraded_sandbox {
                    return Err(38); // ENOSYS: Landlock unavailable and degraded mode not opted into
                }
            } else {
                let eff_mask = super::landlock_abi_mask(abi_ver);
                let ro_access = super::FS_READ_ALL & eff_mask;
                let rw_access = super::FS_RW_ALL & eff_mask;
                let attr = RulesetAttr {
                    handled_access_fs: rw_access,
                    handled_access_net: 0,
                };
                let rs_fd = syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    &attr as *const RulesetAttr,
                    core::mem::size_of::<RulesetAttr>(),
                    0u32,
                ) as i32;
                if rs_fd < 0 {
                    if !allow_degraded_sandbox {
                        return Err(1);
                    }
                } else {
                    for ro in [
                        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev", "/proc", "/opt",
                    ] {
                        add_path(rs_fd, ro, ro_access);
                    }
                    for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
                        if let Ok(env_dir) = std::env::var(env_key) {
                            let trimmed = env_dir.trim();
                            if !trimmed.is_empty() {
                                add_path(rs_fd, trimmed, ro_access);
                            }
                        }
                    }
                    add_path(rs_fd, "/tmp", rw_access);
                    for p in rw_paths {
                        if let Some(s) = p.to_str() {
                            add_path(rs_fd, s, rw_access);
                        }
                    }
                    let restrict_rc = syscall(SYS_LANDLOCK_RESTRICT_SELF, rs_fd, 0u32);
                    close(rs_fd);
                    if restrict_rc < 0 {
                        return Err(1);
                    }
                }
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

    /// Registers a Landlock path rule on the active ruleset file descriptor.
    ///
    /// # Safety
    /// `rs_fd` must be a valid open Landlock ruleset file descriptor created by `landlock_create_ruleset`.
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

pub(crate) fn strip_secret_env_vars(cmd: &mut Command, keep_env: &HashSet<String>) {
    for var in SECRET_ENV_VARS {
        if !keep_env.contains(*var) {
            cmd.env_remove(var);
        }
    }
    for (k, _) in env::vars() {
        let up = k.to_ascii_uppercase();
        if !keep_env.contains(&k)
            && (up.ends_with("_API_KEY")
                || up.ends_with("_SECRET_KEY")
                || up.ends_with("_ACCESS_TOKEN")
                || up.ends_with("_AUTH_TOKEN"))
        {
            cmd.env_remove(&k);
        }
    }
}

pub fn win_appcontainer_capability_sids(deny_net: bool) -> Vec<&'static str> {
    if deny_net {
        // Omit WinCapabilityInternetClientSid (S-1-15-3-1) and PrivateNetworkClientServerSid (S-1-15-3-3)
        // so Winsock denies outbound connections under an AppContainer LowBox token.
        Vec::new()
    } else {
        vec!["S-1-15-3-1", "S-1-15-3-3"]
    }
}

#[cfg(windows)]
pub fn probe_win_appcontainer_dlls() -> bool {
    use std::ffi::CString;
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const i8) -> *mut core::ffi::c_void;
        fn GetProcAddress(h_module: *mut core::ffi::c_void, lp_proc_name: *const i8) -> *mut core::ffi::c_void;
    }
    let Some(userenv) = CString::new("userenv.dll").ok() else {
        return false;
    };
    let Some(proc_name) = CString::new("CreateAppContainerProfile").ok() else {
        return false;
    };
    // SAFETY: Standard Win32 module load & symbol lookup with NUL-terminated C strings.
    unsafe {
        let h = LoadLibraryA(userenv.as_ptr());
        if h.is_null() {
            return false;
        }
        !GetProcAddress(h, proc_name.as_ptr()).is_null()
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
        strip_secret_env_vars(&mut cmd, &opts.keep_env);
    }
    cmd.env("AETHERIS_SANDBOX_ACTIVE", "1");
    if opts.deny_net {
        cmd.env("AETHERIS_SANDBOX_DENY_NET", "1");
    }
    if !opts.allow_domains.is_empty() {
        cmd.env(
            "AETHERIS_SANDBOX_ALLOW_DOMAINS",
            opts.allow_domains.join(","),
        );
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let rw = opts.rw_paths.clone();
        let eff_seccomp = opts.seccomp_profile.clone().or_else(|| {
            if opts.deny_net {
                Some("net-deny".to_string())
            } else {
                None
            }
        });
        let max_mem_mb = opts.max_mem_mb;
        let max_cpu_pct = opts.max_cpu_pct;
        let do_unshare = opts.unshare;
        let deny_net = opts.deny_net;
        let allow_degraded = opts.allow_degraded_sandbox;
        // SAFETY: The `pre_exec` closure runs in the forked child prior to `exec` using owned cloned paths/options.
        unsafe {
            cmd.pre_exec(move || {
                linux_landlock::apply(
                    &rw,
                    eff_seccomp.as_deref(),
                    max_mem_mb,
                    max_cpu_pct,
                    do_unshare,
                    deny_net,
                    allow_degraded,
                )
                .map_err(std::io::Error::from_raw_os_error)
            });
        }
    }

    #[cfg(windows)]
    let job_guard = match win_job::JobGuard::create(
        opts.max_mem_mb,
        opts.max_cpu_pct,
        opts.win_ui_restrict,
    ) {
        Ok(j) => Some(j),
        Err(e) => {
            if !opts.allow_degraded_sandbox {
                eprintln!("aetheris-gate sandbox: Windows JobObject containment failed: {e}");
                return 2;
            }
            eprintln!("aetheris-gate sandbox: warning: Windows JobObject unavailable ({e}); continuing due to --allow-degraded-sandbox");
            None
        }
    };

    #[cfg(windows)]
    if opts.win_appcontainer {
        let cap_sids = win_appcontainer_capability_sids(opts.deny_net);
        let probe = probe_win_appcontainer_dlls();
        if !probe {
            if !opts.allow_degraded_sandbox {
                eprintln!("aetheris-gate sandbox: Windows AppContainer runtime (userenv.dll/advapi32.dll) unavailable");
                return 2;
            }
            eprintln!("aetheris-gate sandbox: warning: AppContainer unavailable; continuing due to --allow-degraded-sandbox");
        } else {
            cmd.env("AETHERIS_WIN_APPCONTAINER", "requested");
            cmd.env("AETHERIS_WIN_APPCONTAINER_CAPS", cap_sids.join(","));
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("aetheris-gate sandbox: spawn failed: {e}");
            return 2;
        }
    };

    #[cfg(windows)]
    if let Some(ref j) = job_guard {
        if !j.assign(&child) && !opts.allow_degraded_sandbox {
            let _ = child.kill();
            let _ = child.wait();
            eprintln!("aetheris-gate sandbox: AssignProcessToJobObject failed; terminating unconfined child");
            return 2;
        }
    }

    match child.wait() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("aetheris-gate sandbox: wait failed: {e}");
            2
        }
    }
}

/// Validates server-side UDS bind parent directory permissions (`0o700` on POSIX)
/// and ensures neither parent nor socket path is a symlink (`v0.47.0`).
pub fn validate_secure_uds_bind_directory(socket_path: &std::path::Path) -> Result<(), String> {
    let parent = socket_path
        .parent()
        .ok_or_else(|| "uds socket path has no parent directory".to_string())?;
    let p_meta = std::fs::symlink_metadata(parent)
        .map_err(|e| format!("uds parent metadata failed: {e}"))?;
    if p_meta.file_type().is_symlink() || !p_meta.is_dir() {
        return Err("uds parent directory must be a real non-symlink directory".to_string());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = p_meta.permissions().mode() & 0o777;
        if (mode & 0o077) != 0 {
            return Err(format!(
                "uds parent directory mode {mode:o} exposes group/other access; require 0700"
            ));
        }
    }
    if let Ok(s_meta) = std::fs::symlink_metadata(socket_path) {
        if s_meta.file_type().is_symlink() {
            return Err("uds socket target must not be a symlink".to_string());
        }
    }
    Ok(())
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
        let has_k = |prog: &[[u16; 4]], nr: u32| -> bool {
            let lo = (nr & 0xFFFF) as u16;
            let hi = (nr >> 16) as u16;
            prog.iter()
                .any(|w| w[0] == 0x15 && w[2] == lo && w[3] == hi)
        };
        assert!(has_k(&prog_x86, 299)); // recvmmsg x86_64
        assert!(has_k(&prog_x86, 307)); // sendmmsg x86_64
        assert!(has_k(&prog_x86, 425)); // io_uring_setup
        assert!(has_k(&prog_arm, 269)); // sendmmsg aarch64
        assert!(has_k(&prog_arm, 426)); // io_uring_enter
    }

    #[test]
    fn landlock_constants_match_linux_abi_and_do_not_grant_remove_on_ro() {
        assert_eq!(LANDLOCK_ACCESS_FS_EXECUTE, 1 << 0);
        assert_eq!(LANDLOCK_ACCESS_FS_READ_FILE, 1 << 2);
        assert_eq!(LANDLOCK_ACCESS_FS_READ_DIR, 1 << 3);
        assert_eq!(LANDLOCK_ACCESS_FS_REMOVE_FILE, 1 << 5);
        assert_eq!(LANDLOCK_ACCESS_FS_MAKE_DIR, 1 << 7);
        assert_eq!(LANDLOCK_ACCESS_FS_REFER, 1 << 13);
        assert_eq!(LANDLOCK_ACCESS_FS_TRUNCATE, 1 << 14);
        assert_eq!(
            FS_READ_ALL,
            LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR
        );
        assert_eq!(FS_READ_ALL & LANDLOCK_ACCESS_FS_REMOVE_FILE, 0);
        assert_eq!(FS_READ_ALL & LANDLOCK_ACCESS_FS_MAKE_DIR, 0);
        assert_ne!(FS_RW_ALL & LANDLOCK_ACCESS_FS_TRUNCATE, 0);
        assert_eq!(landlock_abi_mask(1) & LANDLOCK_ACCESS_FS_REFER, 0);
        assert_ne!(landlock_abi_mask(2) & LANDLOCK_ACCESS_FS_REFER, 0);
        assert_eq!(landlock_abi_mask(2) & LANDLOCK_ACCESS_FS_TRUNCATE, 0);
        assert_ne!(landlock_abi_mask(3) & LANDLOCK_ACCESS_FS_TRUNCATE, 0);
    }

    #[test]
    fn parses_win_appcontainer_and_omits_net_sids_when_denied() {
        let args: Vec<String> = vec!["--win-appcontainer", "--deny-net", "--", "cmd.exe", "/c", "echo", "ok"]
            .into_iter()
            .map(String::from)
            .collect();
        let parsed = parse_sandbox_args(&args).expect("valid args");
        assert!(parsed.win_appcontainer);
        assert!(parsed.deny_net);
        assert!(win_appcontainer_capability_sids(true).is_empty());
        assert_eq!(
            win_appcontainer_capability_sids(false),
            vec!["S-1-15-3-1", "S-1-15-3-3"]
        );
        #[cfg(windows)]
        {
            assert!(probe_win_appcontainer_dlls());
        }
    }

    #[test]
    fn parses_win_ui_restrict_and_creates_restricted_job() {
        let args: Vec<String> = vec!["--win-ui-restrict", "--", "cmd.exe", "/c", "echo", "ok"]
            .into_iter()
            .map(String::from)
            .collect();
        let parsed = parse_sandbox_args(&args).expect("valid args");
        assert!(parsed.win_ui_restrict);
        #[cfg(windows)]
        {
            let _guard = win_job::JobGuard::create(None, None, true)
                .expect("JobGuard with BasicUIRestrictions should succeed");
        }
    }

    #[test]
    fn validates_secure_uds_bind_directory_rejects_missing_parent() {
        let missing = PathBuf::from("nonexistent_aetheris_uds_dir_v047").join("hook.sock");
        assert!(validate_secure_uds_bind_directory(&missing).is_err());
        let tmp = env::temp_dir().join(format!("aetheris_uds_bind_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o700));
        }
        let sock = tmp.join("hook.sock");
        assert!(validate_secure_uds_bind_directory(&sock).is_ok());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
