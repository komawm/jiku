//! Linux Landlock filesystem sandboxing and seccomp-BPF syscall filtering for `jikud`.
//!
//! Keeps `#![forbid(unsafe_code)]` across the workspace by using the pure-Rust
//! `landlock` and `seccompiler` crates on Linux.

use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::Context as _;
use jiku_memory::expand_tilde_path;
use serde::{Deserialize, Serialize};

use crate::config::JikuConfig;

/// Effective kernel Landlock enforcement state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LandlockState {
    /// All requested Landlock ABI features are enforced by the kernel.
    FullyEnforced,
    /// Kernel enforced the supported subset of Landlock ABI features.
    PartiallyEnforced,
    /// Kernel does not have Landlock LSM active (best-effort fallback).
    NotEnforced,
    /// Disabled by configuration or CLI flag.
    Disabled,
    /// Non-Linux platform.
    UnsupportedPlatform,
}

/// Effective kernel seccomp-BPF enforcement state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeccompState {
    /// Seccomp-BPF filter installed (`PR_SET_NO_NEW_PRIVS` active).
    Enforced,
    /// Disabled by configuration or CLI flag.
    Disabled,
    /// Non-Linux platform or unsupported architecture.
    UnsupportedPlatform,
}

/// Resolved Landlock + seccomp sandbox policy for a `jikud` instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    /// Whether Landlock filesystem restriction is enabled.
    pub landlock_enabled: bool,
    /// Whether seccomp-BPF syscall filtering is enabled.
    pub seccomp_enabled: bool,
    /// Fail hard if kernel cannot enforce requested restrictions.
    pub strict: bool,
    /// Read-only filesystem paths allowed under Landlock.
    pub read_only_paths: Vec<PathBuf>,
    /// Read-write filesystem boundaries (e.g. `~/JikuBox`, state DB dir, runtime socket dir,
    /// and configured workspaces) allowed under Landlock.
    pub read_write_paths: Vec<PathBuf>,
    /// Human-readable names of syscalls denied with `EPERM` by seccomp-BPF.
    pub denied_syscalls: Vec<String>,
}

/// Runtime report describing what the kernel actually enforced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxEnforcementReport {
    /// Kernel Landlock enforcement result.
    pub landlock: LandlockState,
    /// Kernel seccomp-BPF enforcement result.
    pub seccomp: SeccompState,
    /// Number of read-only Landlock path rules installed for existing paths.
    pub read_only_rules: usize,
    /// Number of read-write Landlock path rules installed for existing paths.
    pub read_write_rules: usize,
    /// Number of syscalls explicitly denied with `EPERM`.
    pub denied_syscall_count: usize,
    /// Diagnostic notes (e.g. kernel Landlock availability).
    pub notes: Vec<String>,
}

/// Builds the deterministic [`SandboxPolicy`] for `jikud` from resolved configuration
/// and runtime socket paths.
///
/// Explicitly scopes filesystem access to:
/// - Read-only: Jiku config directory (`~/.config/jiku` / explicit `--config` / `--policy` parents),
///   TLS/system runtime paths (`/usr`, `/lib`, `/lib64`, `/etc/ssl`, `/etc/ca-certificates`,
///   `/etc/pki`, `/etc/resolv.conf`, `/etc/hosts`, `/etc/nsswitch.conf`, `/etc/localtime`,
///   `/nix/store`, `/run/current-system`, `/proc/self`), and `sandbox.extra_read_only_paths`.
/// - Read-write: `~/JikuBox/` (`daemon.dropbox_dir`), memory SQLite parent directory
///   (`~/.local/state/jiku`), `jiku.sock` parent directory, Koma runtime socket directory,
///   and `sandbox.extra_read_write_paths` workspace boundaries.
///
/// Sensitive user directories such as `~/.ssh`, `~/.gnupg`, `~/.aws`, and arbitrary `$HOME`
/// subtrees are intentionally excluded.
#[must_use]
pub fn build_daemon_sandbox_policy(
    cfg: &JikuConfig,
    config_path: Option<&Path>,
    policy_path: Option<&Path>,
    socket_path: &Path,
) -> SandboxPolicy {
    let mut ro = BTreeSet::new();
    let mut rw = BTreeSet::new();

    // Config directory and explicit config/policy locations (read-only).
    if let Some(cfg_dir) = default_jiku_config_dir() {
        ro.insert(cfg_dir);
    }
    for explicit in [config_path, policy_path].into_iter().flatten() {
        let resolved = expand_tilde_path(explicit);
        ro.insert(resolved.clone());
        if let Some(parent) = resolved.parent().filter(|p| !p.as_os_str().is_empty()) {
            ro.insert(parent.to_path_buf());
        }
    }

    // Standard Linux read-only runtime / TLS / dynamic loader / proc metadata paths.
    for sys_ro in [
        "/usr",
        "/lib",
        "/lib64",
        "/etc/ssl",
        "/etc/ca-certificates",
        "/etc/pki",
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/localtime",
        "/nix/store",
        "/run/current-system",
        "/proc/self",
        "/dev/null",
        "/dev/urandom",
        "/dev/zero",
    ] {
        ro.insert(PathBuf::from(sys_ro));
    }
    for extra in &cfg.sandbox.extra_read_only_paths {
        ro.insert(expand_tilde_path(Path::new(extra.trim())));
    }

    // Read-write boundaries: ~/JikuBox, SQLite state dir, daemon socket dir, Koma IPC runtime dir,
    // and explicit extra workspace boundaries.
    rw.insert(expand_tilde_path(Path::new(&cfg.daemon.dropbox_dir)));
    let db_path = cfg.memory_db_path();
    if let Some(db_parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        rw.insert(db_parent.to_path_buf());
    }
    if let Some(sock_parent) = socket_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        rw.insert(sock_parent.to_path_buf());
    }
    if let Some(xdg_rt) = env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        rw.insert(PathBuf::from(xdg_rt).join("koma"));
    }
    #[cfg(target_os = "linux")]
    {
        let uid = rustix::process::getuid().as_raw();
        rw.insert(PathBuf::from(format!("/tmp/koma-runtime-{uid}")));
        rw.insert(PathBuf::from(format!("/tmp/jiku-{uid}")));
    }
    for extra in &cfg.sandbox.extra_read_write_paths {
        rw.insert(expand_tilde_path(Path::new(extra.trim())));
    }

    SandboxPolicy {
        landlock_enabled: cfg.sandbox.landlock_enabled,
        seccomp_enabled: cfg.sandbox.seccomp_enabled,
        strict: cfg.sandbox.strict,
        read_only_paths: ro.into_iter().collect(),
        read_write_paths: rw.into_iter().collect(),
        denied_syscalls: denied_syscall_names(),
    }
}

fn default_jiku_config_dir() -> Option<PathBuf> {
    env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".config"))
        })
        .map(|d| d.join("jiku"))
}

/// Applies the Landlock filesystem ruleset and seccomp-BPF syscall filter described by `policy`.
///
/// Order matters: Landlock is installed before seccomp-BPF so Landlock syscalls execute cleanly
/// prior to syscall restriction. Both set `PR_SET_NO_NEW_PRIVS`.
pub fn apply_sandbox_policy(policy: &SandboxPolicy) -> anyhow::Result<SandboxEnforcementReport> {
    #[cfg(target_os = "linux")]
    {
        apply_linux_sandbox(policy)
    }
    #[cfg(not(target_os = "linux"))]
    {
        if policy.strict && (policy.landlock_enabled || policy.seccomp_enabled) {
            anyhow::bail!("strict Linux Landlock/seccomp sandboxing is unsupported on this OS");
        }
        Ok(SandboxEnforcementReport {
            landlock: if policy.landlock_enabled {
                LandlockState::UnsupportedPlatform
            } else {
                LandlockState::Disabled
            },
            seccomp: if policy.seccomp_enabled {
                SeccompState::UnsupportedPlatform
            } else {
                SeccompState::Disabled
            },
            read_only_rules: 0,
            read_write_rules: 0,
            denied_syscall_count: 0,
            notes: vec!["non-Linux platform: Landlock and seccomp skipped".to_string()],
        })
    }
}

#[cfg(target_os = "linux")]
fn apply_linux_sandbox(policy: &SandboxPolicy) -> anyhow::Result<SandboxEnforcementReport> {
    let mut notes = Vec::new();
    let mut ro_count = 0;
    let mut rw_count = 0;

    let landlock_state = if policy.landlock_enabled {
        let (state, ro, rw, note) = apply_landlock(policy)?;
        ro_count = ro;
        rw_count = rw;
        if let Some(n) = note {
            notes.push(n);
        }
        state
    } else {
        LandlockState::Disabled
    };

    let (seccomp_state, denied_count) = if policy.seccomp_enabled {
        let (state, count, note) = apply_seccomp(policy)?;
        if let Some(n) = note {
            notes.push(n);
        }
        (state, count)
    } else {
        (SeccompState::Disabled, 0)
    };

    Ok(SandboxEnforcementReport {
        landlock: landlock_state,
        seccomp: seccomp_state,
        read_only_rules: ro_count,
        read_write_rules: rw_count,
        denied_syscall_count: denied_count,
        notes,
    })
}

#[cfg(target_os = "linux")]
fn apply_landlock(
    policy: &SandboxPolicy,
) -> anyhow::Result<(LandlockState, usize, usize, Option<String>)> {
    use landlock::{
        ABI, Access as _, AccessFs, BitFlags, CompatLevel, Compatible as _, PathBeneath, PathFd,
        Ruleset, RulesetAttr as _, RulesetCreatedAttr as _, RulesetStatus,
    };

    let abi = ABI::V5;
    let compat = if policy.strict {
        CompatLevel::HardRequirement
    } else {
        CompatLevel::BestEffort
    };

    let dir_ro = AccessFs::from_read(abi);
    let file_ro: BitFlags<AccessFs> = AccessFs::ReadFile.into();
    let dir_rw = AccessFs::from_all(abi);
    let file_rw: BitFlags<AccessFs> = AccessFs::ReadFile | AccessFs::WriteFile | AccessFs::Truncate;

    let mut ruleset = Ruleset::default()
        .set_compatibility(compat)
        .handle_access(dir_rw)
        .context("failed configuring Landlock handled filesystem accesses")?
        .create()
        .context("failed creating Landlock ruleset")?;

    let mut ro_added = 0_usize;
    for path in &policy.read_only_paths {
        if let Ok(meta) = fs::metadata(path) {
            let access = if meta.is_dir() { dir_ro } else { file_ro };
            if let Ok(fd) = PathFd::new(path) {
                ruleset = ruleset
                    .add_rule(PathBeneath::new(fd, access))
                    .with_context(|| {
                        format!(
                            "failed adding Landlock read-only rule for {}",
                            path.display()
                        )
                    })?;
                ro_added += 1;
            }
        }
    }

    let mut rw_added = 0_usize;
    for path in &policy.read_write_paths {
        if let Ok(meta) = fs::metadata(path) {
            let access = if meta.is_dir() { dir_rw } else { file_rw };
            if let Ok(fd) = PathFd::new(path) {
                ruleset = ruleset
                    .add_rule(PathBeneath::new(fd, access))
                    .with_context(|| {
                        format!(
                            "failed adding Landlock read-write rule for {}",
                            path.display()
                        )
                    })?;
                rw_added += 1;
            }
        }
    }

    let status = ruleset
        .restrict_self()
        .context("failed enforcing Landlock ruleset on current process")?;

    let (state, note) = match status.ruleset {
        RulesetStatus::FullyEnforced => (LandlockState::FullyEnforced, None),
        RulesetStatus::PartiallyEnforced => (
            LandlockState::PartiallyEnforced,
            Some("kernel enforced supported subset of Landlock ABI".to_string()),
        ),
        RulesetStatus::NotEnforced => {
            if policy.strict {
                anyhow::bail!(
                    "strict Landlock sandbox requested, but host kernel lacks Landlock LSM support"
                );
            }
            (
                LandlockState::NotEnforced,
                Some(
                    "host kernel lacks Landlock LSM support; continuing in best-effort mode"
                        .to_string(),
                ),
            )
        }
    };

    Ok((state, ro_added, rw_added, note))
}

#[cfg(target_os = "linux")]
fn denied_syscalls_table() -> Vec<(&'static str, i64)> {
    let mut list = vec![
        // Process inspection / cross-process memory & FD theft.
        ("ptrace", libc::SYS_ptrace),
        ("process_vm_readv", libc::SYS_process_vm_readv),
        ("process_vm_writev", libc::SYS_process_vm_writev),
        ("pidfd_getfd", libc::SYS_pidfd_getfd),
        ("perf_event_open", libc::SYS_perf_event_open),
        ("userfaultfd", libc::SYS_userfaultfd),
        // Mounts, namespaces, root escapes, raw filesystem handles.
        ("mount", libc::SYS_mount),
        ("umount2", libc::SYS_umount2),
        ("pivot_root", libc::SYS_pivot_root),
        ("chroot", libc::SYS_chroot),
        ("unshare", libc::SYS_unshare),
        ("setns", libc::SYS_setns),
        ("open_by_handle_at", libc::SYS_open_by_handle_at),
        ("name_to_handle_at", libc::SYS_name_to_handle_at),
        ("quotactl", libc::SYS_quotactl),
        // Kernel modules, kexec, reboot, eBPF, swap, accounting, host clock/name.
        ("kexec_load", libc::SYS_kexec_load),
        ("reboot", libc::SYS_reboot),
        ("init_module", libc::SYS_init_module),
        ("finit_module", libc::SYS_finit_module),
        ("delete_module", libc::SYS_delete_module),
        ("bpf", libc::SYS_bpf),
        ("swapon", libc::SYS_swapon),
        ("swapoff", libc::SYS_swapoff),
        ("acct", libc::SYS_acct),
        ("syslog", libc::SYS_syslog),
        ("clock_settime", libc::SYS_clock_settime),
        ("settimeofday", libc::SYS_settimeofday),
        ("adjtimex", libc::SYS_adjtimex),
        ("sethostname", libc::SYS_sethostname),
        ("setdomainname", libc::SYS_setdomainname),
        // Credential / privilege / personality transitions.
        ("setuid", libc::SYS_setuid),
        ("setgid", libc::SYS_setgid),
        ("setreuid", libc::SYS_setreuid),
        ("setregid", libc::SYS_setregid),
        ("setresuid", libc::SYS_setresuid),
        ("setresgid", libc::SYS_setresgid),
        ("setfsuid", libc::SYS_setfsuid),
        ("setfsgid", libc::SYS_setfsgid),
        ("capset", libc::SYS_capset),
        ("personality", libc::SYS_personality),
        // Kernel keyring manipulation.
        ("add_key", libc::SYS_add_key),
        ("request_key", libc::SYS_request_key),
        ("keyctl", libc::SYS_keyctl),
    ];
    #[cfg(target_arch = "x86_64")]
    {
        list.push(("ioperm", libc::SYS_ioperm));
        list.push(("iopl", libc::SYS_iopl));
        list.push(("modify_ldt", libc::SYS_modify_ldt));
    }
    list
}

fn denied_syscall_names() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        denied_syscalls_table()
            .into_iter()
            .map(|(name, _)| name.to_string())
            .collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

/// Builds and compiles the Linux seccomp-BPF program without installing it.
#[cfg(target_os = "linux")]
pub fn build_seccomp_bpf_program() -> anyhow::Result<(seccompiler::BpfProgram, usize)> {
    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};
    use std::collections::BTreeMap;

    let arch: TargetArch = env::consts::ARCH
        .try_into()
        .map_err(|e| anyhow::anyhow!("unsupported seccomp arch `{}`: {e}", env::consts::ARCH))?;

    let table = denied_syscalls_table();
    let denied_count = table.len();
    let rules: BTreeMap<i64, Vec<seccompiler::SeccompRule>> =
        table.into_iter().map(|(_, nr)| (nr, Vec::new())).collect();

    let filter = SeccompFilter::new(
        rules,
        // Mismatch action: allow normal daemon syscalls (I/O, sockets, epoll, futex, SQLite).
        SeccompAction::Allow,
        // Match action: deterministically refuse dangerous/privileged syscalls with EPERM.
        SeccompAction::Errno(libc::EPERM as u32),
        arch,
    )
    .context("failed constructing seccomp-BPF filter")?;

    let bpf: BpfProgram = filter
        .try_into()
        .context("failed compiling seccomp-BPF bytecode")?;
    Ok((bpf, denied_count))
}

#[cfg(target_os = "linux")]
fn apply_seccomp(policy: &SandboxPolicy) -> anyhow::Result<(SeccompState, usize, Option<String>)> {
    let (bpf, denied_count) = build_seccomp_bpf_program()?;

    match seccompiler::apply_filter_all_threads(&bpf) {
        Ok(()) => Ok((SeccompState::Enforced, denied_count, None)),
        Err(tsync_err) => match seccompiler::apply_filter(&bpf) {
            Ok(()) => Ok((
                SeccompState::Enforced,
                denied_count,
                Some(format!(
                    "seccomp installed on calling thread (TSYNC unavailable: {tsync_err})"
                )),
            )),
            Err(err) => {
                if policy.strict {
                    Err(anyhow::anyhow!(
                        "failed installing seccomp-BPF filter: {err}"
                    ))
                } else {
                    Ok((
                        SeccompState::UnsupportedPlatform,
                        0,
                        Some(format!("seccomp-BPF unavailable on host kernel: {err}")),
                    ))
                }
            }
        },
    }
}

/// Runs an in-process Linux Landlock + seccomp self-test (intended for `jikud --sandbox-selftest`
/// in an isolated subprocess so the test runner's own process is not permanently sandboxed).
pub fn run_sandbox_selftest(
    cfg: &JikuConfig,
    config_path: Option<&Path>,
    policy_path: Option<&Path>,
    socket_path: &Path,
    allowed_dir: Option<&Path>,
    forbidden_file: Option<&Path>,
) -> anyhow::Result<SandboxEnforcementReport> {
    let mut cfg = cfg.clone();
    if let Some(dir) = allowed_dir {
        cfg.sandbox
            .extra_read_write_paths
            .push(dir.display().to_string());
    }
    let policy = build_daemon_sandbox_policy(&cfg, config_path, policy_path, socket_path);

    #[cfg(target_os = "linux")]
    let before_filters = read_proc_self_seccomp_filters();

    let report = apply_sandbox_policy(&policy)?;

    #[cfg(target_os = "linux")]
    if report.seccomp == SeccompState::Enforced {
        let (no_new_privs, seccomp_mode, after_filters) = read_proc_self_sandbox_status();
        anyhow::ensure!(
            no_new_privs == Some(1),
            "expected NoNewPrivs=1 after seccomp installation, got {no_new_privs:?}"
        );
        anyhow::ensure!(
            seccomp_mode == Some(2),
            "expected Seccomp=2 (filter mode), got {seccomp_mode:?}"
        );
        if let (Some(before), Some(after)) = (before_filters, after_filters) {
            anyhow::ensure!(
                after > before,
                "expected Seccomp_filters to increase (before={before}, after={after})"
            );
        }

        // Verify a denied syscall (`pidfd_getfd`) is intercepted by seccomp-BPF with EPERM
        // before the kernel validates the file descriptor (which would otherwise return EBADF/EINVAL).
        let dev_null = fs::File::open("/dev/null").context("open /dev/null for seccomp probe")?;
        let probe_err =
            rustix::process::pidfd_getfd(&dev_null, 0, rustix::process::PidfdGetfdFlags::empty())
                .expect_err("seccomp filter must reject pidfd_getfd");
        anyhow::ensure!(
            probe_err == rustix::io::Errno::PERM,
            "expected EPERM from seccomp-BPF for pidfd_getfd, got {probe_err:?}"
        );
    }

    if let Some(dir) = allowed_dir {
        let probe = dir.join(".sandbox-write-probe");
        fs::write(&probe, b"ok")
            .with_context(|| format!("allowed workspace write failed at {}", probe.display()))?;
        let read_back = fs::read(&probe)?;
        anyhow::ensure!(read_back == b"ok");
        let _ = fs::remove_file(&probe);
    }

    if matches!(
        report.landlock,
        LandlockState::FullyEnforced | LandlockState::PartiallyEnforced
    ) && let Some(secret) = forbidden_file
    {
        match fs::read(secret) {
            Ok(_) => anyhow::bail!(
                "Landlock failed to block read of forbidden path {}",
                secret.display()
            ),
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
            Err(err) => anyhow::bail!(
                "unexpected error reading forbidden path {}: {err}",
                secret.display()
            ),
        }
    }

    Ok(report)
}

#[cfg(target_os = "linux")]
fn read_proc_self_seccomp_filters() -> Option<u32> {
    read_proc_self_sandbox_status().2
}

#[cfg(target_os = "linux")]
fn read_proc_self_sandbox_status() -> (Option<u32>, Option<u32>, Option<u32>) {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return (None, None, None);
    };
    let mut no_new_privs = None;
    let mut seccomp = None;
    let mut filters = None;
    for line in status.lines() {
        if let Some(v) = line.strip_prefix("NoNewPrivs:") {
            no_new_privs = v.trim().parse().ok();
        } else if let Some(v) = line.strip_prefix("Seccomp:") {
            seccomp = v.trim().parse().ok();
        } else if let Some(v) = line.strip_prefix("Seccomp_filters:") {
            filters = v.trim().parse().ok();
        }
    }
    (no_new_privs, seccomp, filters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_sandbox_policy_scopes_jikubox_config_and_workspace_boundaries() {
        let mut cfg = JikuConfig::default();
        cfg.daemon.dropbox_dir = "/tmp/test-jikubox".to_string();
        cfg.memory.db_path = "/tmp/test-state/state.db".to_string();
        cfg.sandbox.extra_read_only_paths = vec!["/tmp/test-ro-docs".to_string()];
        cfg.sandbox.extra_read_write_paths = vec!["/tmp/test-workspace".to_string()];

        let policy = build_daemon_sandbox_policy(
            &cfg,
            Some(Path::new("/tmp/test-cfg/config.lua")),
            Some(Path::new("/tmp/test-cfg/init.lua")),
            Path::new("/tmp/test-runtime/jiku.sock"),
        );

        assert!(policy.landlock_enabled);
        assert!(policy.seccomp_enabled);
        assert!(
            policy
                .read_only_paths
                .contains(&PathBuf::from("/tmp/test-cfg"))
        );
        assert!(
            policy
                .read_only_paths
                .contains(&PathBuf::from("/tmp/test-ro-docs"))
        );
        assert!(
            policy
                .read_write_paths
                .contains(&PathBuf::from("/tmp/test-jikubox"))
        );
        assert!(
            policy
                .read_write_paths
                .contains(&PathBuf::from("/tmp/test-state"))
        );
        assert!(
            policy
                .read_write_paths
                .contains(&PathBuf::from("/tmp/test-runtime"))
        );
        assert!(
            policy
                .read_write_paths
                .contains(&PathBuf::from("/tmp/test-workspace"))
        );

        // Sensitive directories must never be implicitly granted.
        for path in policy
            .read_only_paths
            .iter()
            .chain(policy.read_write_paths.iter())
        {
            let s = path.to_string_lossy();
            assert!(!s.contains(".ssh"), "unexpected .ssh path: {s}");
            assert!(!s.contains(".gnupg"), "unexpected .gnupg path: {s}");
            assert!(!s.contains(".aws"), "unexpected .aws path: {s}");
            assert_ne!(path, Path::new("/"), "must never grant root /");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn seccomp_bpf_program_compiles_cleanly_with_all_denied_syscalls() {
        let (bpf, count) = build_seccomp_bpf_program().expect("compile seccomp BPF");
        assert!(!bpf.is_empty(), "compiled BPF program must be non-empty");
        assert!(count >= 40, "expected >=40 denied syscalls, got {count}");
        let names = denied_syscall_names();
        for required in [
            "ptrace",
            "mount",
            "bpf",
            "kexec_load",
            "keyctl",
            "pidfd_getfd",
        ] {
            assert!(
                names.iter().any(|n| n == required),
                "missing denied syscall `{required}`"
            );
        }
    }
}
