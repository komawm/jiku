//! Shell environment initialization (`jiku init <bash|zsh|fish|nushell> [--unset]`).
//!
//! Emits only the four non-secret session/socket variables:
//! - `XDG_RUNTIME_DIR`
//! - `JIKU_SOCKET`
//! - `JIKU_POLICY`
//! - `KOMA_INSTANCE_SIGNATURE` (when a Koma instance or env value is discovered)
//!
//! Secret environment variables (`*_API_KEY`, capability tokens) are never read or printed.

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use jiku_memory::expand_tilde_path;
use jikud::{
    config::JikuConfig,
    init_config::{current_uid, default_config_dir},
    koma_ipc::{ADMIN_SOCKET_NAME, AGENT_SOCKET_NAME},
};

/// Shells supported by `jiku init <shell>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitShell {
    Bash,
    Zsh,
    Fish,
    Nushell,
}

impl InitShell {
    /// Parses a shell name (`bash`, `zsh`, `fish`, `nushell`, or `nu`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bash" => Some(Self::Bash),
            "zsh" => Some(Self::Zsh),
            "fish" => Some(Self::Fish),
            "nushell" | "nu" => Some(Self::Nushell),
            _ => None,
        }
    }

    /// Canonical shell name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Zsh => "zsh",
            Self::Fish => "fish",
            Self::Nushell => "nushell",
        }
    }
}

/// Resolved non-secret session environment values emitted by `jiku init`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellEnvSnapshot {
    /// Resolved `$XDG_RUNTIME_DIR` for the current user.
    pub xdg_runtime_dir: PathBuf,
    /// Resolved `jikud` Unix domain socket path (`$JIKU_SOCKET`).
    pub jiku_socket: PathBuf,
    /// Resolved `init.lua` policy path (`$JIKU_POLICY`).
    pub jiku_policy: PathBuf,
    /// Active Koma compositor instance signature (`$KOMA_INSTANCE_SIGNATURE`), if discovered.
    pub koma_instance_signature: Option<String>,
}

/// Environment variables managed by `jiku init` and cleared by `jiku init --unset`.
const MANAGED_ENV_VARS: &[&str] = &[
    "JIKU_SOCKET",
    "JIKU_POLICY",
    "XDG_RUNTIME_DIR",
    "KOMA_INSTANCE_SIGNATURE",
];

/// Resolves the current user's non-secret session environment from process env,
/// explicit CLI overrides, and active runtime socket directories.
#[must_use]
pub fn resolve_shell_env(
    cfg: &JikuConfig,
    explicit_socket: Option<&Path>,
    explicit_policy: Option<&Path>,
) -> ShellEnvSnapshot {
    let uid = current_uid();
    let env_runtime = env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let env_socket = env::var_os("JIKU_SOCKET")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let env_policy = env::var_os("JIKU_POLICY")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let env_koma_sig = env::var("KOMA_INSTANCE_SIGNATURE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let default_policy_dir =
        default_config_dir().unwrap_or_else(|_| expand_tilde_path(Path::new("~/.config/jiku")));

    resolve_shell_env_with_inputs(
        cfg,
        uid,
        explicit_socket,
        explicit_policy,
        env_runtime.as_deref(),
        env_socket.as_deref(),
        env_policy.as_deref(),
        env_koma_sig.as_deref(),
        &default_policy_dir,
        Path::new(&format!("/run/user/{uid}")),
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_shell_env_with_inputs(
    cfg: &JikuConfig,
    uid: u32,
    explicit_socket: Option<&Path>,
    explicit_policy: Option<&Path>,
    env_runtime: Option<&Path>,
    env_socket: Option<&Path>,
    env_policy: Option<&Path>,
    env_koma_sig: Option<&str>,
    default_policy_dir: &Path,
    run_user_dir: &Path,
) -> ShellEnvSnapshot {
    let fallback_jiku_runtime = PathBuf::from(format!("/tmp/jiku-{uid}"));
    let fallback_koma_runtime = PathBuf::from(format!("/tmp/koma-runtime-{uid}"));

    let xdg_runtime_dir = if let Some(dir) = env_runtime {
        dir.to_path_buf()
    } else if run_user_dir.is_dir() {
        run_user_dir.to_path_buf()
    } else {
        fallback_jiku_runtime.clone()
    };

    let sock_name = cfg.daemon.socket_name.trim();
    let jiku_socket = if let Some(p) = explicit_socket {
        expand_tilde_path(p)
    } else if let Some(p) = env_socket {
        expand_tilde_path(p)
    } else {
        let primary = xdg_runtime_dir.join(sock_name);
        let fallback = fallback_jiku_runtime.join(sock_name);
        if primary.exists() {
            primary
        } else if fallback.exists() {
            fallback
        } else {
            primary
        }
    };

    let jiku_policy = if let Some(p) = explicit_policy {
        expand_tilde_path(p)
    } else if let Some(p) = env_policy {
        expand_tilde_path(p)
    } else {
        default_policy_dir.join("init.lua")
    };

    let koma_instance_signature =
        discover_koma_signature(&[&xdg_runtime_dir, &fallback_koma_runtime], env_koma_sig);

    ShellEnvSnapshot {
        xdg_runtime_dir,
        jiku_socket,
        jiku_policy,
        koma_instance_signature,
    }
}

fn discover_koma_signature(runtime_roots: &[&Path], preferred_sig: Option<&str>) -> Option<String> {
    // 1. Prefer an explicitly set signature if its socket directory exists.
    if let Some(sig) = preferred_sig {
        for root in runtime_roots {
            let dir = root.join("koma").join(sig);
            if has_koma_socket(&dir) {
                return Some(sig.to_string());
            }
        }
    }

    // 2. Scan `<runtime_root>/koma/*` for a live instance socket.
    for root in runtime_roots {
        let koma_root = root.join("koma");
        if !koma_root.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(&koma_root) else {
            continue;
        };
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir() && has_koma_socket(p))
            .collect();
        candidates.sort();
        if let Some(chosen) = candidates.pop()
            && let Some(sig) = chosen.file_name().and_then(|n| n.to_str())
            && !sig.is_empty()
        {
            return Some(sig.to_string());
        }
    }

    // 3. Preserve non-empty env signature if no socket directory was found yet.
    preferred_sig.map(ToOwned::to_owned)
}

fn has_koma_socket(dir: &Path) -> bool {
    dir.join(AGENT_SOCKET_NAME).exists() || dir.join(ADMIN_SOCKET_NAME).exists()
}

/// Renders shell commands to export (or `--unset`) the Jiku session environment.
#[must_use]
pub fn render_init_script(shell: InitShell, snapshot: &ShellEnvSnapshot, unset: bool) -> String {
    if unset {
        return render_unset_script(shell);
    }

    let mut pairs: Vec<(&str, String)> = vec![
        (
            "XDG_RUNTIME_DIR",
            snapshot.xdg_runtime_dir.to_string_lossy().into_owned(),
        ),
        (
            "JIKU_SOCKET",
            snapshot.jiku_socket.to_string_lossy().into_owned(),
        ),
        (
            "JIKU_POLICY",
            snapshot.jiku_policy.to_string_lossy().into_owned(),
        ),
    ];
    if let Some(sig) = &snapshot.koma_instance_signature {
        pairs.push(("KOMA_INSTANCE_SIGNATURE", sig.clone()));
    }

    let mut out = String::new();
    match shell {
        InitShell::Bash | InitShell::Zsh => {
            for (k, v) in pairs {
                out.push_str(&format!("export {k}={}\n", posix_quote(&v)));
            }
        }
        InitShell::Fish => {
            for (k, v) in pairs {
                out.push_str(&format!("set -gx {k} {}\n", fish_quote(&v)));
            }
        }
        InitShell::Nushell => {
            for (k, v) in pairs {
                out.push_str(&format!("$env.{k} = {}\n", nushell_quote(&v)));
            }
        }
    }
    out
}

fn render_unset_script(shell: InitShell) -> String {
    let vars = MANAGED_ENV_VARS.join(" ");
    match shell {
        InitShell::Bash | InitShell::Zsh => format!("unset {vars}\n"),
        InitShell::Fish => format!("set -e {vars}\n"),
        InitShell::Nushell => format!("hide-env --ignore-errors {vars}\n"),
    }
}

fn posix_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn fish_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

fn nushell_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn parses_all_supported_shells() {
        assert_eq!(InitShell::parse("bash"), Some(InitShell::Bash));
        assert_eq!(InitShell::parse("ZSH"), Some(InitShell::Zsh));
        assert_eq!(InitShell::parse("fish"), Some(InitShell::Fish));
        assert_eq!(InitShell::parse("nushell"), Some(InitShell::Nushell));
        assert_eq!(InitShell::parse("nu"), Some(InitShell::Nushell));
        assert_eq!(InitShell::parse("powershell"), None);
    }

    #[test]
    fn renders_set_and_unset_scripts_for_all_shells_with_safe_quoting() {
        let snap = ShellEnvSnapshot {
            xdg_runtime_dir: PathBuf::from("/run/user/1000"),
            jiku_socket: PathBuf::from("/tmp/o'brien dir/jiku.sock"),
            jiku_policy: PathBuf::from("/home/user/.config/jiku/init.lua"),
            koma_instance_signature: Some("koma-sig-42".to_string()),
        };

        let bash = render_init_script(InitShell::Bash, &snap, false);
        assert!(bash.contains("export XDG_RUNTIME_DIR='/run/user/1000'\n"));
        assert!(bash.contains("export JIKU_SOCKET='/tmp/o'\\''brien dir/jiku.sock'\n"));
        assert!(bash.contains("export JIKU_POLICY='/home/user/.config/jiku/init.lua'\n"));
        assert!(bash.contains("export KOMA_INSTANCE_SIGNATURE='koma-sig-42'\n"));

        let zsh = render_init_script(InitShell::Zsh, &snap, false);
        assert_eq!(bash, zsh);

        let fish = render_init_script(InitShell::Fish, &snap, false);
        assert!(fish.contains("set -gx XDG_RUNTIME_DIR '/run/user/1000'\n"));
        assert!(fish.contains("set -gx JIKU_SOCKET '/tmp/o\\'brien dir/jiku.sock'\n"));
        assert!(fish.contains("set -gx JIKU_POLICY '/home/user/.config/jiku/init.lua'\n"));
        assert!(fish.contains("set -gx KOMA_INSTANCE_SIGNATURE 'koma-sig-42'\n"));

        let nu = render_init_script(InitShell::Nushell, &snap, false);
        assert!(nu.contains("$env.XDG_RUNTIME_DIR = \"/run/user/1000\"\n"));
        assert!(nu.contains("$env.JIKU_SOCKET = \"/tmp/o'brien dir/jiku.sock\"\n"));
        assert!(nu.contains("$env.JIKU_POLICY = \"/home/user/.config/jiku/init.lua\"\n"));
        assert!(nu.contains("$env.KOMA_INSTANCE_SIGNATURE = \"koma-sig-42\"\n"));

        assert_eq!(
            render_init_script(InitShell::Bash, &snap, true),
            "unset JIKU_SOCKET JIKU_POLICY XDG_RUNTIME_DIR KOMA_INSTANCE_SIGNATURE\n"
        );
        assert_eq!(
            render_init_script(InitShell::Zsh, &snap, true),
            "unset JIKU_SOCKET JIKU_POLICY XDG_RUNTIME_DIR KOMA_INSTANCE_SIGNATURE\n"
        );
        assert_eq!(
            render_init_script(InitShell::Fish, &snap, true),
            "set -e JIKU_SOCKET JIKU_POLICY XDG_RUNTIME_DIR KOMA_INSTANCE_SIGNATURE\n"
        );
        assert_eq!(
            render_init_script(InitShell::Nushell, &snap, true),
            "hide-env --ignore-errors JIKU_SOCKET JIKU_POLICY XDG_RUNTIME_DIR KOMA_INSTANCE_SIGNATURE\n"
        );
    }

    #[test]
    fn resolves_live_koma_instance_signature_and_never_emits_secrets() {
        let root = temp_dir("jiku-init-shell");
        let runtime = root.join("runtime");
        let koma_inst = runtime.join("koma").join("sig_live_01");
        fs::create_dir_all(&koma_inst).unwrap();
        fs::write(koma_inst.join(AGENT_SOCKET_NAME), b"").unwrap();
        let cfg_dir = root.join("cfg");
        fs::create_dir_all(&cfg_dir).unwrap();

        let cfg = JikuConfig::default();
        let snap = resolve_shell_env_with_inputs(
            &cfg,
            1000,
            None,
            None,
            Some(&runtime),
            None,
            None,
            None,
            &cfg_dir,
            &root.join("nonexistent-run-user"),
        );

        assert_eq!(snap.xdg_runtime_dir, runtime);
        assert_eq!(snap.jiku_socket, runtime.join("jiku.sock"));
        assert_eq!(snap.jiku_policy, cfg_dir.join("init.lua"));
        assert_eq!(snap.koma_instance_signature.as_deref(), Some("sig_live_01"));

        for shell in [
            InitShell::Bash,
            InitShell::Zsh,
            InitShell::Fish,
            InitShell::Nushell,
        ] {
            let rendered = render_init_script(shell, &snap, false);
            assert!(!rendered.contains("API_KEY"));
            assert!(!rendered.contains("TOKEN"));
            assert!(!rendered.contains("koma_cap_"));
        }

        let _ = fs::remove_dir_all(&root);
    }
}
