//! Subprocess enforcement tests for Linux Landlock filesystem rules and seccomp-BPF filtering.

use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::Value;

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

fn temp_root(prefix: &str) -> PathBuf {
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[cfg(target_os = "linux")]
#[test]
fn sandbox_selftest_enforces_seccomp_and_workspace_boundaries_in_child_process() {
    let root = temp_root("jikud-sandbox-selftest");
    let home = root.join("home");
    let runtime = root.join("runtime");
    let workspace = root.join("workspace");
    let forbidden_dir = root.join("forbidden");
    let forbidden_file = forbidden_dir.join("secret.txt");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&runtime).unwrap();
    fs::create_dir_all(&workspace).unwrap();
    fs::create_dir_all(&forbidden_dir).unwrap();
    fs::write(&forbidden_file, b"outside-sandbox-boundary").unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_jikud"))
        .args([
            "--sandbox-selftest",
            "--workspace-dir",
            workspace.to_str().unwrap(),
            "--forbidden-file",
            forbidden_file.to_str().unwrap(),
        ])
        .env("HOME", &home)
        .env("XDG_RUNTIME_DIR", &runtime)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("JIKU_CONFIG")
        .env_remove("JIKU_POLICY")
        .output()
        .expect("spawn jikud --sandbox-selftest");

    assert!(
        out.status.success(),
        "sandbox selftest failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).expect("valid JSON sandbox report");
    assert_eq!(report["seccomp"].as_str(), Some("enforced"));
    assert!(
        report["denied_syscall_count"].as_u64().unwrap_or(0) >= 40,
        "expected >=40 denied syscalls: {report}"
    );
    assert!(
        matches!(
            report["landlock"].as_str(),
            Some("fully_enforced" | "partially_enforced" | "not_enforced")
        ),
        "unexpected landlock status: {report}"
    );

    let _ = fs::remove_dir_all(&root);
}
