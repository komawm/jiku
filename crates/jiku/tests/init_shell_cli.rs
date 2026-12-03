//! End-to-end CLI tests for `jiku init <shell> [--unset]`.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use jikud::{
    daemon::{DaemonRpcRequest, run_daemon_server, send_daemon_rpc},
    koma_ipc::AGENT_SOCKET_NAME,
};
use serde_json::{Value, json};

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

fn temp_root(prefix: &str) -> PathBuf {
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn jiku_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jiku")
}

#[test]
fn jiku_init_renders_all_four_shells_and_never_leaks_secrets() {
    let root = temp_root("jiku-init-all-shells");
    let runtime = root.join("runtime");
    let home = root.join("home");
    let koma_dir = runtime.join("koma").join("sig_test_99");
    fs::create_dir_all(&koma_dir).unwrap();
    fs::create_dir_all(&home).unwrap();
    fs::write(koma_dir.join(AGENT_SOCKET_NAME), b"").unwrap();

    for (shell, expected_marker) in [
        ("bash", "export JIKU_SOCKET="),
        ("zsh", "export JIKU_SOCKET="),
        ("fish", "set -gx JIKU_SOCKET "),
        ("nushell", "$env.JIKU_SOCKET = "),
    ] {
        let out = Command::new(jiku_bin())
            .args(["init", shell])
            .env("HOME", &home)
            .env("XDG_RUNTIME_DIR", &runtime)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("JIKU_SOCKET")
            .env_remove("JIKU_POLICY")
            .env_remove("KOMA_INSTANCE_SIGNATURE")
            .env("GEMINI_API_KEY", "super-secret-gemini-value")
            .env("OPENCODE_GO_API_KEY", "super-secret-opencode-value")
            .env("KOMA_CAPABILITY_TOKEN", "koma_cap_supersecret123")
            .output()
            .expect("run jiku init");
        assert!(
            out.status.success(),
            "jiku init {shell} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(expected_marker), "{shell}: {stdout}");
        assert!(stdout.contains("XDG_RUNTIME_DIR"), "{shell}: {stdout}");
        assert!(stdout.contains("JIKU_POLICY"), "{shell}: {stdout}");
        assert!(stdout.contains("sig_test_99"), "{shell}: {stdout}");
        assert!(
            !stdout.contains("super-secret-gemini-value")
                && !stdout.contains("super-secret-opencode-value")
                && !stdout.contains("koma_cap_supersecret123")
                && !stdout.contains("API_KEY")
                && !stdout.contains("CAPABILITY_TOKEN"),
            "jiku init {shell} leaked secrets: {stdout}"
        );

        let unset = Command::new(jiku_bin())
            .args(["init", shell, "--unset"])
            .env("HOME", &home)
            .env("XDG_RUNTIME_DIR", &runtime)
            .output()
            .expect("run jiku init --unset");
        assert!(unset.status.success());
        let unset_out = String::from_utf8_lossy(&unset.stdout);
        assert!(
            unset_out.contains("JIKU_SOCKET"),
            "{shell} unset: {unset_out}"
        );
        assert!(
            unset_out.contains("KOMA_INSTANCE_SIGNATURE"),
            "{shell} unset: {unset_out}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn jiku_init_bash_and_zsh_source_cleanly_and_resolve_running_daemon() {
    let root = temp_root("jiku-init-live-daemon");
    let runtime = root.join("runtime");
    let home = root.join("home");
    let koma_dir = runtime.join("koma").join("sig_live_daemon");
    fs::create_dir_all(&koma_dir).unwrap();
    fs::create_dir_all(&home).unwrap();
    fs::write(koma_dir.join(AGENT_SOCKET_NAME), b"").unwrap();

    let sock_path = runtime.join("jiku.sock");
    let srv_sock = sock_path.clone();
    let daemon_thread = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build current-thread runtime");
        rt.block_on(async move {
            let _ = run_daemon_server(Some(&srv_sock), None, None, true).await;
        });
    });

    // Wait for daemon listener to bind.
    for _ in 0..50 {
        if sock_path.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(sock_path.exists(), "jikud test socket did not appear");

    // Stage a sentinel skill directly on the live daemon so `jiku status --json`
    // proves it connected to this daemon via the sourced `$JIKU_SOCKET` rather
    // than falling back to a fresh in-process engine.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build client rpc runtime");
    let stage_resp = rt
        .block_on(send_daemon_rpc(
            &sock_path,
            &DaemonRpcRequest {
                id: 1,
                method: "skills.stage".to_string(),
                params: json!({
                    "skill_id": "init_shell_probe",
                    "title": "Init Shell Probe",
                    "body": "-- live daemon marker\nreturn true",
                }),
            },
        ))
        .expect("stage marker skill on live daemon");
    assert!(
        stage_resp.error.is_none(),
        "unexpected skills.stage error: {:?}",
        stage_resp.error
    );

    // Verify sourcing in bash (and zsh when available) resolves the running daemon socket
    // and that `--unset` cleanly removes the variables.
    for shell in ["bash", "zsh"] {
        if !shell_available(shell) {
            continue;
        }
        let script = format!(
            "eval \"$({bin} init {shell})\" && \
             test \"$JIKU_SOCKET\" = \"{sock}\" && \
             test \"$KOMA_INSTANCE_SIGNATURE\" = \"sig_live_daemon\" && \
             {bin} status --json && \
             eval \"$({bin} init {shell} --unset)\" && \
             test -z \"${{JIKU_SOCKET:-}}\" && \
             test -z \"${{KOMA_INSTANCE_SIGNATURE:-}}\"",
            bin = jiku_bin(),
            sock = sock_path.display()
        );
        let out = Command::new(shell)
            .args(["-c", &script])
            .env("HOME", &home)
            .env("XDG_RUNTIME_DIR", &runtime)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("JIKU_SOCKET")
            .env_remove("JIKU_POLICY")
            .env_remove("KOMA_INSTANCE_SIGNATURE")
            .output()
            .expect("execute shell script");
        assert!(
            out.status.success(),
            "{shell} sourcing test failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let status_json: Value =
            serde_json::from_slice(&out.stdout).expect("jiku status --json output");
        assert_eq!(
            status_json["skill_count"].as_u64(),
            Some(1),
            "expected status to come from the live daemon over sourced JIKU_SOCKET: {status_json}"
        );
    }

    // Shut down daemon cleanly.
    rt.block_on(async {
        let _ = send_daemon_rpc(
            &sock_path,
            &DaemonRpcRequest {
                id: 99,
                method: "shutdown".to_string(),
                params: json!({}),
            },
        )
        .await;
    });
    let _ = daemon_thread.join();
    let _ = fs::remove_dir_all(&root);
}

fn shell_available(shell: &str) -> bool {
    Path::new(&format!("/usr/bin/{shell}")).is_file()
        || Path::new(&format!("/bin/{shell}")).is_file()
}
