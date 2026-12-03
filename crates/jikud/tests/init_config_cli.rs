//! End-to-end CLI tests for `jikud --init-config` and `--validate-config` template warnings.

use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

fn temp_home(prefix: &str) -> PathBuf {
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp home");
    dir
}

fn jikud_cmd(home: &PathBuf) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jikud"));
    cmd.env("HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("JIKU_CONFIG")
        .env_remove("JIKU_POLICY")
        .env_remove("GEMINI_API_KEY")
        .env_remove("OPENCODE_GO_API_KEY");
    cmd
}

#[test]
fn init_config_on_empty_home_passes_headless_check_and_respects_no_clobber() {
    let home = temp_home("jikud-init-empty-home");
    let cfg_path = home.join(".config/jiku/config.lua");
    let pol_path = home.join(".config/jiku/init.lua");

    // 1. Initialize on an empty HOME.
    let init_out = jikud_cmd(&home)
        .arg("--init-config")
        .output()
        .expect("run jikud --init-config");
    assert!(
        init_out.status.success(),
        "expected success, stderr={}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    assert!(cfg_path.is_file(), "config.lua should be created");
    assert!(pol_path.is_file(), "init.lua should be created");

    // 2. Generated config passes `jikud --headless-check` with zero API keys.
    let headless_out = jikud_cmd(&home)
        .arg("--headless-check")
        .output()
        .expect("run jikud --headless-check");
    assert!(
        headless_out.status.success(),
        "headless check failed: {}",
        String::from_utf8_lossy(&headless_out.stderr)
    );
    assert!(String::from_utf8_lossy(&headless_out.stdout).contains("jikud headless check passed"));

    // 3. Re-running without --force refuses to clobber existing files.
    let sentinel_cfg = "-- sentinel config\njiku.config{}\n";
    let custom_pol = "-- hand-edited policy\njiku.memory.on_prefetch(function(ctx) ctx:append_note(\"custom\") end)\n";
    fs::write(&cfg_path, sentinel_cfg).unwrap();
    fs::write(&pol_path, custom_pol).unwrap();

    let second = jikud_cmd(&home)
        .arg("--init-config")
        .output()
        .expect("run jikud --init-config without --force");
    assert!(!second.status.success(), "expected refusal without --force");
    assert_eq!(fs::read_to_string(&cfg_path).unwrap(), sentinel_cfg);
    assert_eq!(fs::read_to_string(&pol_path).unwrap(), custom_pol);

    // 4. Re-running with --force updates config.lua while preserving hand-edited init.lua.
    let forced = jikud_cmd(&home)
        .args(["--init-config", "--force"])
        .output()
        .expect("run jikud --init-config --force");
    assert!(
        forced.status.success(),
        "expected --force success, stderr={}",
        String::from_utf8_lossy(&forced.stderr)
    );
    assert!(
        fs::read_to_string(&cfg_path)
            .unwrap()
            .contains("-- jiku-template-version:")
    );
    assert_eq!(
        fs::read_to_string(&pol_path).unwrap(),
        custom_pol,
        "hand-edited policy must never be overwritten even with --force"
    );

    let _ = fs::remove_dir_all(&home);
}

#[test]
fn validate_config_warns_when_template_version_predates_binary() {
    let home = temp_home("jikud-validate-old-template");
    let init_out = jikud_cmd(&home)
        .arg("--init-config")
        .output()
        .expect("run jikud --init-config");
    assert!(init_out.status.success());

    let cfg_path = home.join(".config/jiku/config.lua");
    let orig = fs::read_to_string(&cfg_path).unwrap();
    let older = orig.replacen(
        &format!("-- jiku-template-version: {}", env!("CARGO_PKG_VERSION")),
        "-- jiku-template-version: 0.0.1",
        1,
    );
    assert_ne!(orig, older);
    fs::write(&cfg_path, older).unwrap();

    let val_out = jikud_cmd(&home)
        .arg("--validate-config")
        .output()
        .expect("run jikud --validate-config");
    assert!(
        val_out.status.success(),
        "validate-config should still succeed with warning, stderr={}",
        String::from_utf8_lossy(&val_out.stderr)
    );
    let stderr = String::from_utf8_lossy(&val_out.stderr);
    assert!(
        stderr.contains("predates jikud"),
        "expected staleness warning on stderr, got: {stderr}"
    );
    let stdout_json: serde_json::Value =
        serde_json::from_slice(&val_out.stdout).expect("valid JSON output");
    let warnings = stdout_json["warnings"].as_array().expect("warnings array");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("0.0.1"))),
        "expected template warning in JSON output: {stdout_json}"
    );

    let _ = fs::remove_dir_all(&home);
}
