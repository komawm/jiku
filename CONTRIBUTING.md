# Contributing to Jiku

Thank you for contributing to Jiku (`komawm/jiku`). This repository owns Jiku's
four Rust crates (`jikud`, `jiku`, `jiku-memory`, and `jiku-tts`), example
configurations, systemd user service template, and bundled agent skills.

Start by reading [AGENTS.md](https://github.com/komawm/jiku/blob/main/AGENTS.md),
the [organization contribution guide](https://github.com/komawm/.github/blob/main/CONTRIBUTING.md),
and [JIKU_ARCHITECTURE.md](https://github.com/komawm/docs/blob/main/docs/JIKU_ARCHITECTURE.md).

## Repository Scope

Keep changes in their owning repository:

- Orchestration daemon, CLI/MCP controller, SQLite memory, TTS cues, and
  bundled agent skills: [komawm/jiku](https://github.com/komawm/jiku)
- Wayland compositor, layout model, IPC protocol, and `koma mcp`:
  [komawm/koma](https://github.com/komawm/koma)
- Canonical architecture, IPC, and development specifications:
  [komawm/docs](https://github.com/komawm/docs)
- Distribution packaging and CD: [komawm/packaging](https://github.com/komawm/packaging)
- Organization templates and workspace governance:
  [komawm/.github](https://github.com/komawm/.github)

[Phodopus](https://github.com/Xuepoo/phodopus) is an independent upstream Cargo
dependency. Jiku does not use Git submodules; do not copy Phodopus sources into
this repository or commit local path overrides in `Cargo.toml`.

## Prerequisites

- **Rust `1.100.0`** (Rust 2024 edition), pinned in
  [rust-toolchain.toml](https://github.com/komawm/jiku/blob/main/rust-toolchain.toml)
  with `rustfmt` and `clippy`
- **`just`** — task runner sharing gates between local development and CI
- **Validation tools** — `python3` (>= 3.11), `shellcheck`, `actionlint`,
  `cargo-deny`, and optionally `nix` (via [flake.nix](https://github.com/komawm/jiku/blob/main/flake.nix))
- **Pure-Rust / bundled invariant** — crates must remain pure-Rust or bundled
  (`rusqlite` uses `features = ["bundled"]`) so CI stays self-contained
  without host `apt-get` steps.

## Quality Gates

All standard gates are defined in the
[justfile](https://github.com/komawm/jiku/blob/main/justfile) and must pass
without any API keys exported:

```bash
just --list                                             # list available recipes
just fmt                                                # format workspace
env -u GEMINI_API_KEY -u OPENCODE_GO_API_KEY just check # infra + skills + fmt + typecheck + clippy + test
just deny                                               # cargo deny --locked check
```

Passing `just check` and `just deny` verifies metadata, skills, linting,
supply-chain policy, compilation, and automated tests. It does **not** establish
live hardware PipeWire audio, external model API behavior, or live Wayland
display interaction; distinguish headless/unit checks from live desktop
evidence in pull requests.

## Coding & Safety Invariants

- Keep `#![forbid(unsafe_code)]` across workspace crates.
- Never log, echo, write to disk, or commit `$GEMINI_API_KEY`,
  `$OPENCODE_GO_API_KEY`, other `*_API_KEY` values, or Koma capability tokens.
- Keep all Koma IPC mutations fenced by observed `Epoch` (`4090` triggers
  re-observation/replanning; `4091` `Mod+G` preemption and `4032` protected
  surfaces halt immediately).
- Do not activate `resources/jikud.service` on the host desktop during
  automated tests.

## Pull Requests

1. Work on a focused branch scoped to a single issue or feature.
2. Link the relevant GitHub Issue, list the exact gates run and their results,
   and distinguish headless/unit tests from live compositor or kernel checks.
3. Keep `Cargo.lock` reviewed and clean when dependency changes are required,
   and ensure `just deny` passes.

## Licensing

All four Jiku crates are licensed under `GPL-3.0-or-later` and share the single
root [LICENSE](https://github.com/komawm/jiku/blob/main/LICENSE). Do not add
per-crate `LICENSE*` files. The installable agent skill under `skills/` is MIT
licensed and carries its own `LICENSE` file. Third-party dependency licenses
are enforced by [deny.toml](https://github.com/komawm/jiku/blob/main/deny.toml).

## Reporting Issues and Vulnerabilities

Report bugs and feature requests through
[GitHub Issues](https://github.com/komawm/jiku/issues). Do **not** report
security vulnerabilities publicly; follow
[SECURITY.md](https://github.com/komawm/jiku/blob/main/SECURITY.md).
