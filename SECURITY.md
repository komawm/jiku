# Security Policy

## Supported Versions

Jiku is currently on the `0.0.x` incubation baseline (`0.0.2` development
prerelease). No formal `0.1.0` product release exists yet, and no released
artifact receives security support guarantees.

| Version | Supported |
| --- | --- |
| `0.0.x` | No (development prerelease; best-effort fixes on `main`) |

## Reporting a Vulnerability

Report suspected security vulnerabilities privately through a
[GitHub Security Advisory](https://github.com/komawm/jiku/security/advisories/new).

Do not report security vulnerabilities via public GitHub issues, pull
requests, discussions, or chat channels.

When reporting, include as much of the following as possible:

- Affected crate, component, or file (`jikud`, `jiku`, `jiku-memory`,
  `jiku-tts`, `resources/jikud.service`, or `skills/`)
- Minimal reproduction steps or proof of concept
- Expected versus observed behavior and security impact
- Environment details (distribution, kernel version, Landlock/seccomp support,
  and Rust/dependency versions)

Never include model API keys (`$GEMINI_API_KEY`, `$OPENCODE_GO_API_KEY`, or
other `*_API_KEY` values), Koma capability tokens, active runtime sockets,
raw CarryCtx state databases, or private screen captures in reports.

## Disclosure Policy and Response Expectations

- Reports are acknowledged and triaged by maintainers, with an initial
  response targeted within a reasonable timeframe after the advisory is filed.
- Accepted issues are investigated, patched, and coordinated with the reporter
  prior to any public disclosure.
- Reporters are credited in release notes unless anonymity is requested.
- Public details are published only after a fix or mitigation is available.

## Security Boundaries and Current Scope

This policy describes vulnerability reporting and disclosure process only; it
does not claim that every security control is independently audited. Current
boundaries include:

- Linux Landlock filesystem allowlists (`~/JikuBox/`, config, SQLite state,
  runtime sockets, and configured workspace boundaries) and seccomp-BPF
  syscall filtering in `jikud`
- `SO_PEERCRED` same-UID peer authentication on `jiku.sock`
- Phodopus Lua 5.4 memory and instruction-fuel isolation for `config.lua` and
  `init.lua` (without `io`, `os`, `debug`, `package`, `dofile`, or `loadfile`)
- Secret hygiene (`api_key_env` names only; keys never logged or serialized)
- Koma IPC capability tokens, epoch fencing (`4090`), human preemption (`4091`),
  and protected-surface halts (`4032`)
- Sanitized `staged_skills` diff and human approval gates in `jiku-memory`

For normative design requirements, consult
[komawm/docs](https://github.com/komawm/docs) and
[JIKU_ARCHITECTURE.md](https://github.com/komawm/docs/blob/main/docs/JIKU_ARCHITECTURE.md).
