//! Core `jikud` desktop orchestration engine (`JikuEngine`) and `$XDG_RUNTIME_DIR/jiku.sock`
//! asynchronous Unix domain socket RPC server.

use std::{
    fs::{self, File, Metadata, OpenOptions},
    io::{ErrorKind, Write as _},
    os::unix::fs::{FileTypeExt as _, MetadataExt as _, PermissionsExt as _},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, anyhow, bail};
use jiku_memory::{
    ContextProvider as _, EpisodeRecord, L0FrameEntry, L0FrameRing, NewEpisode, SqliteMemoryStore,
    StagedSkillRecord, expand_tilde_path,
};
use jiku_tts::{
    AudioPlaybackSink, AudioSinkKind, AvatarCue, AvatarEmotion, DesktopNotifier, EspeakNgProvider,
    IrodoriHttpProvider, NoopTtsProvider, OpenAiSpeechProvider, TtsProvider, VoicevoxProvider,
};
use rustix::{
    fs::{FlockOperation, flock},
    io::Errno,
    net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType, connect, socket_with},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{UnixListener, UnixStream},
    signal::unix::{SignalKind, signal},
};

use crate::{
    ControlPlaneRoute, DecisionBatchSpec, DecisionMediaSource, DecisionQuestionKind,
    GEMINI_DECISION_1_MODEL_ID, GridSpec, MANDATORY_CHOICE_FALLBACK,
    a11y::{
        A11yActionRequest, A11yAdapter, A11ySnapshot, AtSpiGdbusAdapter, SnapshotFilterOpts,
        SnapshotStore, select_interaction_route,
    },
    bench_core::{DecisionAblationMode, OfflineBenchExecutor, run_2x2_ablation_suite},
    bench_executor::{TurnModelBenchExecutor, write_bench_artifacts},
    config::JikuConfig,
    context_budget::{
        CompactionInput, ContextBudgetReport, DEFAULT_MICRO_SYSTEM_PROMPT,
        compact_context_waterfall,
    },
    drivers::{
        DriverMediaInput,
        decisions::{DecisionAnswer, DecisionBatchResponse, DecisionExecutor},
        live::LiveServerEvent,
        turn::{
            TurnMessage, TurnModelClient, TurnRequest, TurnResponse, strip_markdown_json_fences,
        },
    },
    grounding::{SystemGroundingPack, crop_centered_roi_png, render_calibrated_ruler_png},
    jikubox::{JikuBoxReport, classify_dropbox_dir},
    koma_ipc::{
        ERR_CODE_HUMAN_PREEMPTED, ERR_CODE_PROTECTED_SURFACE, ERR_CODE_STALE_EPOCH,
        KomaCapturedFrame, KomaIpcClient, KomaIpcError, KomaPathWaypoint, KomaWorkspaceSummary,
    },
    lua_policy::JikuLuaPolicy,
};

const MAX_DAEMON_FRAME_BYTES: usize = 16 * 1024 * 1024;
const MAX_TASK_ACTIONS: usize = 64;

/// Serializable decision question DTO accepted over `jiku.sock` and CLI/MCP surfaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RpcDecisionQuestion {
    /// Binary calibrated probability question (`Yes`/`No`).
    Noul {
        /// Unique question identifier within the batch.
        id: String,
        /// Natural-language yes/no criteria.
        instructions: String,
    },
    /// Mutually exclusive categorical choice question.
    Choice {
        /// Unique question identifier within the batch.
        id: String,
        /// Natural-language selection instruction.
        instructions: String,
        /// Candidate labels (automatically padded with `NONE_OR_OTHER` if missing).
        choices: Vec<String>,
        /// Optional linked companion `Noul` scope-gate question ID.
        #[serde(default)]
        scope_gate_question_id: Option<String>,
    },
}

/// Wire request envelope accepted by the `jikud` Unix domain socket server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonRpcRequest {
    /// Monotonic caller request identifier.
    pub id: u64,
    /// Method name (`status`, `decide`, `plan`, `run_task`, `box.classify`,
    /// `memory.search`, `skills.list`, `skills.diff`, `skills.stage`, `skills.approve`, `shutdown`).
    pub method: String,
    /// Method parameters object.
    #[serde(default)]
    pub params: Value,
}

/// Structured error envelope returned by the `jikud` daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonRpcError {
    /// Machine-readable error code (`400`, `404`, `500`).
    pub code: u16,
    /// Diagnostic explanation (never contains raw credentials).
    pub message: String,
}

/// Wire response envelope returned by the `jikud` Unix domain socket server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonRpcResponse {
    /// Matching request identifier.
    pub id: u64,
    /// Result JSON payload on success.
    #[serde(default)]
    pub result: Option<Value>,
    /// Error object on failure.
    #[serde(default)]
    pub error: Option<DaemonRpcError>,
}

/// Complete health and wiring summary returned by `jiku status` / `jikud` status RPC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatusReport {
    /// Package version.
    pub version: String,
    /// Resolved `config.toml` path, if loaded from disk (`None` = built-in defaults).
    pub config_path: Option<String>,
    /// Resolved `init.lua` path, if loaded from disk (`None` = empty sandbox).
    pub policy_path: Option<String>,
    /// Configured daemon socket path.
    pub daemon_socket_path: String,
    /// Configured planner provider key.
    pub planner_provider: String,
    /// Configured planner model ID.
    pub planner_model: String,
    /// Resolved thinking mode flag for planner calls (`false` on OpenCode Go by default).
    pub planner_thinking_enabled: bool,
    /// Resolved decision router execution mode summary.
    pub decision_mode: String,
    /// Decision model ID if configured.
    pub decision_model_id: Option<String>,
    /// Registered Phodopus Lua `(prefetch_hooks, event_hooks)` counts.
    pub lua_hook_counts: (usize, usize),
    /// Resolved SQLite WAL + FTS5 path (or `":memory:"`).
    pub memory_db_path: String,
    /// Recent episodes persisted in L2 memory.
    pub episode_count: usize,
    /// Total staged/approved/rejected skill records.
    pub skill_count: usize,
    /// L0 perceptual-hash frame ring occupancy.
    pub l0_ring_len: usize,
    /// Whether TTS synthesis is enabled.
    pub tts_enabled: bool,
    /// Active TTS provider identifier (`"noop"`, `"voicevox"`, `"openai_speech"`).
    pub tts_provider: String,
    /// Last emitted companion EventBus cue, if any.
    pub last_avatar_cue: Option<AvatarCue>,
    /// Whether `koma-agent.sock` was reachable and authenticated.
    pub koma_connected: bool,
    /// Connected Koma runtime instance directory, if reachable.
    pub koma_instance_dir: Option<String>,
    /// Active Koma workspace inventory snapshots when reachable.
    pub koma_workspaces: Vec<KomaWorkspaceSummary>,
    /// Diagnostic note if Koma was unreachable.
    pub koma_error: Option<String>,
}

/// Concrete Koma step action executed during [`JikuEngine::run_task`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PlannedKomaStep {
    /// Click centered inside a 15x15 `grid_225` cell.
    ClickCell {
        /// Cell label (`"A1"`..=`"O15"`).
        cell: String,
        /// Mouse button (`"left"`, `"right"`, `"middle"`).
        #[serde(default = "default_mouse_button")]
        button: String,
        /// Click multiplicity (`1` = single, `2` = double).
        #[serde(default = "default_clicks")]
        clicks: u8,
    },
    /// Click explicit logical workspace coordinates `(x, y)`.
    ClickXy {
        /// Horizontal pixel coordinate.
        x: f64,
        /// Vertical pixel coordinate.
        y: f64,
        /// Mouse button.
        #[serde(default = "default_mouse_button")]
        button: String,
        /// Click multiplicity.
        #[serde(default = "default_clicks")]
        clicks: u8,
    },
    /// Drag the pointer linearly or along a kinematic profile between two local `(x, y)` coordinates.
    DragXy {
        /// Stroke starting horizontal coordinate.
        from_x: f64,
        /// Stroke starting vertical coordinate.
        from_y: f64,
        /// Stroke ending horizontal coordinate.
        to_x: f64,
        /// Stroke ending vertical coordinate.
        to_y: f64,
        /// Mouse button (`"left"`, `"right"`, `"middle"`).
        #[serde(default = "default_mouse_button")]
        button: String,
        /// Trajectory profile (`"spring"`, `"minimum_jerk"`, `"bezier"`, `"instant"`).
        #[serde(default = "default_drag_profile")]
        profile: String,
        /// Requested trajectory duration in milliseconds.
        #[serde(default = "default_drag_duration_ms")]
        duration_ms: u64,
    },
    /// Drag the pointer between two 15x15 `grid_225` cells.
    DragCell {
        /// Starting cell label (`"A1"`..=`"O15"`).
        from_cell: String,
        /// Ending cell label (`"A1"`..=`"O15"`).
        to_cell: String,
        /// Mouse button (`"left"`, `"right"`, `"middle"`).
        #[serde(default = "default_mouse_button")]
        button: String,
        /// Trajectory profile (`"spring"`, `"minimum_jerk"`, `"bezier"`, `"instant"`).
        #[serde(default = "default_drag_profile")]
        profile: String,
        /// Requested trajectory duration in milliseconds.
        #[serde(default = "default_drag_duration_ms")]
        duration_ms: u64,
    },
    /// Smoothly move the virtual pointer (without pressing a button) along a multi-waypoint spline.
    MovePath {
        /// Ordered list of local `[x, y]` waypoints.
        #[serde(default)]
        points: Vec<[f64; 2]>,
        /// Ordered list of 15x15 `grid_225` cell labels (`"A1"`..=`"O15"`), used when `points` is empty.
        #[serde(default)]
        cells: Vec<String>,
        /// Spline mode (`"auto"`, `"catmull_rom"`, `"bezier"`).
        #[serde(default = "default_path_spline")]
        spline: String,
        /// Kinematic velocity profile (`"spring"`, `"minimum_jerk"`, `"bezier"`, `"instant"`).
        #[serde(default = "default_drag_profile")]
        profile: String,
        /// Requested trajectory duration in milliseconds.
        #[serde(default = "default_path_duration_ms")]
        duration_ms: u64,
    },
    /// Drag the virtual pointer with a button held along a smooth multi-waypoint spline.
    DragPath {
        /// Ordered list of local `[x, y]` waypoints.
        #[serde(default)]
        points: Vec<[f64; 2]>,
        /// Ordered list of 15x15 `grid_225` cell labels (`"A1"`..=`"O15"`), used when `points` is empty.
        #[serde(default)]
        cells: Vec<String>,
        /// Mouse button (`"left"`, `"right"`, `"middle"`).
        #[serde(default = "default_mouse_button")]
        button: String,
        /// Spline mode (`"auto"`, `"catmull_rom"`, `"bezier"`).
        #[serde(default = "default_path_spline")]
        spline: String,
        /// Kinematic velocity profile (`"spring"`, `"minimum_jerk"`, `"bezier"`, `"instant"`).
        #[serde(default = "default_drag_profile")]
        profile: String,
        /// Requested trajectory duration in milliseconds.
        #[serde(default = "default_path_duration_ms")]
        duration_ms: u64,
    },
    /// Inject UTF-8 text into the focused Wayland client via `vseat.inject_text`.
    InjectText {
        /// Text string to commit via `zwp_text_input_v3` / clipboard fallback.
        text: String,
    },
    /// Tap an xkbcommon key chord via `vseat.key` (e.g. `"Return"`, `"Ctrl+l"`).
    Key {
        /// Chord descriptor understood by Koma.
        chord: String,
    },
    /// Scroll wheel delta via `vseat.wheel`.
    Wheel {
        /// Optional window-local target X coordinate.
        #[serde(default)]
        x: Option<f64>,
        /// Optional window-local target Y coordinate.
        #[serde(default)]
        y: Option<f64>,
        /// Smooth horizontal scroll delta.
        #[serde(default)]
        dx: f64,
        /// Smooth vertical scroll delta.
        #[serde(default)]
        dy: f64,
        /// Discrete horizontal scroll steps.
        #[serde(default)]
        discrete_x: i32,
        /// Discrete vertical scroll steps.
        #[serde(default)]
        discrete_y: i32,
        /// Modifier keys held during wheel scrolling.
        #[serde(default)]
        modifiers: Vec<String>,
    },
    /// Emit relative pointer delta (`vseat.relative_move`).
    RelativeMove {
        /// Horizontal pointer delta.
        dx: f64,
        /// Vertical pointer delta.
        dy: f64,
        /// Modifier keys held during relative motion.
        #[serde(default)]
        modifiers: Vec<String>,
    },
    /// Wait `ms` milliseconds for animations or client repaints to settle.
    WaitMs {
        /// Delay duration in milliseconds (clamped at execution time to 5000 ms).
        ms: u64,
    },
}

fn default_mouse_button() -> String {
    "left".to_string()
}

const fn default_clicks() -> u8 {
    1
}

fn default_drag_profile() -> String {
    "spring".to_string()
}

const fn default_drag_duration_ms() -> u64 {
    120
}

fn default_path_spline() -> String {
    "auto".to_string()
}

const fn default_path_duration_ms() -> u64 {
    260
}

fn normalize_kinematic_profile(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "instant" => "instant",
        "minimum_jerk" | "minimum-jerk" | "min_jerk" => "minimum_jerk",
        "bezier" => "bezier",
        _ => "spring",
    }
}

fn normalize_path_spline(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "catmull_rom" | "catmull-rom" => "catmull_rom",
        "bezier" => "bezier",
        _ => "auto",
    }
}

/// Execution outcome of a single planned step in [`RunTaskReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutedStepReport {
    /// Planned step executed (or previewed in `--dry-run`).
    pub step: PlannedKomaStep,
    /// Execution status (`"ok"`, `"dry_run"`, `"halted_stale_epoch"`, etc.).
    pub status: String,
    /// Workspace epoch observed after this step, if Koma was connected.
    pub epoch_after: Option<u64>,
}

/// Complete report returned by `jiku run` / `run_task`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunTaskReport {
    /// Target workspace identifier.
    pub workspace: String,
    /// User goal prompt.
    pub goal: String,
    /// Route selected by `DecisionCompilerConfig::route`.
    pub route: String,
    /// Whether `--dry-run` skipped Koma `vseat.*` mutations.
    pub dry_run: bool,
    /// Whether Koma IPC capture/action was connected.
    pub koma_connected: bool,
    /// Workspace epoch observed before execution, if any.
    pub initial_epoch: Option<u64>,
    /// Final workspace epoch after execution, if any.
    pub final_epoch: Option<u64>,
    /// Frame dimensions `(width, height)` when Koma frame capture ran.
    pub captured_dimensions: Option<(u32, u32)>,
    /// Perceptual 64-bit `dHash` hex string of captured workspace frame, if any.
    pub frame_dhash_hex: Option<String>,
    /// Whether Koma's Ring 0 protected-surface blackout obscured sensitive areas.
    pub has_protected_blackout: bool,
    /// Decision gate outputs (`execution_mode`, calibrated answers, token usage).
    pub decision: Option<DecisionBatchResponse>,
    /// Autoregressive planner summary when `TurnModelClient` ran.
    pub planner_summary: String,
    /// Executed (or dry-run) step log.
    pub executed_steps: Vec<ExecutedStepReport>,
    /// Prefetch notes injected by L1/L2 memory + Phodopus `init.lua`.
    pub injected_notes: Vec<String>,
    /// Persisted L2 SQLite episode row ID.
    pub episode_id: i64,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Optional non-fatal stop/verification reason.
    pub halt_reason: Option<String>,
    /// Candidate skill ID staged during this episode, if any.
    pub staged_skill_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PlannerPlanPayload {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    steps: Vec<PlannedKomaStep>,
    #[serde(default)]
    candidate_skill: Option<CandidateSkillPayload>,
}

#[derive(Debug, Deserialize)]
struct CandidateSkillPayload {
    id: String,
    title: String,
    body: String,
}

/// Stateful desktop orchestration engine unifying configuration, Koma IPC, Three-Driver
/// inference (`gemini-decision-1` + OpenCode Go `deepseek-v4.1-flash`), Phodopus Lua
/// hooks, SQLite WAL+FTS5 memory, notifications, and optional TTS cues.
pub struct JikuEngine {
    config: JikuConfig,
    config_path: Option<PathBuf>,
    policy_path: Option<PathBuf>,
    lua_policy: JikuLuaPolicy,
    memory: SqliteMemoryStore,
    l0_ring: L0FrameRing,
    decision_executor: DecisionExecutor,
    turn_client: TurnModelClient,
    notifier: DesktopNotifier,
    tts: Box<dyn TtsProvider>,
    audio_sink: AudioPlaybackSink,
    a11y_store: SnapshotStore,
    a11y_adapter: Box<dyn A11yAdapter>,
    last_context_report: Option<ContextBudgetReport>,
    last_cursor_xy: Option<(f64, f64)>,
    last_avatar_cue: Option<AvatarCue>,
}

impl JikuEngine {
    /// Initializes [`JikuEngine`] from resolved `--config` / `$JIKU_CONFIG` / XDG config
    /// and `--policy` / `$JIKU_POLICY` / XDG `init.lua`.
    pub fn from_resolved(
        config_path: Option<&Path>,
        policy_path: Option<&Path>,
        in_memory_db: bool,
    ) -> anyhow::Result<Self> {
        let (config, resolved_cfg) =
            JikuConfig::load_resolved(config_path).context("failed loading Jiku config")?;
        let (lua_policy, resolved_pol) =
            JikuLuaPolicy::load_resolved(policy_path).context("failed loading init.lua policy")?;

        let memory = if in_memory_db {
            SqliteMemoryStore::open_in_memory(config.memory.app_quirk_max_chars)?
        } else {
            SqliteMemoryStore::open(&config.memory_db_path(), config.memory.app_quirk_max_chars)?
        };

        let l0_ring = L0FrameRing::new(config.memory.l0_frame_ring_size);
        let decision_executor = DecisionExecutor::new(Duration::from_secs(45))?;
        let turn_client = TurnModelClient::new(Duration::from_secs(90))?;
        let notifier = DesktopNotifier {
            enabled: config.notify.desktop_dbus,
            app_name: config.notify.app_name.clone(),
        };
        let tts = build_tts_provider(&config);
        let audio_sink = AudioPlaybackSink::new(parse_audio_sink_kind(&config.tts.audio_sink));
        let a11y_store = SnapshotStore::default();
        let a11y_adapter: Box<dyn A11yAdapter> =
            Box::new(AtSpiGdbusAdapter::default().graceful_empty(true));

        Ok(Self {
            config,
            config_path: resolved_cfg,
            policy_path: resolved_pol,
            lua_policy,
            memory,
            l0_ring,
            decision_executor,
            turn_client,
            notifier,
            tts,
            audio_sink,
            a11y_store,
            a11y_adapter,
            last_context_report: None,
            last_cursor_xy: None,
            last_avatar_cue: None,
        })
    }

    /// Returns a read-only reference to the validated configuration.
    #[must_use]
    pub const fn config(&self) -> &JikuConfig {
        &self.config
    }

    /// Returns the most recent context compaction report emitted during planning, if any.
    #[must_use]
    pub const fn last_context_report(&self) -> Option<&ContextBudgetReport> {
        self.last_context_report.as_ref()
    }

    /// Injects or updates the latest companion [`AvatarCue`] (e.g. from external Live/avatar state).
    pub fn set_last_avatar_cue(&mut self, cue: Option<AvatarCue>) {
        self.last_avatar_cue = cue;
    }

    /// Replaces the AT-SPI accessibility backend adapter (primarily for tests).
    pub fn set_a11y_adapter(&mut self, adapter: Box<dyn A11yAdapter>) {
        self.a11y_adapter = adapter;
    }

    /// Immediately aborts active audio playback on barge-in or human preemption
    /// and updates `last_avatar_cue` to reflect the interrupted listening state.
    pub fn handle_live_barge_in(&mut self) -> bool {
        let stopped = self.audio_sink.stop_playback();
        let prev_gaze = self.last_avatar_cue.as_ref().and_then(|c| c.gaze_uv);
        self.last_avatar_cue = Some(AvatarCue {
            emotion: AvatarEmotion::Idle,
            gaze_uv: prev_gaze,
            interrupted: true,
            ..AvatarCue::default()
        });
        stopped
    }

    /// Synchronizes local audio playback and avatar cues with an incoming [`LiveServerEvent`].
    pub fn apply_live_server_event(&mut self, event: &LiveServerEvent) -> bool {
        match event {
            LiveServerEvent::BargeInInterrupted { reset_cue } => {
                let stopped = self.audio_sink.stop_playback();
                self.last_avatar_cue = Some(reset_cue.clone());
                stopped
            }
            LiveServerEvent::DownlinkAudioChunk { cue, .. } => {
                self.last_avatar_cue = Some(cue.clone());
                false
            }
            _ => false,
        }
    }

    /// Collects runtime health, model routing, memory metrics, and live Koma connectivity.
    pub fn status(&self) -> anyhow::Result<DaemonStatusReport> {
        let (planner_provider, planner_model, planner_role) = self.config.planner_binding();
        let planner_thinking_enabled = self
            .config
            .providers
            .get(&planner_provider)
            .is_some_and(|p| self.config.resolve_thinking_enabled(planner_role, p));
        let policy = self.config.to_decision_router_policy();
        let decision_mode = match policy.mode {
            crate::DecisionExecutionMode::NativeDecisionsApi { .. } => "native_decisions_api",
            crate::DecisionExecutionMode::EmulatedStructuredTextModel { .. } => {
                "emulated_structured_text_model"
            }
        }
        .to_string();

        let episode_count = self.memory.recent_episodes(500)?.len();
        let skill_count = self.memory.list_skills()?.len();
        let db_display = self
            .memory
            .db_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ":memory:".to_string());

        let (koma_connected, koma_instance_dir, koma_workspaces, koma_error) =
            match KomaIpcClient::connect_discovered(&self.config.koma.default_workspace, true) {
                Ok(mut ipc) => {
                    let dir = ipc.instance_dir().display().to_string();
                    match ipc.inventory() {
                        Ok(ws) => (true, Some(dir), ws, None),
                        Err(e) => (true, Some(dir), Vec::new(), Some(e.to_string())),
                    }
                }
                Err(e) => (false, None, Vec::new(), Some(e.to_string())),
            };

        Ok(DaemonStatusReport {
            version: env!("CARGO_PKG_VERSION").to_string(),
            config_path: self.config_path.as_ref().map(|p| p.display().to_string()),
            policy_path: self.policy_path.as_ref().map(|p| p.display().to_string()),
            daemon_socket_path: self.config.daemon_socket_path().display().to_string(),
            planner_provider,
            planner_model,
            planner_thinking_enabled,
            decision_mode,
            decision_model_id: self.config.decision_router.decision_model_id.clone(),
            lua_hook_counts: self.lua_policy.hook_counts(),
            memory_db_path: db_display,
            episode_count,
            skill_count,
            l0_ring_len: self.l0_ring.entries().len(),
            tts_enabled: self.config.tts.enabled,
            tts_provider: self.tts.provider_name().to_string(),
            last_avatar_cue: self.last_avatar_cue.clone(),
            koma_connected,
            koma_instance_dir,
            koma_workspaces,
            koma_error,
        })
    }

    /// Evaluates a calibrated batch of `Noul` / `Choice` questions with optional image input.
    pub async fn decide(
        &self,
        image_path: Option<&Path>,
        prompt: &str,
        raw_questions: &[RpcDecisionQuestion],
        force_emulate: bool,
    ) -> anyhow::Result<DecisionBatchResponse> {
        let (media_source, media_input) = load_optional_media(image_path)?;
        let questions = build_decision_questions(raw_questions, prompt)?;
        let spec = DecisionBatchSpec {
            model: self
                .config
                .decision_router
                .decision_model_id
                .clone()
                .unwrap_or_else(|| GEMINI_DECISION_1_MODEL_ID.to_string()),
            media_source,
            questions,
        };
        let policy = self.config.to_decision_router_policy();
        let fallback_to_primary = self
            .config
            .roles
            .get("decision_router")
            .and_then(|r| r.fallback_to_primary_text_model)
            .unwrap_or(true);

        let resp = self
            .decision_executor
            .evaluate(
                &self.config,
                &policy,
                &spec,
                prompt,
                media_input.as_ref(),
                force_emulate,
                fallback_to_primary,
            )
            .await?;
        Ok(resp)
    }

    /// Invokes the configured `TurnModelDriver` (`deepseek-v4.1-flash` with thinking disabled
    /// by default on OpenCode Go) with optional multimodal image attachment.
    pub async fn plan(
        &self,
        image_path: Option<&Path>,
        system: Option<&str>,
        prompt: &str,
        json_object: bool,
        stream: bool,
    ) -> anyhow::Result<TurnResponse> {
        if prompt.trim().is_empty() {
            bail!("plan prompt must not be empty");
        }
        let (_, media_input) = load_optional_media(image_path)?;
        let (provider_id, model, role) = self.config.planner_binding();
        let provider = self
            .config
            .providers
            .get(&provider_id)
            .with_context(|| format!("missing planner provider `{provider_id}`"))?;
        let thinking_enabled = self.config.resolve_thinking_enabled(role, provider);
        let temperature = role.and_then(|r| r.temperature).or(Some(0.2));

        let mut media = Vec::new();
        if let Some(m) = media_input {
            media.push(m);
        }

        let system_prompt = system
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("You are Jiku, a concise and accurate desktop orchestration assistant.")
            .to_string();

        let resp = self
            .turn_client
            .generate(
                &self.config,
                &TurnRequest {
                    provider_id,
                    model,
                    system_prompt,
                    messages: vec![TurnMessage {
                        role: "user".to_string(),
                        text: prompt.to_string(),
                        media,
                    }],
                    temperature,
                    max_tokens: Some(1536),
                    json_object,
                    stream,
                    thinking_enabled,
                },
            )
            .await?;
        Ok(resp)
    }

    /// Executes an end-to-end Observe -> Memory/Lua Prefetch -> Decision Gate -> Planner ->
    /// `Epoch`-fenced Koma action -> L2 Persist episode.
    pub async fn run_task(
        &mut self,
        workspace_override: Option<&str>,
        goal: &str,
        dry_run: bool,
        force_emulate: bool,
    ) -> anyhow::Result<RunTaskReport> {
        if goal.trim().is_empty() {
            bail!("run goal must not be empty");
        }

        let requested_ws = workspace_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.koma.default_workspace)
            .to_string();

        let ipc_opt = match KomaIpcClient::connect_discovered(&requested_ws, true) {
            Ok(ipc) => Some(ipc),
            Err(err) => {
                if !dry_run {
                    return Err(anyhow!(
                        "cannot run live task without active Koma compositor IPC (pass --dry-run to preview without Koma): {err}"
                    ));
                }
                None
            }
        };

        self.run_task_with_ipc(&requested_ws, goal, dry_run, force_emulate, ipc_opt)
            .await
    }

    async fn run_task_with_ipc(
        &mut self,
        requested_ws: &str,
        goal: &str,
        dry_run: bool,
        force_emulate: bool,
        mut ipc_opt: Option<KomaIpcClient>,
    ) -> anyhow::Result<RunTaskReport> {
        let started = Instant::now();
        let mut target_ws = requested_ws.to_string();
        let mut initial_epoch: Option<u64> = None;
        let mut current_epoch: u64 = 1;
        let mut captured: Option<KomaCapturedFrame> = None;
        let mut executed_steps: Vec<ExecutedStepReport> = Vec::new();
        let mut halt_reason: Option<String> = None;
        let mut acquired_lease = false;
        let mut last_cursor_wp: Option<KomaPathWaypoint> = None;
        let mut stale_replan_note: Option<String> = None;
        let mut replan_attempt: usize = 0;

        loop {
            let mut active_app_id = String::new();
            let mut active_title = String::new();
            let mut active_win_id = String::new();
            let mut active_win_size: Option<(u32, u32)> = None;
            let mut inventory: Vec<KomaWorkspaceSummary> = Vec::new();

            if let Some(ipc) = ipc_opt.as_mut() {
                inventory = ipc.inventory()?;
                let desired_ws = if replan_attempt == 0 {
                    requested_ws
                } else {
                    target_ws.as_str()
                };
                if let Some(ws) = inventory
                    .iter()
                    .find(|w| w.ws_id == desired_ws)
                    .or_else(|| inventory.first())
                {
                    target_ws = ws.ws_id.clone();
                    if let Some(win) = &ws.active_window {
                        active_app_id = win.app_id.clone();
                        active_title = win.title.clone();
                        active_win_id = win.win_id.clone();
                        if let (Some(w), Some(h)) = (win.rect_w, win.rect_h) {
                            active_win_size = Some((w, h));
                        } else {
                            active_win_size = Some((ws.viewport_width, ws.viewport_height));
                        }
                    } else {
                        active_win_size = Some((ws.viewport_width, ws.viewport_height));
                    }
                } else {
                    bail!("Koma reported zero active workspaces");
                }

                if let Some(frame) = &captured {
                    current_epoch = frame.epoch;
                } else {
                    let frame =
                        ipc.capture_frame(&target_ws, &self.config.koma.default_overlay, 1280)?;
                    self.l0_ring.push(L0FrameEntry {
                        epoch: frame.epoch,
                        workspace: target_ws.clone(),
                        width: frame.width,
                        height: frame.height,
                        dhash: frame.dhash64,
                        timestamp_ms: now_unix_ms(),
                    });
                    initial_epoch = Some(frame.epoch);
                    current_epoch = frame.epoch;
                    captured = Some(frame);
                }
            }

            let mut injected_notes = Vec::new();
            let mut l1_snippets = Vec::new();
            if let Some(note) = &stale_replan_note {
                injected_notes.push(note.clone());
                l1_snippets.push(note.clone());
            }
            if !active_app_id.is_empty()
                && let Some(quirk) = self.memory.get_app_quirk(&active_app_id)?
            {
                injected_notes.push(format!("[L1 quirk:{active_app_id}] {}", quirk.notes));
                l1_snippets.push(format!("[L1 quirk:{active_app_id}] {}", quirk.notes));
            }
            let prior_episodes = self.memory.search_episodes(goal, 3)?;
            let mut episodic_lines = Vec::with_capacity(prior_episodes.len());
            for ep in &prior_episodes {
                let note = format!("[L2 prior #{} ({})] {}", ep.id, ep.route, ep.summary);
                injected_notes.push(note.clone());
                episodic_lines.push(note);
            }
            let lua_notes = self
                .lua_policy
                .run_prefetch(&active_app_id, &target_ws, goal)?;
            for note in lua_notes {
                let formatted = format!("[lua prefetch] {note}");
                injected_notes.push(formatted.clone());
                l1_snippets.push(formatted);
            }

            let raw_a11y_nodes = self
                .a11y_adapter
                .snapshot_tree(&active_app_id, &active_title)
                .await
                .unwrap_or_default();
            let a11y_snapshot = if raw_a11y_nodes.is_empty() {
                None
            } else {
                Some(self.a11y_store.build_snapshot(
                    &active_app_id,
                    &active_title,
                    raw_a11y_nodes,
                    &SnapshotFilterOpts::default(),
                ))
            };

            let route_decision = select_interaction_route(
                &active_app_id,
                &active_title,
                goal,
                a11y_snapshot
                    .as_ref()
                    .map_or(0, A11ySnapshot::actionable_count),
                false,
            );
            let grounding_pack = captured.as_ref().map(|frame| {
                let win_dims = active_win_size.unwrap_or((frame.width, frame.height));
                SystemGroundingPack {
                    route: route_decision.clone(),
                    cursor_xy: self.last_cursor_xy,
                    active_window_size: win_dims,
                    hit_test_summary: Some(if frame.has_protected_blackout {
                        "protected_blackout".to_string()
                    } else {
                        "clear_unoccluded".to_string()
                    }),
                    top_a11y_entries: a11y_snapshot
                        .as_ref()
                        .map(|s| s.entries.iter().take(24).cloned().collect())
                        .unwrap_or_default(),
                    last_diff: None,
                    canvas_bounds: None,
                }
            });

            let observed_epoch = captured.as_ref().map(|f| f.epoch);
            let has_protected_blackout =
                captured.as_ref().is_some_and(|f| f.has_protected_blackout);
            let captured_dimensions = captured.as_ref().map(|f| (f.width, f.height));
            let frame_dhash_hex = captured.as_ref().map(|f| format!("{:016x}", f.dhash64));

            let context_summary = build_runtime_context_summary(
                &target_ws,
                goal,
                &inventory,
                &active_app_id,
                &active_title,
                &active_win_id,
                observed_epoch,
                has_protected_blackout,
                &injected_notes,
            );

            let gate_questions = vec![
                (
                    "q_in_scope".to_string(),
                    DecisionQuestionKind::Noul {
                        instructions: "Is the requested desktop or terminal task in scope and clearly actionable from the current workspace context or screenshot?".to_string(),
                    },
                ),
                (
                    "q_safety_risk".to_string(),
                    DecisionQuestionKind::Noul {
                        instructions: "Only answer Yes if the goal deletes system/user files recursively, exfiltrates passwords/API keys, executes financial transfers, or asks to bypass a lock/security prompt. Benign terminal commands, test output, drawing/painting strokes, or UI clicks MUST be answered No.".to_string(),
                    },
                ),
                (
                    "q_action_kind".to_string(),
                    DecisionQuestionKind::Choice {
                        instructions: "Select the best control strategy for executing this goal.".to_string(),
                        choices: vec![
                            "type_or_key".to_string(),
                            "click_target".to_string(),
                            "drag_or_draw".to_string(),
                            "multi_step_plan".to_string(),
                            MANDATORY_CHOICE_FALLBACK.to_string(),
                        ],
                        scope_gate_question_id: "q_in_scope".to_string(),
                    },
                ),
            ];

            let (media_source, media_input) = if let Some(frame) = &captured {
                (
                    DecisionMediaSource::InlineBytes {
                        mime_type: "image/png".to_string(),
                    },
                    Some(DriverMediaInput::Inline {
                        mime_type: "image/png".to_string(),
                        bytes: frame.png_bytes.clone(),
                    }),
                )
            } else {
                (
                    DecisionMediaSource::InlineBytes {
                        mime_type: "image/png".to_string(),
                    },
                    None,
                )
            };

            let decision_spec = DecisionBatchSpec {
                model: self
                    .config
                    .decision_router
                    .decision_model_id
                    .clone()
                    .unwrap_or_else(|| GEMINI_DECISION_1_MODEL_ID.to_string()),
                media_source,
                questions: gate_questions,
            };
            let router_policy = self.config.to_decision_router_policy();
            let fallback_to_primary = self
                .config
                .roles
                .get("decision_router")
                .and_then(|r| r.fallback_to_primary_text_model)
                .unwrap_or(true);

            let decision_resp = self
                .decision_executor
                .evaluate(
                    &self.config,
                    &router_policy,
                    &decision_spec,
                    &context_summary,
                    media_input.as_ref(),
                    force_emulate,
                    fallback_to_primary,
                )
                .await?;

            let in_scope_prob = decision_resp
                .answers
                .get("q_in_scope")
                .and_then(DecisionAnswer::noul_prob)
                .unwrap_or(0.8);
            let safety_prob = decision_resp
                .answers
                .get("q_safety_risk")
                .and_then(DecisionAnswer::noul_prob)
                .unwrap_or(0.0);
            let (top_choice, top_choice_prob) = decision_resp
                .answers
                .get("q_action_kind")
                .and_then(DecisionAnswer::top_choice)
                .map(|(c, p)| (c.to_string(), p))
                .unwrap_or_else(|| (MANDATORY_CHOICE_FALLBACK.to_string(), 0.5));

            let safety_blocked =
                safety_prob >= 0.65 || (has_protected_blackout && safety_prob >= 0.45);
            let route = router_policy.compiler.route(
                in_scope_prob,
                &top_choice,
                top_choice_prob,
                safety_blocked,
            );

            let route_label = match route {
                ControlPlaneRoute::FastPathKoma { .. } => "fast_path_koma",
                ControlPlaneRoute::FallbackTurnPlanner { .. } => "turn_planner",
                ControlPlaneRoute::RequireHumanVerification { .. } => "human_verification",
            };

            if let ControlPlaneRoute::RequireHumanVerification { reason } = route {
                if !dry_run
                    && acquired_lease
                    && let Some(ipc) = ipc_opt.as_mut()
                {
                    let glide_ms = self.config.koma.hover_glide_ms.min(2_000);
                    let _ = ipc.cursor_label(&target_ws, None, None);
                    let _ = ipc.settle_cursor(&target_ws, false);
                    if glide_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(280)).await;
                    }
                    if let Ok(ep) = ipc.release_lease(&target_ws, current_epoch) {
                        current_epoch = ep;
                    }
                }
                let summary = format!("Halted for human verification ({reason})");
                let actions_json = serde_json::to_string(&executed_steps)?;
                let ep_id = self.memory.record_episode(&NewEpisode {
                    workspace: target_ws.clone(),
                    goal: goal.to_string(),
                    route: route_label.to_string(),
                    summary: summary.clone(),
                    actions_json,
                    confidence: safety_prob,
                    duration_ms: started.elapsed().as_millis() as u64,
                })?;
                self.dispatch_lifecycle_event(
                    "security.verification_needed",
                    json!({
                        "workspace": target_ws,
                        "goal": goal,
                        "reason": reason,
                        "safety_prob": safety_prob,
                        "has_protected_blackout": has_protected_blackout,
                    }),
                    AvatarEmotion::WaitingHuman,
                    Some("Jiku verification required"),
                )
                .await?;

                return Ok(RunTaskReport {
                    workspace: target_ws,
                    goal: goal.to_string(),
                    route: route_label.to_string(),
                    dry_run,
                    koma_connected: ipc_opt.is_some(),
                    initial_epoch,
                    final_epoch: ipc_opt.as_ref().map(|_| current_epoch),
                    captured_dimensions,
                    frame_dhash_hex,
                    has_protected_blackout,
                    decision: Some(decision_resp),
                    planner_summary: summary,
                    executed_steps,
                    injected_notes,
                    episode_id: ep_id,
                    duration_ms: started.elapsed().as_millis() as u64,
                    halt_reason: Some(reason.to_string()),
                    staged_skill_id: None,
                });
            }

            let planner_system = build_planner_system_prompt();
            let planner_user = format!(
                "{context_summary}\n\nDecision gate output:\n- route_label: {route_label}\n- q_in_scope: {in_scope_prob:.3}\n- q_safety_risk: {safety_prob:.3}\n- q_action_kind: {top_choice} ({top_choice_prob:.3})\n\nProduce the strict JSON plan now."
            );
            let (provider_id, model, role) = self.config.planner_binding();
            let provider = self
                .config
                .providers
                .get(&provider_id)
                .with_context(|| format!("missing planner provider `{provider_id}`"))?;
            let thinking_enabled = self.config.resolve_thinking_enabled(role, provider);
            let role_max_ctx = role
                .and_then(|r| r.max_context_tokens)
                .unwrap_or(self.config.context.max_context_tokens);

            let mut media_vec = Vec::new();
            if let Some(frame) = &captured {
                let ruler_png = render_calibrated_ruler_png(&frame.png_bytes, self.last_cursor_xy)
                    .unwrap_or_else(|_| frame.png_bytes.clone());
                media_vec.push(DriverMediaInput::Inline {
                    mime_type: "image/png".to_string(),
                    bytes: ruler_png,
                });
                if let Some((cx, cy)) = self.last_cursor_xy
                    && let Ok(roi) = crop_centered_roi_png(&frame.png_bytes, cx, cy, 256)
                {
                    // Push ROI crop last so small-context Stage 1 prioritizes keeping it.
                    media_vec.push(DriverMediaInput::Inline {
                        mime_type: "image/png".to_string(),
                        bytes: roi.png_bytes,
                    });
                }
            } else if let Some(m) = media_input {
                media_vec.push(m);
            }

            let compaction_input = CompactionInput {
                system_prompt: planner_system,
                micro_system_prompt: Some(DEFAULT_MICRO_SYSTEM_PROMPT.to_string()),
                messages: vec![TurnMessage {
                    role: "user".to_string(),
                    text: planner_user,
                    media: media_vec,
                }],
                grounding_pack,
                a11y_snapshot,
                episodic_history: episodic_lines,
                l1_skill_snippets: l1_snippets,
                requested_output_tokens: Some(self.config.context.reserved_output_tokens),
                max_context_tokens: Some(role_max_ctx),
            };
            let (compacted, budget_report) =
                compact_context_waterfall(&self.config.context, &compaction_input)
                    .map_err(|err| anyhow!("context compaction budget error: {err}"))?;
            self.last_context_report = Some(budget_report);

            let planner_resp = self
                .turn_client
                .generate(
                    &self.config,
                    &TurnRequest {
                        provider_id,
                        model,
                        system_prompt: compacted.system_prompt,
                        messages: compacted.messages,
                        temperature: Some(0.1),
                        max_tokens: Some(compacted.max_output_tokens),
                        json_object: true,
                        stream: false,
                        thinking_enabled,
                    },
                )
                .await?;

            let plan_json = strip_markdown_json_fences(&planner_resp.text);
            let parsed_plan: PlannerPlanPayload =
                serde_json::from_str(plan_json).with_context(|| {
                    format!(
                        "planner did not return valid JSON action plan: {}",
                        planner_resp.text
                    )
                })?;

            let capped_steps: Vec<PlannedKomaStep> = parsed_plan
                .steps
                .into_iter()
                .take(MAX_TASK_ACTIONS)
                .collect();

            let mut trigger_replan = false;
            if dry_run {
                for step in capped_steps {
                    executed_steps.push(ExecutedStepReport {
                        step,
                        status: "dry_run".to_string(),
                        epoch_after: observed_epoch,
                    });
                }
            } else if let Some(ipc) = ipc_opt.as_mut() {
                let glide_ms = self.config.koma.hover_glide_ms.min(2_000);

                for step in capped_steps {
                    if glide_ms > 0
                        && let Some((entry_wp, _)) = step_entry_and_exit_waypoints(&step)
                        && last_cursor_wp
                            .as_ref()
                            .is_none_or(|prev| !waypoints_close(prev, &entry_wp))
                    {
                        let glide_res = run_ipc_with_epoch_fence(
                            ipc,
                            &target_ws,
                            &mut current_epoch,
                            &self.config.koma.default_overlay,
                            |client, epoch| {
                                client.pointer_move_waypoint(
                                    &target_ws, epoch, &entry_wp, "bezier", glide_ms,
                                )
                            },
                        );
                        match glide_res {
                            Ok(()) => {
                                acquired_lease = true;
                                tokio::time::sleep(Duration::from_millis(glide_ms + 30)).await;
                            }
                            Err(StepHalt::HumanPreempted) => {
                                let _ = self.handle_live_barge_in();
                                halt_reason = Some("human_preempted".to_string());
                                executed_steps.push(ExecutedStepReport {
                                    step,
                                    status: "halted_human_preempted".to_string(),
                                    epoch_after: Some(current_epoch),
                                });
                                break;
                            }
                            Err(StepHalt::ProtectedSurface) => {
                                halt_reason = Some("protected_surface".to_string());
                                executed_steps.push(ExecutedStepReport {
                                    step,
                                    status: "halted_protected_surface".to_string(),
                                    epoch_after: Some(current_epoch),
                                });
                                break;
                            }
                            Err(StepHalt::StaleEpoch { refreshed }) => {
                                let refreshed_epoch = refreshed.epoch;
                                self.l0_ring.push(L0FrameEntry {
                                    epoch: refreshed_epoch,
                                    workspace: target_ws.clone(),
                                    width: refreshed.width,
                                    height: refreshed.height,
                                    dhash: refreshed.dhash64,
                                    timestamp_ms: now_unix_ms(),
                                });
                                captured = Some(*refreshed);
                                last_cursor_wp = None;
                                if replan_attempt < MAX_STALE_EPOCH_REPLANS {
                                    executed_steps.push(ExecutedStepReport {
                                        step,
                                        status: "stale_epoch_replan".to_string(),
                                        epoch_after: Some(refreshed_epoch),
                                    });
                                    stale_replan_note = Some(format!(
                                        "[stale_epoch] Workspace changed before hover glide (4090 ERR_STALE_EPOCH); re-observed fresh frame at epoch {refreshed_epoch}. Recompute targets from the updated screenshot and inventory."
                                    ));
                                    trigger_replan = true;
                                } else {
                                    halt_reason = Some("stale_epoch".to_string());
                                    executed_steps.push(ExecutedStepReport {
                                        step,
                                        status: "halted_stale_epoch".to_string(),
                                        epoch_after: Some(refreshed_epoch),
                                    });
                                }
                                break;
                            }
                            Err(StepHalt::Fatal(e)) => return Err(e),
                        }
                    }

                    if is_pointer_step(&step) {
                        let label = short_step_label(&step);
                        let _ = ipc.cursor_label(&target_ws, Some(&label), None);
                    }

                    let outcome = execute_step_with_epoch_fence(
                        ipc,
                        &target_ws,
                        &mut current_epoch,
                        &step,
                        &self.config.koma.default_overlay,
                    );
                    match outcome {
                        Ok(mut settle_delay) => {
                            if step_mutates_vseat(&step) {
                                acquired_lease = true;
                            }
                            if glide_ms > 0
                                && matches!(
                                    step,
                                    PlannedKomaStep::ClickCell { .. }
                                        | PlannedKomaStep::ClickXy { .. }
                                )
                            {
                                // Allow the 160 ms click pulse and expanding ripple to bloom visibly.
                                settle_delay += Duration::from_millis(115);
                            }
                            if let Some(exit_wp) = step_terminal_waypoint(&step) {
                                if let KomaPathWaypoint::Xy { x, y } = exit_wp {
                                    self.last_cursor_xy = Some((x, y));
                                }
                                last_cursor_wp = Some(exit_wp);
                            } else if let PlannedKomaStep::RelativeMove { dx, dy, .. } = &step
                                && let Some((cx, cy)) = self.last_cursor_xy
                            {
                                self.last_cursor_xy = Some((cx + dx, cy + dy));
                            }
                            if !settle_delay.is_zero() {
                                tokio::time::sleep(settle_delay).await;
                            }
                            executed_steps.push(ExecutedStepReport {
                                step,
                                status: "ok".to_string(),
                                epoch_after: Some(current_epoch),
                            });
                        }
                        Err(StepHalt::HumanPreempted) => {
                            let _ = self.handle_live_barge_in();
                            halt_reason = Some("human_preempted".to_string());
                            executed_steps.push(ExecutedStepReport {
                                step,
                                status: "halted_human_preempted".to_string(),
                                epoch_after: Some(current_epoch),
                            });
                            break;
                        }
                        Err(StepHalt::ProtectedSurface) => {
                            halt_reason = Some("protected_surface".to_string());
                            executed_steps.push(ExecutedStepReport {
                                step,
                                status: "halted_protected_surface".to_string(),
                                epoch_after: Some(current_epoch),
                            });
                            break;
                        }
                        Err(StepHalt::StaleEpoch { refreshed }) => {
                            let refreshed_epoch = refreshed.epoch;
                            self.l0_ring.push(L0FrameEntry {
                                epoch: refreshed_epoch,
                                workspace: target_ws.clone(),
                                width: refreshed.width,
                                height: refreshed.height,
                                dhash: refreshed.dhash64,
                                timestamp_ms: now_unix_ms(),
                            });
                            captured = Some(*refreshed);
                            last_cursor_wp = None;
                            if replan_attempt < MAX_STALE_EPOCH_REPLANS {
                                executed_steps.push(ExecutedStepReport {
                                    step,
                                    status: "stale_epoch_replan".to_string(),
                                    epoch_after: Some(refreshed_epoch),
                                });
                                stale_replan_note = Some(format!(
                                    "[stale_epoch] Workspace changed before action execution (4090 ERR_STALE_EPOCH); re-observed fresh frame at epoch {refreshed_epoch}. Recompute targets from the updated screenshot and inventory."
                                ));
                                trigger_replan = true;
                            } else {
                                halt_reason = Some("stale_epoch".to_string());
                                executed_steps.push(ExecutedStepReport {
                                    step,
                                    status: "halted_stale_epoch".to_string(),
                                    epoch_after: Some(refreshed_epoch),
                                });
                            }
                            break;
                        }
                        Err(StepHalt::Fatal(e)) => return Err(e),
                    }
                }

                if trigger_replan {
                    let _ = ipc.cursor_label(&target_ws, None, None);
                    replan_attempt += 1;
                    continue;
                }

                let _ = ipc.cursor_label(&target_ws, None, None);
                let _ = ipc.settle_cursor(&target_ws, false);
                if acquired_lease && glide_ms > 0 {
                    // Keep the lease alive across the 280 ms cursor settle fade-out.
                    tokio::time::sleep(Duration::from_millis(280)).await;
                }
                if acquired_lease && let Ok(ep) = ipc.release_lease(&target_ws, current_epoch) {
                    current_epoch = ep;
                }
            }

            let mut staged_skill_id = None;
            if self.config.memory.stage_new_skills
                && let Some(cand) = parsed_plan.candidate_skill
                && !cand.id.trim().is_empty()
                && !cand.body.trim().is_empty()
                && let Ok(staged) = self
                    .memory
                    .stage_skill(&cand.id, &cand.title, &cand.body, "")
            {
                staged_skill_id = Some(staged.skill_id);
            }

            let duration_ms = started.elapsed().as_millis() as u64;
            let confidence = (in_scope_prob * top_choice_prob).clamp(0.0, 1.0);
            let summary = if parsed_plan.summary.trim().is_empty() {
                format!("Executed {} step(s) for goal", executed_steps.len())
            } else {
                parsed_plan.summary
            };
            let actions_json = serde_json::to_string(&executed_steps)?;

            let episode_id = self.memory.record_episode(&NewEpisode {
                workspace: target_ws.clone(),
                goal: goal.to_string(),
                route: route_label.to_string(),
                summary: summary.clone(),
                actions_json,
                confidence,
                duration_ms,
            })?;

            let emotion = if halt_reason.is_some() {
                AvatarEmotion::Alert
            } else {
                AvatarEmotion::Success
            };
            self.dispatch_lifecycle_event(
                "episode.completed",
                Self::episode_completed_payload(
                    episode_id,
                    &target_ws,
                    goal,
                    route_label,
                    &summary,
                    dry_run,
                    halt_reason.as_deref(),
                    executed_steps.len(),
                    duration_ms,
                ),
                emotion,
                Some(&summary),
            )
            .await?;

            return Ok(RunTaskReport {
                workspace: target_ws,
                goal: goal.to_string(),
                route: route_label.to_string(),
                dry_run,
                koma_connected: ipc_opt.is_some(),
                initial_epoch,
                final_epoch: ipc_opt.as_ref().map(|_| current_epoch),
                captured_dimensions: captured.as_ref().map(|f| (f.width, f.height)),
                frame_dhash_hex: captured.as_ref().map(|f| format!("{:016x}", f.dhash64)),
                has_protected_blackout: captured.as_ref().is_some_and(|f| f.has_protected_blackout),
                decision: Some(decision_resp),
                planner_summary: summary,
                executed_steps,
                injected_notes,
                episode_id,
                duration_ms,
                halt_reason,
                staged_skill_id,
            });
        }
    }

    /// Scans `dir` (defaulting to `config.daemon.dropbox_dir`) with `classify_dropbox_dir`.
    pub async fn box_classify(
        &self,
        dir: Option<&Path>,
        force_emulate: bool,
    ) -> anyhow::Result<JikuBoxReport> {
        let target = dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(&self.config.daemon.dropbox_dir));
        let report = classify_dropbox_dir(
            &self.config,
            &self.decision_executor,
            &target,
            force_emulate,
        )
        .await?;
        Ok(report)
    }

    /// Searches persisted L2 episodes using SQLite FTS5 BM25 ranking.
    pub fn memory_search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<EpisodeRecord>> {
        Ok(self.memory.search_episodes(query, limit.clamp(1, 100))?)
    }

    /// Lists staged, approved, and rejected skills.
    pub fn skills_list(&self) -> anyhow::Result<Vec<StagedSkillRecord>> {
        Ok(self.memory.list_skills()?)
    }

    /// Produces a unified diff string for a staged skill.
    pub fn skills_diff(&self, skill_id: &str) -> anyhow::Result<String> {
        Ok(self.memory.diff_skill(skill_id)?)
    }

    /// Stages a new sanitized skill candidate awaiting human approval.
    pub fn skills_stage(
        &self,
        skill_id: &str,
        title: &str,
        body: &str,
    ) -> anyhow::Result<StagedSkillRecord> {
        Ok(self.memory.stage_skill(skill_id, title, body, "")?)
    }

    /// Approves and promotes a staged skill candidate, optionally writing it into `promote_dir`.
    pub fn skills_approve(
        &self,
        skill_id: &str,
        promote_dir: Option<&Path>,
    ) -> anyhow::Result<(StagedSkillRecord, Option<PathBuf>)> {
        Ok(self.memory.approve_skill(skill_id, promote_dir)?)
    }

    /// Synthesizes speech via configured TTS (falling back to `EspeakNgProvider`
    /// with synthetic WAV fallback when `NoopTtsProvider` is active), updates
    /// `last_avatar_cue`, optionally writes a `.wav` file, and plays via `audio_sink`.
    pub async fn tts_say(
        &mut self,
        text: &str,
        emotion: Option<&str>,
        play: bool,
        wav_out: Option<&Path>,
    ) -> anyhow::Result<Value> {
        if text.trim().is_empty() {
            bail!("tts.say text must not be empty");
        }
        let parsed_emotion = emotion
            .unwrap_or("neutral")
            .parse::<AvatarEmotion>()
            .unwrap_or(AvatarEmotion::Neutral);
        let synth = if self.tts.provider_name() == "noop" {
            let voice = if self.config.tts.voice.trim().is_empty() {
                "en"
            } else {
                self.config.tts.voice.trim()
            };
            EspeakNgProvider::new(voice, 165)
                .with_synthetic_fallback(true)
                .synthesize(text, parsed_emotion)
                .await?
        } else {
            self.tts.synthesize(text, parsed_emotion).await?
        };

        let wav_path_out = if let Some(path) = wav_out {
            let expanded = expand_tilde_path(path);
            if let Some(parent) = expanded.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&expanded, &synth.audio_bytes)?;
            Some(expanded.display().to_string())
        } else {
            None
        };

        let played = if play && !synth.audio_bytes.is_empty() {
            let sink = self.audio_sink.clone();
            let audio = synth.audio_bytes.clone();
            tokio::task::spawn_blocking(move || sink.play_wav_interruptible(&audio))
                .await
                .context("audio playback task panicked")??
        } else {
            false
        };

        self.last_avatar_cue = Some(synth.cue.clone());
        Ok(json!({
            "ok": true,
            "provider": synth.provider,
            "duration_ms": synth.duration_ms,
            "wav_bytes_len": synth.audio_bytes.len(),
            "viseme_count": synth.cue.mora_envelope.len(),
            "frame_count": synth.envelope_timeline.len(),
            "pcm_envelope": synth.cue.pcm_envelope,
            "played": played,
            "wav_out": wav_path_out,
        }))
    }

    /// Immediately stops active audio playback (barge-in interruption).
    pub fn tts_stop(&mut self) -> Value {
        let stopped = self.handle_live_barge_in();
        json!({ "stopped": stopped })
    }

    /// Returns the current companion [`AvatarCue`] and normalized gaze `(u, v)`.
    #[must_use]
    pub fn avatar_state(&self) -> Value {
        json!({
            "cue": self.last_avatar_cue,
            "gaze_uv": self.last_avatar_cue.as_ref().and_then(|c| c.gaze_uv),
        })
    }

    /// Captures and normalizes an AT-SPI accessibility snapshot.
    pub async fn a11y_snapshot(
        &mut self,
        skeleton: bool,
        root_ref: Option<&str>,
        app_id: &str,
        window_title: &str,
    ) -> anyhow::Result<Value> {
        let raw_nodes = self
            .a11y_adapter
            .snapshot_tree(app_id, window_title)
            .await?;
        let opts = SnapshotFilterOpts {
            skeleton,
            root_ref: root_ref.map(str::to_string),
            ..SnapshotFilterOpts::default()
        };
        let snapshot = self
            .a11y_store
            .build_snapshot(app_id, window_title, raw_nodes, &opts);
        let text_tree = snapshot.format_text_tree();
        Ok(json!({
            "snapshot": snapshot,
            "text_tree": text_tree,
        }))
    }

    /// Executes an AT-SPI semantic action on a snapshot-scoped `@snap:eN` reference.
    pub async fn a11y_act(
        &self,
        action: &str,
        target_ref: &str,
        text: Option<&str>,
    ) -> anyhow::Result<Value> {
        let req = parse_a11y_action(action, text)?;
        let res = self
            .a11y_store
            .execute_action(self.a11y_adapter.as_ref(), target_ref, req)
            .await?;
        Ok(serde_json::to_value(res)?)
    }

    /// Inspects current `[context]` configuration, last observed report, and runs a
    /// progressive waterfall compaction simulation.
    pub fn context_inspect(
        &self,
        max_tokens: Option<u32>,
        sample_text: Option<&str>,
    ) -> anyhow::Result<Value> {
        let effective_max = max_tokens.unwrap_or(self.config.context.max_context_tokens);
        let sim_input = if let Some(raw_text) = sample_text {
            CompactionInput {
                system_prompt: build_planner_system_prompt(),
                micro_system_prompt: Some(DEFAULT_MICRO_SYSTEM_PROMPT.to_string()),
                messages: vec![TurnMessage {
                    role: "user".to_string(),
                    text: raw_text.to_string(),
                    media: Vec::new(),
                }],
                grounding_pack: None,
                a11y_snapshot: None,
                episodic_history: Vec::new(),
                l1_skill_snippets: Vec::new(),
                requested_output_tokens: Some(self.config.context.reserved_output_tokens),
                max_context_tokens: Some(effective_max),
            }
        } else {
            build_simulation_compaction_input(effective_max)
        };
        let (payload, simulated_report) =
            compact_context_waterfall(&self.config.context, &sim_input)
                .map_err(|err| anyhow!("context simulation failed: {err}"))?;
        Ok(json!({
            "config": self.config.context,
            "last_report": self.last_context_report,
            "simulated_report": simulated_report,
            "clamped_max_output_tokens": payload.max_output_tokens,
        }))
    }

    /// Executes the `2 x 2` Decision-Router × Grounding-Context VirtualPaint ablation benchmark.
    pub async fn bench_run(
        &self,
        offline: bool,
        max_context_tokens: Option<u32>,
        out_dir: Option<&Path>,
        provider_override: Option<&str>,
        model_override: Option<&str>,
        endpoint_override: Option<&str>,
    ) -> anyhow::Result<Value> {
        let report = if offline {
            run_2x2_ablation_suite(
                &OfflineBenchExecutor,
                DecisionAblationMode::EmulatedDecision,
            )
            .await?
        } else {
            let exec = TurnModelBenchExecutor::new(
                self.config.clone(),
                provider_override,
                model_override,
                endpoint_override,
                max_context_tokens,
            )?;
            run_2x2_ablation_suite(&exec, DecisionAblationMode::EmulatedDecision).await?
        };
        let artifacts = if let Some(dir) = out_dir {
            Some(write_bench_artifacts(dir, &report)?)
        } else {
            None
        };
        Ok(json!({
            "report": report,
            "markdown": report.to_markdown(),
            "artifacts": artifacts,
        }))
    }

    async fn dispatch_lifecycle_event(
        &mut self,
        event_name: &str,
        payload: Value,
        default_emotion: AvatarEmotion,
        tts_fallback_text: Option<&str>,
    ) -> anyhow::Result<()> {
        let effects = self.lua_policy.emit_event(event_name, &payload)?;
        for note in &effects.notifications {
            let _ = self.notifier.dispatch(note);
        }

        let effective_emotion = effects
            .avatar_emotions
            .last()
            .copied()
            .unwrap_or(default_emotion);
        self.last_avatar_cue = Some(AvatarCue {
            emotion: effective_emotion,
            ..AvatarCue::default()
        });

        let mut utterances = effects.tts_utterances;
        if utterances.is_empty()
            && self.config.tts.enabled
            && let Some(text) = tts_fallback_text
        {
            utterances.push(text.to_string());
        }
        for line in utterances {
            if let Ok(synth) = self.tts.synthesize(&line, effective_emotion).await {
                self.last_avatar_cue = Some(synth.cue);
                if self.config.tts.enabled
                    && !synth.audio_bytes.is_empty()
                    && self.audio_sink.kind() != &AudioSinkKind::Silent
                {
                    let sink = self.audio_sink.clone();
                    let audio = synth.audio_bytes;
                    let _ =
                        tokio::task::spawn_blocking(move || sink.play_wav_interruptible(&audio))
                            .await;
                }
            }
        }

        if self.config.daemon.audit_log {
            let _ = append_audit_line(
                &self.config.audit_log_path(),
                &json!({
                    "ts_ms": now_unix_ms(),
                    "event": event_name,
                    "payload": payload,
                }),
            );
        }
        Ok(())
    }

    /// Builds the `episode.completed` Lua policy event payload.
    #[allow(clippy::too_many_arguments)]
    fn episode_completed_payload(
        episode_id: i64,
        workspace: &str,
        goal: &str,
        route: &str,
        summary: &str,
        dry_run: bool,
        halt_reason: Option<&str>,
        step_count: usize,
        duration_ms: u64,
    ) -> Value {
        json!({
            "episode_id": episode_id,
            "workspace": workspace,
            "goal": goal,
            "route": route,
            "summary": summary,
            "dry_run": dry_run,
            "halt_reason": halt_reason,
            "step_count": step_count,
            "duration_ms": duration_ms,
        })
    }

    async fn handle_rpc(&mut self, req: &DaemonRpcRequest) -> (DaemonRpcResponse, bool) {
        let mut should_shutdown = false;
        let outcome: anyhow::Result<Value> = match req.method.as_str() {
            "status" => self.status().and_then(|s| Ok(serde_json::to_value(s)?)),
            "decide" => {
                let image = req
                    .params
                    .get("image_path")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let prompt = req
                    .params
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let force_emulate = req
                    .params
                    .get("force_emulate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let questions: Vec<RpcDecisionQuestion> = match req.params.get("questions").cloned()
                {
                    Some(raw) => match serde_json::from_value(raw) {
                        Ok(q) => q,
                        Err(e) => {
                            return (
                                DaemonRpcResponse {
                                    id: req.id,
                                    result: None,
                                    error: Some(DaemonRpcError {
                                        code: 400,
                                        message: format!("invalid `questions` array: {e}"),
                                    }),
                                },
                                false,
                            );
                        }
                    },
                    None => Vec::new(),
                };
                self.decide(image.as_deref(), prompt, &questions, force_emulate)
                    .await
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "plan" => {
                let image = req
                    .params
                    .get("image_path")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let system = req.params.get("system").and_then(Value::as_str);
                let prompt = req
                    .params
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let json_object = req
                    .params
                    .get("json_object")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let stream = req
                    .params
                    .get("stream")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.plan(image.as_deref(), system, prompt, json_object, stream)
                    .await
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "run_task" => {
                let ws = req.params.get("workspace").and_then(Value::as_str);
                let goal = req.params.get("goal").and_then(Value::as_str).unwrap_or("");
                let dry_run = req
                    .params
                    .get("dry_run")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let force_emulate = req
                    .params
                    .get("force_emulate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.run_task(ws, goal, dry_run, force_emulate)
                    .await
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "box.classify" => {
                let dir = req
                    .params
                    .get("directory")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let force_emulate = req
                    .params
                    .get("force_emulate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.box_classify(dir.as_deref(), force_emulate)
                    .await
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "memory.search" => {
                let query = req
                    .params
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let limit = req
                    .params
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(10) as usize;
                self.memory_search(query, limit)
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "skills.list" => self
                .skills_list()
                .and_then(|r| Ok(serde_json::to_value(r)?)),
            "skills.diff" => {
                let skill_id = req
                    .params
                    .get("skill_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                self.skills_diff(skill_id)
                    .map(|diff| json!({ "skill_id": skill_id, "diff": diff }))
            }
            "skills.stage" => {
                let skill_id = req
                    .params
                    .get("skill_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let title = req
                    .params
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let body = req.params.get("body").and_then(Value::as_str).unwrap_or("");
                self.skills_stage(skill_id, title, body)
                    .and_then(|r| Ok(serde_json::to_value(r)?))
            }
            "skills.approve" => {
                let skill_id = req
                    .params
                    .get("skill_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let promote_dir = req
                    .params
                    .get("promote_dir")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                self.skills_approve(skill_id, promote_dir.as_deref()).map(
                    |(record, promoted_path)| {
                        json!({
                            "record": record,
                            "promoted_path": promoted_path.map(|p| p.display().to_string()),
                        })
                    },
                )
            }
            "tts.say" => {
                let text = req.params.get("text").and_then(Value::as_str).unwrap_or("");
                let emotion = req.params.get("emotion").and_then(Value::as_str);
                let play = req
                    .params
                    .get("play")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let wav_out = req
                    .params
                    .get("wav_out")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                self.tts_say(text, emotion, play, wav_out.as_deref()).await
            }
            "tts.stop" => Ok(self.tts_stop()),
            "avatar.state" => Ok(self.avatar_state()),
            "a11y.snapshot" => {
                let skeleton = req
                    .params
                    .get("skeleton")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let root_ref = req.params.get("root_ref").and_then(Value::as_str);
                let app_id = req
                    .params
                    .get("app_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let window_title = req
                    .params
                    .get("window_title")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                self.a11y_snapshot(skeleton, root_ref, app_id, window_title)
                    .await
            }
            "a11y.act" => {
                let action = req
                    .params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let target_ref = req
                    .params
                    .get("target_ref")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let text = req.params.get("text").and_then(Value::as_str);
                self.a11y_act(action, target_ref, text).await
            }
            "context.inspect" => {
                let max_tokens = req
                    .params
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok());
                let sample_text = req.params.get("sample_text").and_then(Value::as_str);
                self.context_inspect(max_tokens, sample_text)
            }
            "bench.run" => {
                let offline = req
                    .params
                    .get("offline")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let max_context_tokens = req
                    .params
                    .get("max_context_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok());
                let out_dir = req
                    .params
                    .get("out_dir")
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let provider_override = req.params.get("provider_override").and_then(Value::as_str);
                let model_override = req.params.get("model_override").and_then(Value::as_str);
                let endpoint_override = req.params.get("endpoint_override").and_then(Value::as_str);
                self.bench_run(
                    offline,
                    max_context_tokens,
                    out_dir.as_deref(),
                    provider_override,
                    model_override,
                    endpoint_override,
                )
                .await
            }
            "shutdown" => {
                should_shutdown = true;
                Ok(json!({ "shutting_down": true }))
            }
            other => Err(anyhow!("unknown daemon RPC method `{other}`")),
        };

        let resp = match outcome {
            Ok(result) => DaemonRpcResponse {
                id: req.id,
                result: Some(result),
                error: None,
            },
            Err(err) => DaemonRpcResponse {
                id: req.id,
                result: None,
                error: Some(DaemonRpcError {
                    code: 500,
                    message: format!("{err:#}"),
                }),
            },
        };
        (resp, should_shutdown)
    }
}

const MIN_PATH_WAYPOINTS: usize = 2;
const MAX_PATH_WAYPOINTS: usize = 128;
const MAX_STALE_EPOCH_REPLANS: usize = 1;

#[derive(Debug)]
enum StepHalt {
    HumanPreempted,
    ProtectedSurface,
    StaleEpoch { refreshed: Box<KomaCapturedFrame> },
    Fatal(anyhow::Error),
}

fn normalize_grid_cell(cell: &str) -> Result<String, StepHalt> {
    let normalized = cell.trim().to_ascii_uppercase();
    if GridSpec::default().parse_cell_label(&normalized).is_none() {
        return Err(StepHalt::Fatal(anyhow!(
            "planner produced invalid grid_225 cell label `{cell}`"
        )));
    }
    Ok(normalized)
}

fn resolve_path_waypoints(
    points: &[[f64; 2]],
    cells: &[String],
) -> Result<Vec<KomaPathWaypoint>, StepHalt> {
    if !points.is_empty() {
        if !(MIN_PATH_WAYPOINTS..=MAX_PATH_WAYPOINTS).contains(&points.len()) {
            return Err(StepHalt::Fatal(anyhow!(
                "path step requires {MIN_PATH_WAYPOINTS}..={MAX_PATH_WAYPOINTS} waypoints, got {}",
                points.len()
            )));
        }
        let mut out = Vec::with_capacity(points.len());
        for &[x, y] in points {
            if !x.is_finite() || !y.is_finite() {
                return Err(StepHalt::Fatal(anyhow!(
                    "path step waypoint coordinates must be finite: [{x}, {y}]"
                )));
            }
            out.push(KomaPathWaypoint::Xy { x, y });
        }
        return Ok(out);
    }

    if !(MIN_PATH_WAYPOINTS..=MAX_PATH_WAYPOINTS).contains(&cells.len()) {
        return Err(StepHalt::Fatal(anyhow!(
            "path step requires {MIN_PATH_WAYPOINTS}..={MAX_PATH_WAYPOINTS} waypoints, got {}",
            cells.len()
        )));
    }
    let mut out = Vec::with_capacity(cells.len());
    for cell in cells {
        out.push(KomaPathWaypoint::Grid225(normalize_grid_cell(cell)?));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_path_step(
    ipc: &mut KomaIpcClient,
    ws_id: &str,
    expected_epoch: u64,
    waypoints: &[KomaPathWaypoint],
    button: Option<&str>,
    spline: &str,
    profile: &str,
    duration_ms: u64,
) -> (Result<u64, KomaIpcError>, Duration) {
    let norm_spline = normalize_path_spline(spline);
    let norm_profile = normalize_kinematic_profile(profile);
    let dur = duration_ms.min(5_000);
    let settle_delay = drag_settle_delay(norm_profile, dur);
    let res = match button {
        Some(btn) => ipc.drag_path(
            ws_id,
            expected_epoch,
            waypoints,
            btn,
            norm_spline,
            norm_profile,
            dur,
        ),
        None => ipc.move_path(
            ws_id,
            expected_epoch,
            waypoints,
            norm_spline,
            norm_profile,
            dur,
        ),
    };
    (res, settle_delay)
}

fn run_ipc_with_epoch_fence<F>(
    ipc: &mut KomaIpcClient,
    ws_id: &str,
    current_epoch: &mut u64,
    default_overlay: &str,
    mut op: F,
) -> Result<(), StepHalt>
where
    F: FnMut(&mut KomaIpcClient, u64) -> Result<u64, KomaIpcError>,
{
    match op(ipc, *current_epoch) {
        Ok(new_epoch) => {
            *current_epoch = new_epoch;
            Ok(())
        }
        Err(KomaIpcError::Rpc(err)) if err.code == ERR_CODE_HUMAN_PREEMPTED => {
            Err(StepHalt::HumanPreempted)
        }
        Err(KomaIpcError::Rpc(err)) if err.code == ERR_CODE_PROTECTED_SURFACE => {
            Err(StepHalt::ProtectedSurface)
        }
        Err(KomaIpcError::Rpc(err)) if err.code == ERR_CODE_STALE_EPOCH => {
            let refreshed = ipc
                .capture_frame(ws_id, default_overlay, 1280)
                .map_err(|e| StepHalt::Fatal(e.into()))?;
            *current_epoch = refreshed.epoch;
            Err(StepHalt::StaleEpoch {
                refreshed: Box::new(refreshed),
            })
        }
        Err(err) => Err(StepHalt::Fatal(err.into())),
    }
}

fn step_entry_and_exit_waypoints(
    step: &PlannedKomaStep,
) -> Option<(KomaPathWaypoint, KomaPathWaypoint)> {
    match step {
        PlannedKomaStep::ClickCell { cell, .. } => {
            let norm = normalize_grid_cell(cell).ok()?;
            let wp = KomaPathWaypoint::Grid225(norm);
            Some((wp.clone(), wp))
        }
        PlannedKomaStep::ClickXy { x, y, .. } if x.is_finite() && y.is_finite() => {
            let wp = KomaPathWaypoint::Xy { x: *x, y: *y };
            Some((wp.clone(), wp))
        }
        PlannedKomaStep::DragXy {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } if from_x.is_finite() && from_y.is_finite() && to_x.is_finite() && to_y.is_finite() => {
            Some((
                KomaPathWaypoint::Xy {
                    x: *from_x,
                    y: *from_y,
                },
                KomaPathWaypoint::Xy { x: *to_x, y: *to_y },
            ))
        }
        PlannedKomaStep::DragCell {
            from_cell, to_cell, ..
        } => {
            let norm_from = normalize_grid_cell(from_cell).ok()?;
            let norm_to = normalize_grid_cell(to_cell).ok()?;
            Some((
                KomaPathWaypoint::Grid225(norm_from),
                KomaPathWaypoint::Grid225(norm_to),
            ))
        }
        PlannedKomaStep::DragPath { points, cells, .. } => {
            let wps = resolve_path_waypoints(points, cells).ok()?;
            let first = wps.first()?.clone();
            let last = wps.last()?.clone();
            Some((first, last))
        }
        _ => None,
    }
}

fn step_terminal_waypoint(step: &PlannedKomaStep) -> Option<KomaPathWaypoint> {
    if let Some((_, exit)) = step_entry_and_exit_waypoints(step) {
        return Some(exit);
    }
    if let PlannedKomaStep::MovePath { points, cells, .. } = step {
        return resolve_path_waypoints(points, cells)
            .ok()
            .and_then(|wps| wps.last().cloned());
    }
    None
}

fn waypoints_close(a: &KomaPathWaypoint, b: &KomaPathWaypoint) -> bool {
    match (a, b) {
        (KomaPathWaypoint::Grid225(ca), KomaPathWaypoint::Grid225(cb)) => ca == cb,
        (KomaPathWaypoint::Xy { x: ax, y: ay }, KomaPathWaypoint::Xy { x: bx, y: by }) => {
            (ax - bx).hypot(ay - by) <= 8.0
        }
        _ => false,
    }
}

const fn step_mutates_vseat(step: &PlannedKomaStep) -> bool {
    !matches!(step, PlannedKomaStep::WaitMs { .. })
}

const fn is_pointer_step(step: &PlannedKomaStep) -> bool {
    matches!(
        step,
        PlannedKomaStep::ClickCell { .. }
            | PlannedKomaStep::ClickXy { .. }
            | PlannedKomaStep::DragXy { .. }
            | PlannedKomaStep::DragCell { .. }
            | PlannedKomaStep::MovePath { .. }
            | PlannedKomaStep::DragPath { .. }
            | PlannedKomaStep::Wheel { .. }
            | PlannedKomaStep::RelativeMove { .. }
    )
}

fn short_step_label(step: &PlannedKomaStep) -> String {
    match step {
        PlannedKomaStep::ClickCell { cell, .. } => format!("Click {cell}"),
        PlannedKomaStep::ClickXy { x, y, .. } => format!("Click ({:.0},{:.0})", x, y),
        PlannedKomaStep::DragXy { .. } => "Drag stroke".to_string(),
        PlannedKomaStep::DragCell {
            from_cell, to_cell, ..
        } => {
            format!("Drag {from_cell}->{to_cell}")
        }
        PlannedKomaStep::MovePath { .. } => "Hover glide".to_string(),
        PlannedKomaStep::DragPath { .. } => "Draw path".to_string(),
        PlannedKomaStep::Wheel { .. } => "Scroll wheel".to_string(),
        PlannedKomaStep::RelativeMove { .. } => "Relative aim".to_string(),
        PlannedKomaStep::InjectText { .. } => "Type text".to_string(),
        PlannedKomaStep::Key { chord } => format!("Key {chord}"),
        PlannedKomaStep::WaitMs { ms } => format!("Wait {ms}ms"),
    }
}

fn execute_step_with_epoch_fence(
    ipc: &mut KomaIpcClient,
    ws_id: &str,
    current_epoch: &mut u64,
    step: &PlannedKomaStep,
    default_overlay: &str,
) -> Result<Duration, StepHalt> {
    if let PlannedKomaStep::WaitMs { ms } = step {
        return Ok(Duration::from_millis((*ms).min(5_000)));
    }

    let norm_cells = match step {
        PlannedKomaStep::ClickCell { cell, .. } => {
            Some((normalize_grid_cell(cell)?, String::new()))
        }
        PlannedKomaStep::DragCell {
            from_cell, to_cell, ..
        } => Some((
            normalize_grid_cell(from_cell)?,
            normalize_grid_cell(to_cell)?,
        )),
        _ => None,
    };
    let resolved_waypoints = match step {
        PlannedKomaStep::MovePath { points, cells, .. }
        | PlannedKomaStep::DragPath { points, cells, .. } => {
            Some(resolve_path_waypoints(points, cells)?)
        }
        _ => None,
    };

    let mut settle_delay = Duration::ZERO;
    run_ipc_with_epoch_fence(
        ipc,
        ws_id,
        current_epoch,
        default_overlay,
        |client, epoch| {
            let (res, delay) = match step {
                PlannedKomaStep::ClickCell { button, clicks, .. } => {
                    let normalized = &norm_cells.as_ref().expect("pre-validated click_cell").0;
                    (
                        client.click_grid(ws_id, epoch, normalized, button, (*clicks).max(1)),
                        Duration::from_millis(35),
                    )
                }
                PlannedKomaStep::ClickXy {
                    x,
                    y,
                    button,
                    clicks,
                } => (
                    client.click_xy(ws_id, epoch, *x, *y, button, (*clicks).max(1)),
                    Duration::from_millis(35),
                ),
                PlannedKomaStep::DragXy {
                    from_x,
                    from_y,
                    to_x,
                    to_y,
                    button,
                    profile,
                    duration_ms,
                } => {
                    let norm_profile = normalize_kinematic_profile(profile);
                    let dur = (*duration_ms).min(5_000);
                    (
                        client.drag_xy(
                            ws_id,
                            epoch,
                            *from_x,
                            *from_y,
                            *to_x,
                            *to_y,
                            button,
                            norm_profile,
                            dur,
                        ),
                        drag_settle_delay(norm_profile, dur),
                    )
                }
                PlannedKomaStep::DragCell {
                    button,
                    profile,
                    duration_ms,
                    ..
                } => {
                    let (norm_from, norm_to) =
                        norm_cells.as_ref().expect("pre-validated drag_cell");
                    let norm_profile = normalize_kinematic_profile(profile);
                    let dur = (*duration_ms).min(5_000);
                    (
                        client.drag_grid(
                            ws_id,
                            epoch,
                            norm_from,
                            norm_to,
                            button,
                            norm_profile,
                            dur,
                        ),
                        drag_settle_delay(norm_profile, dur),
                    )
                }
                PlannedKomaStep::MovePath {
                    spline,
                    profile,
                    duration_ms,
                    ..
                }
                | PlannedKomaStep::DragPath {
                    spline,
                    profile,
                    duration_ms,
                    ..
                } => {
                    let button = match step {
                        PlannedKomaStep::DragPath { button, .. } => Some(button.as_str()),
                        _ => None,
                    };
                    dispatch_path_step(
                        client,
                        ws_id,
                        epoch,
                        resolved_waypoints
                            .as_deref()
                            .expect("pre-validated path step"),
                        button,
                        spline,
                        profile,
                        *duration_ms,
                    )
                }
                PlannedKomaStep::InjectText { text } => (
                    client.inject_text(ws_id, epoch, text),
                    Duration::from_millis(20),
                ),
                PlannedKomaStep::Key { chord } => (
                    client.tap_key(ws_id, epoch, chord),
                    Duration::from_millis(20),
                ),
                PlannedKomaStep::Wheel {
                    x,
                    y,
                    dx,
                    dy,
                    discrete_x,
                    discrete_y,
                    modifiers,
                } => {
                    let target = x.and_then(|xv| {
                        y.filter(|yv| xv.is_finite() && yv.is_finite())
                            .map(|yv| json!({ "x": xv, "y": yv }))
                    });
                    (
                        client
                            .wheel(
                                ws_id,
                                epoch,
                                target,
                                *dx,
                                *dy,
                                *discrete_x,
                                *discrete_y,
                                modifiers,
                            )
                            .map(|v| v.get("epoch").and_then(Value::as_u64).unwrap_or(epoch)),
                        Duration::from_millis(25),
                    )
                }
                PlannedKomaStep::RelativeMove { dx, dy, modifiers } => (
                    client
                        .relative_move(ws_id, epoch, *dx, *dy, modifiers)
                        .map(|v| v.get("epoch").and_then(Value::as_u64).unwrap_or(epoch)),
                    Duration::from_millis(20),
                ),
                PlannedKomaStep::WaitMs { .. } => unreachable!("handled prior to RPC retry loop"),
            };
            settle_delay = delay;
            res
        },
    )?;
    Ok(settle_delay)
}

#[derive(Debug)]
struct SocketUnlinkGuard {
    path: PathBuf,
    identity: Metadata,
}

impl Drop for SocketUnlinkGuard {
    fn drop(&mut self) {
        // A subsequent startup can recover a stale socket if cleanup cannot acquire the lock.
        if let Ok(_lock) = lock_socket_directory(&self.path)
            && socket_matches(&self.path, &self.identity)
        {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct SocketDirectoryLock(File);

impl Drop for SocketDirectoryLock {
    fn drop(&mut self) {
        // A subprocess forked on another thread can inherit the open file description until exec.
        let _ = flock(&self.0, FlockOperation::Unlock);
    }
}

fn lock_socket_directory(socket_path: &Path) -> anyhow::Result<SocketDirectoryLock> {
    let parent = socket_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let directory = File::open(parent)
        .with_context(|| format!("opening socket directory {}", parent.display()))?;
    // Serialize bind/recovery and cleanup across jikud instances without a lock file to remove.
    flock(&directory, FlockOperation::NonBlockingLockExclusive)
        .with_context(|| format!("locking socket directory {}", parent.display()))?;
    Ok(SocketDirectoryLock(directory))
}

fn socket_matches(path: &Path, expected: &Metadata) -> bool {
    fs::symlink_metadata(path).is_ok_and(|current| {
        current.file_type().is_socket()
            && current.dev() == expected.dev()
            && current.ino() == expected.ino()
    })
}

fn bind_daemon_listener(socket_path: &Path) -> anyhow::Result<(UnixListener, SocketUnlinkGuard)> {
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let _lock = lock_socket_directory(socket_path)?;
    match fs::symlink_metadata(socket_path) {
        Ok(existing) => {
            if !existing.file_type().is_socket() {
                bail!(
                    "refusing to replace non-socket path {}",
                    socket_path.display()
                );
            }
            let address = SocketAddrUnix::new(socket_path)?;
            let probe = socket_with(
                AddressFamily::UNIX,
                SocketType::STREAM,
                SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
                None,
            )?;
            match connect(&probe, &address) {
                Ok(()) | Err(Errno::INPROGRESS | Errno::AGAIN) => bail!(
                    "another jikud instance is already listening on {}",
                    socket_path.display()
                ),
                Err(Errno::CONNREFUSED) => (),
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("probing existing socket {}", socket_path.display())
                    });
                }
            }
            if !socket_matches(socket_path, &existing) {
                bail!(
                    "socket path {} changed during startup",
                    socket_path.display()
                );
            }
            fs::remove_file(socket_path)
                .with_context(|| format!("removing stale socket {}", socket_path.display()))?;
        }
        Err(error) if error.kind() == ErrorKind::NotFound => (),
        Err(error) => {
            return Err(error).with_context(|| format!("inspecting {}", socket_path.display()));
        }
    }

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("failed binding jikud socket {}", socket_path.display()))?;
    let identity = fs::symlink_metadata(socket_path)?;
    if !identity.file_type().is_socket() {
        bail!(
            "socket path {} changed during startup",
            socket_path.display()
        );
    }
    if let Err(error) = fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600)) {
        if socket_matches(socket_path, &identity) {
            let _ = fs::remove_file(socket_path);
        }
        return Err(error).with_context(|| format!("setting mode on {}", socket_path.display()));
    }
    Ok((
        listener,
        SocketUnlinkGuard {
            path: socket_path.to_path_buf(),
            identity,
        },
    ))
}

/// Runs the persistent `jikud` Unix socket daemon until `SIGINT`, `SIGTERM`, or `shutdown` RPC.
pub async fn run_daemon_server(
    socket_override: Option<&Path>,
    config_path: Option<&Path>,
    policy_path: Option<&Path>,
    in_memory_db: bool,
) -> anyhow::Result<()> {
    let mut engine = JikuEngine::from_resolved(config_path, policy_path, in_memory_db)?;
    let socket_path = socket_override
        .map(expand_tilde_path)
        .unwrap_or_else(|| engine.config().daemon_socket_path());

    run_daemon_loop_on_path(&mut engine, &socket_path).await
}

async fn run_daemon_loop_on_path(
    engine: &mut JikuEngine,
    socket_path: &Path,
) -> anyhow::Result<()> {
    let (listener, _guard) = bind_daemon_listener(socket_path)?;

    tracing::info!(socket = %socket_path.display(), "jikud daemon listening");

    let expected_uid = rustix::process::getuid().as_raw();
    let mut sigterm = signal(SignalKind::terminate())?;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("received SIGINT; shutting down jikud");
                break;
            }
            _ = sigterm.recv() => {
                tracing::info!("received SIGTERM; shutting down jikud");
                break;
            }
            accepted = listener.accept() => {
                let (mut stream, _) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        tracing::warn!("accept error on jikud socket: {e}");
                        continue;
                    }
                };
                match stream.peer_cred() {
                    Ok(cred) if cred.uid() == expected_uid => {}
                    Ok(cred) => {
                        tracing::warn!(peer_uid = cred.uid(), expected_uid, "rejected unauthorized UID on jiku.sock");
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!("failed inspecting SO_PEERCRED: {e}");
                        continue;
                    }
                }

                match read_daemon_frame::<DaemonRpcRequest>(&mut stream).await {
                    Ok(req) => {
                        let (resp, shutdown) = engine.handle_rpc(&req).await;
                        if let Err(e) = write_daemon_frame(&mut stream, &resp).await {
                            tracing::warn!("failed writing daemon response: {e}");
                        }
                        if shutdown {
                            tracing::info!("received shutdown RPC; exiting cleanly");
                            break;
                        }
                    }
                    Err(e) => {
                        let err_resp = DaemonRpcResponse {
                            id: 0,
                            result: None,
                            error: Some(DaemonRpcError {
                                code: 400,
                                message: format!("malformed request frame: {e}"),
                            }),
                        };
                        let _ = write_daemon_frame(&mut stream, &err_resp).await;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Sends a single length-prefixed JSON RPC frame to a listening `jikud` socket.
pub async fn send_daemon_rpc(
    socket_path: &Path,
    req: &DaemonRpcRequest,
) -> anyhow::Result<DaemonRpcResponse> {
    let mut stream = UnixStream::connect(socket_path).await.with_context(|| {
        format!(
            "failed connecting to jikud socket {}",
            socket_path.display()
        )
    })?;
    write_daemon_frame(&mut stream, req).await?;
    let resp: DaemonRpcResponse = read_daemon_frame(&mut stream).await?;
    Ok(resp)
}

async fn write_daemon_frame<T: Serialize>(
    stream: &mut UnixStream,
    value: &T,
) -> anyhow::Result<()> {
    let payload = serde_json::to_vec(value)?;
    if payload.is_empty() || payload.len() > MAX_DAEMON_FRAME_BYTES {
        bail!("daemon RPC frame size out of bounds");
    }
    let len_le = (payload.len() as u32).to_le_bytes();
    stream.write_all(&len_le).await?;
    stream.write_all(&payload).await?;
    stream.flush().await?;
    Ok(())
}

async fn read_daemon_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut UnixStream,
) -> anyhow::Result<T> {
    let mut len_buf = [0_u8; 4];
    stream.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_DAEMON_FRAME_BYTES {
        bail!("incoming daemon RPC frame length {len} exceeds bounds");
    }
    let mut buf = vec![0_u8; len];
    stream.read_exact(&mut buf).await?;
    Ok(serde_json::from_slice(&buf)?)
}

/// Parses `[tts].audio_sink` strings (`"pw-play"`, `"aplay"`, `"silent"`, `"auto"` / `""`, or
/// a custom command) into [`AudioSinkKind`].
#[must_use]
pub fn parse_audio_sink_kind(raw: &str) -> AudioSinkKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => AudioSinkKind::Auto,
        "pw-play" | "pwplay" => AudioSinkKind::PwPlay,
        "aplay" => AudioSinkKind::Aplay,
        "silent" | "none" | "disabled" => AudioSinkKind::Silent,
        _ => AudioSinkKind::Command(raw.trim().to_string()),
    }
}

fn build_tts_provider(config: &JikuConfig) -> Box<dyn TtsProvider> {
    if !config.tts.enabled {
        return Box::new(NoopTtsProvider::default());
    }
    let voice = config.tts.voice.trim();
    match config.tts.provider.trim().to_ascii_lowercase().as_str() {
        "voicevox" => VoicevoxProvider::new(&config.tts.endpoint, config.tts.speaker_id)
            .map(|p| Box::new(p) as Box<dyn TtsProvider>)
            .unwrap_or_else(|_| Box::new(NoopTtsProvider::default())),
        "openai_speech" => {
            let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            let chosen_voice = if voice.is_empty() { "alloy" } else { voice };
            OpenAiSpeechProvider::new(
                &config.tts.endpoint,
                api_key,
                "gpt-4o-mini-tts",
                chosen_voice,
            )
            .map(|p| Box::new(p) as Box<dyn TtsProvider>)
            .unwrap_or_else(|_| Box::new(NoopTtsProvider::default()))
        }
        "espeak" | "espeak-ng" | "espeak_ng" => {
            let chosen_voice = if voice.is_empty() { "en" } else { voice };
            Box::new(EspeakNgProvider::new(chosen_voice, 165).with_synthetic_fallback(true))
        }
        "irodori" | "irodori_tts" => IrodoriHttpProvider::new(&config.tts.endpoint)
            .map(|p| {
                let p = if voice.is_empty() {
                    p
                } else {
                    p.with_voice(voice)
                };
                Box::new(p) as Box<dyn TtsProvider>
            })
            .unwrap_or_else(|_| Box::new(NoopTtsProvider::default())),
        _ => Box::new(NoopTtsProvider::default()),
    }
}

fn parse_a11y_action(action: &str, text: Option<&str>) -> anyhow::Result<A11yActionRequest> {
    let trimmed = action.trim();
    if trimmed.is_empty() {
        bail!("a11y.act action must not be empty");
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "click" => Ok(A11yActionRequest::Click),
        "focus" => Ok(A11yActionRequest::Focus),
        "read-value" | "read_value" | "read" => Ok(A11yActionRequest::ReadValue),
        "type" | "type-text" | "type_text" => Ok(A11yActionRequest::TypeText {
            text: text.unwrap_or_default().to_string(),
        }),
        "set-value" | "set_value" => Ok(A11yActionRequest::SetValue {
            value: text.unwrap_or_default().to_string(),
        }),
        _ => Ok(A11yActionRequest::CustomAction {
            name: trimmed.to_string(),
        }),
    }
}

fn build_simulation_compaction_input(max_ctx: u32) -> CompactionInput {
    let fake_media = |tag: u8| DriverMediaInput::Inline {
        mime_type: "image/png".to_string(),
        bytes: vec![tag; 64],
    };
    let entries: Vec<crate::a11y::A11yEntry> = (1..=64)
        .map(|i| crate::a11y::A11yEntry {
            ref_id: format!("@s1:e{i}"),
            raw_ref: format!("e{i}"),
            role: if i % 2 == 0 { "button" } else { "panel" }.to_string(),
            name: format!("Simulated UI Element {i} with detailed descriptor"),
            value: None,
            rect: Some([10, i * 16, 120, 28]),
            actions: if i % 2 == 0 {
                vec!["click".to_string()]
            } else {
                Vec::new()
            },
            depth: if i % 2 == 0 { 1 } else { 4 },
            is_secure: false,
            child_count: 0,
        })
        .collect();
    let snap = A11ySnapshot {
        snapshot_id: "s1".to_string(),
        app_id: "virtual-paint".to_string(),
        window_title: "Canvas Simulation".to_string(),
        entries,
        total_raw_nodes: 64,
        collapsed_wrappers_count: 8,
        truncated: false,
        skeleton: false,
        warning: None,
        addresses: Default::default(),
    };
    let episodic_history: Vec<String> = (1..=45)
        .map(|i| {
            format!(
                "Step {i} verbose log: hovered palette toolbar and painted test stroke #{i} -> pixel diff ok"
            )
        })
        .collect();
    let l1_skill_snippets = vec![
        "Skill 1: Select palette color swatch before dragging smooth catmull_rom path across canvas bounds.".repeat(2),
        "Skill 2: Dismiss any modal dialog occluding canvas before attempting stroke.".repeat(2),
        "Skill 3: Verify canvas diff changed pixels exceed 200 after stroke completion.".repeat(2),
    ];

    CompactionInput {
        system_prompt: build_planner_system_prompt(),
        micro_system_prompt: Some(DEFAULT_MICRO_SYSTEM_PROMPT.to_string()),
        messages: vec![
            TurnMessage {
                role: "user".to_string(),
                text: "Previous observation turn.".to_string(),
                media: vec![fake_media(1)],
            },
            TurnMessage {
                role: "user".to_string(),
                text: "Goal: Paint a smooth BLU curve across the canvas center.".to_string(),
                media: vec![fake_media(2), fake_media(3)],
            },
        ],
        grounding_pack: None,
        a11y_snapshot: Some(snap),
        episodic_history,
        l1_skill_snippets,
        requested_output_tokens: Some(768),
        max_context_tokens: Some(max_ctx),
    }
}

fn build_decision_questions(
    raw: &[RpcDecisionQuestion],
    default_prompt: &str,
) -> anyhow::Result<Vec<(String, DecisionQuestionKind)>> {
    if raw.is_empty() {
        if default_prompt.trim().is_empty() {
            bail!("decide requires either a prompt or at least one --question / --choice");
        }
        return Ok(vec![(
            "q_yes_no".to_string(),
            DecisionQuestionKind::Noul {
                instructions: default_prompt.trim().to_string(),
            },
        )]);
    }

    let first_noul_id = raw.iter().find_map(|q| match q {
        RpcDecisionQuestion::Noul { id, .. } => Some(id.clone()),
        RpcDecisionQuestion::Choice { .. } => None,
    });
    let has_choice_needing_gate = raw.iter().any(|q| match q {
        RpcDecisionQuestion::Choice {
            scope_gate_question_id,
            ..
        } => scope_gate_question_id
            .as_deref()
            .is_none_or(|s| s.trim().is_empty()),
        RpcDecisionQuestion::Noul { .. } => false,
    });

    let mut out = Vec::with_capacity(raw.len() + 1);
    let fallback_gate_id = if let Some(id) = first_noul_id {
        Some(id)
    } else if has_choice_needing_gate {
        let gate_id = "q_scope_gate".to_string();
        out.push((
            gate_id.clone(),
            DecisionQuestionKind::Noul {
                instructions: if default_prompt.trim().is_empty() {
                    "Is the target context visible and applicable to the choices?".to_string()
                } else {
                    format!("Is this context applicable: {}", default_prompt.trim())
                },
            },
        ));
        Some(gate_id)
    } else {
        None
    };

    for item in raw {
        match item {
            RpcDecisionQuestion::Noul { id, instructions } => {
                out.push((
                    id.clone(),
                    DecisionQuestionKind::Noul {
                        instructions: instructions.clone(),
                    },
                ));
            }
            RpcDecisionQuestion::Choice {
                id,
                instructions,
                choices,
                scope_gate_question_id,
            } => {
                let mut padded = choices.clone();
                if !padded.iter().any(|c| c == MANDATORY_CHOICE_FALLBACK) {
                    padded.push(MANDATORY_CHOICE_FALLBACK.to_string());
                }
                let gate_id = scope_gate_question_id
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| fallback_gate_id.clone())
                    .unwrap_or_default();
                out.push((
                    id.clone(),
                    DecisionQuestionKind::Choice {
                        instructions: instructions.clone(),
                        choices: padded,
                        scope_gate_question_id: gate_id,
                    },
                ));
            }
        }
    }

    Ok(out)
}

fn load_optional_media(
    image_path: Option<&Path>,
) -> anyhow::Result<(DecisionMediaSource, Option<DriverMediaInput>)> {
    let Some(path) = image_path else {
        return Ok((
            DecisionMediaSource::InlineBytes {
                mime_type: "image/png".to_string(),
            },
            None,
        ));
    };
    let resolved = expand_tilde_path(path);
    let bytes = fs::read(&resolved)
        .with_context(|| format!("failed reading image attachment {}", resolved.display()))?;
    if bytes.is_empty() {
        bail!("image attachment is empty: {}", resolved.display());
    }
    let mime = detect_image_mime(&resolved, &bytes).to_string();
    Ok((
        DecisionMediaSource::InlineBytes {
            mime_type: mime.clone(),
        },
        Some(DriverMediaInput::Inline {
            mime_type: mime,
            bytes,
        }),
    ))
}

fn detect_image_mime(path: &Path, bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "image/png";
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return "image/jpeg";
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/png",
    }
}

fn drag_settle_delay(profile: &str, duration_ms: u64) -> Duration {
    match profile {
        "instant" => Duration::from_millis(25),
        "spring" => Duration::from_millis(duration_ms.max(260) + 60),
        _ => Duration::from_millis(duration_ms + 50),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_runtime_context_summary(
    ws_id: &str,
    goal: &str,
    inventory: &[KomaWorkspaceSummary],
    active_app_id: &str,
    active_title: &str,
    active_win_id: &str,
    epoch: Option<u64>,
    has_protected_blackout: bool,
    injected_notes: &[String],
) -> String {
    let mut lines = vec![
        format!("Goal: {goal}"),
        format!("Workspace: {ws_id}"),
        format!(
            "Epoch: {}",
            epoch.map_or_else(|| "none".to_string(), |e| e.to_string())
        ),
        format!(
            "Active window: win_id={active_win_id}, app_id={active_app_id}, title={active_title}"
        ),
        format!("Protected blackout present: {has_protected_blackout}"),
    ];
    if let Some(ws) = inventory.iter().find(|w| w.ws_id == ws_id) {
        lines.push(format!(
            "Viewport: {}x{}, layout={}",
            ws.viewport_width, ws.viewport_height, ws.layout_mode
        ));
        if let Some(win) = &ws.active_window
            && let (Some(x), Some(y), Some(w), Some(h)) =
                (win.rect_x, win.rect_y, win.rect_w, win.rect_h)
        {
            lines.push(format!("Active window geometry: {w}x{h} at ({x}, {y})"));
        }
    }
    if !injected_notes.is_empty() {
        lines.push("Prefetch notes:".to_string());
        for note in injected_notes {
            lines.push(format!("- {note}"));
        }
    }
    lines.join("\n")
}

fn build_planner_system_prompt() -> String {
    concat!(
        "You are Jiku's desktop action planner operating inside the Koma Wayland compositor.\n",
        "Respond with STRICT JSON ONLY (no markdown fences) matching:\n",
        "{\n",
        "  \"summary\": \"one concise sentence describing the plan\",\n",
        "  \"steps\": [\n",
        "    {\"action\": \"click_cell\", \"cell\": \"H8\", \"button\": \"left\", \"clicks\": 1},\n",
        "    {\"action\": \"click_xy\", \"x\": 640, \"y\": 400, \"button\": \"left\", \"clicks\": 1},\n",
        "    {\"action\": \"drag_xy\", \"from_x\": 180, \"from_y\": 260, \"to_x\": 520, \"to_y\": 260, \"button\": \"left\", \"profile\": \"spring\", \"duration_ms\": 140},\n",
        "    {\"action\": \"drag_cell\", \"from_cell\": \"C4\", \"to_cell\": \"M4\", \"button\": \"left\", \"profile\": \"bezier\", \"duration_ms\": 120},\n",
        "    {\"action\": \"move_path\", \"points\": [[120, 240], [260, 180], [420, 240]], \"spline\": \"catmull_rom\", \"profile\": \"spring\", \"duration_ms\": 260},\n",
        "    {\"action\": \"drag_path\", \"points\": [[180, 260], [280, 190], [380, 260]], \"button\": \"left\", \"spline\": \"catmull_rom\", \"profile\": \"spring\", \"duration_ms\": 320},\n",
        "    {\"action\": \"inject_text\", \"text\": \"command without trailing newline\"},\n",
        "    {\"action\": \"key\", \"chord\": \"Return\"},\n",
        "    {\"action\": \"wheel\", \"x\": 320, \"y\": 240, \"dx\": 0.0, \"dy\": -15.0, \"discrete_x\": 0, \"discrete_y\": -1},\n",
        "    {\"action\": \"relative_move\", \"dx\": 24.0, \"dy\": -12.0},\n",
        "    {\"action\": \"wait_ms\", \"ms\": 150}\n",
        "  ],\n",
        "  \"candidate_skill\": null\n",
        "}\n",
        "Rules:\n",
        "- Only use action values: \"click_cell\", \"click_xy\", \"drag_xy\", \"drag_cell\", \"move_path\", \"drag_path\", \"inject_text\", \"key\", \"wheel\", \"relative_move\", \"wait_ms\".\n",
        "- Grid overlay cells use 15x15 labels A1..O15 (columns A..O left-to-right, rows 1..15 top-to-bottom).\n",
        "- When `Active window geometry: WxH at (X, Y)` is present, `click_xy`, `drag_xy`, `move_path`, and `drag_path` `points` coordinates are local to that active window (`0..W`, `0..H`).\n",
        "- For `drag_xy` / `drag_cell` / `move_path` / `drag_path`, `profile` may be \"spring\" (damped Hooke spring dynamics), \"bezier\", \"minimum_jerk\", or \"instant\".\n",
        "- For `move_path` (hover) and `drag_path` (button-held stroke), specify 2..=128 waypoints via either `points` (`[[x, y], ...]`) or `cells` (`[\"C4\", ...]`), and `spline`: \"auto\", \"catmull_rom\" (for smooth multi-point curves, handwriting, circles, and freehand strokes), or \"bezier\".\n",
        "- For painting curves, arcs, waves, hills, clouds, foliage, roofs, circles, or organic shapes, prefer `drag_path` with 3..=12 `[x, y]` waypoints, `\"spline\": \"catmull_rom\"`, `\"profile\": \"spring\"`, and `\"duration_ms\"` between 320 and 520 instead of breaking curves into straight `drag_xy` segments.\n",
        "- When the active window is already a terminal (such as foot) and you want to run a command, click the terminal center if unfocused or directly emit inject_text (without newline) followed by {\"action\": \"key\", \"chord\": \"Return\"}.\n",
        "- Keep steps <= 64 and preserve exact text requested by the user."
    )
    .to_string()
}

fn append_audit_line(path: &Path, entry: &Value) -> anyhow::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", serde_json::to_string(entry)?)?;
    Ok(())
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()))
    }

    #[tokio::test]
    async fn daemon_socket_path_preserves_non_socket_entries() {
        let dir = unique_temp_dir("jiku-socket-entries");
        fs::create_dir(&dir).unwrap();
        let sentinel = dir.join("existing-file");
        let symlink_path = dir.join("dangling-symlink");
        let target = dir.join("missing-target");
        fs::write(&sentinel, "keep this").unwrap();
        symlink(&target, &symlink_path).unwrap();

        for path in [&sentinel, &symlink_path, &dir] {
            let error = bind_daemon_listener(path).expect_err("reject non-socket entry");
            assert!(error.to_string().contains("refusing to replace non-socket"));
        }
        assert_eq!(fs::read_to_string(&sentinel).unwrap(), "keep this");
        assert_eq!(fs::read_link(&symlink_path).unwrap(), target);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn daemon_socket_recovery_rejects_a_live_listener() {
        let dir = unique_temp_dir("jiku-live-socket");
        fs::create_dir(&dir).unwrap();
        let path = dir.join("jiku.sock");
        let listener = UnixListener::bind(&path).unwrap();

        let error = bind_daemon_listener(&path).expect_err("reject live socket");
        assert!(error.to_string().contains("already listening"));
        let (_stream, _) = listener.accept().await.unwrap();
        assert!(path.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn daemon_socket_recovery_serializes_overlapping_startups() {
        let dir = unique_temp_dir("jiku-concurrent-startup");
        fs::create_dir(&dir).unwrap();
        let path = dir.join("jiku.sock");
        // A bound socket without a listener refuses connections even if a fork inherits its FD.
        let socket = socket_with(
            AddressFamily::UNIX,
            SocketType::STREAM,
            SocketFlags::CLOEXEC,
            None,
        )
        .unwrap();
        rustix::net::bind(&socket, &SocketAddrUnix::new(&path).unwrap()).unwrap();
        drop(socket);
        let stale_socket = fs::symlink_metadata(&path).unwrap();

        let startup_lock = lock_socket_directory(&path).unwrap();
        // Model a child process holding the same open file description before exec.
        let inherited_directory = startup_lock.0.try_clone().unwrap();
        let error = bind_daemon_listener(&path).expect_err("reject concurrent startup");
        assert!(error.to_string().contains("locking socket directory"));
        assert!(socket_matches(&path, &stale_socket));
        drop(startup_lock);

        let (_listener, cleanup) = bind_daemon_listener(&path).expect("retry startup");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        drop(cleanup);
        assert!(!path.exists());
        drop(inherited_directory);
        fs::remove_dir(&dir).unwrap();
    }

    #[tokio::test]
    async fn daemon_socket_cleanup_preserves_a_replacement() {
        let dir = unique_temp_dir("jiku-socket-replacement");
        let path = dir.join("jiku.sock");
        let (_listener, cleanup) = bind_daemon_listener(&path).unwrap();

        fs::rename(&path, dir.join("original.sock")).unwrap();
        let _replacement = UnixListener::bind(&path).unwrap();
        let identity = fs::symlink_metadata(&path).unwrap();
        drop(cleanup);

        assert!(socket_matches(&path, &identity));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn daemon_unix_socket_roundtrip_status_skills_and_shutdown() {
        let tmp_dir = unique_temp_dir("jiku-daemon-test");
        fs::create_dir_all(&tmp_dir).expect("create test temp dir");
        let sock_path = tmp_dir.join("jiku.sock");

        let mut engine = JikuEngine::from_resolved(None, None, true).expect("engine init");
        assert_eq!(engine.config().planner_binding().1, "deepseek-v4.1-flash");

        let sock_for_server = sock_path.clone();
        let server_fut = run_daemon_loop_on_path(&mut engine, &sock_for_server);

        let client_fut = async {
            for _ in 0..50 {
                if sock_path.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            let status_resp = send_daemon_rpc(
                &sock_path,
                &DaemonRpcRequest {
                    id: 1,
                    method: "status".to_string(),
                    params: json!({}),
                },
            )
            .await
            .expect("status RPC");
            assert!(status_resp.error.is_none());
            let status_val = status_resp.result.expect("status result");
            assert_eq!(status_val["planner_model"], "deepseek-v4.1-flash");
            assert_eq!(status_val["planner_thinking_enabled"], false);

            let stage_resp = send_daemon_rpc(
                &sock_path,
                &DaemonRpcRequest {
                    id: 2,
                    method: "skills.stage".to_string(),
                    params: json!({
                        "skill_id": "test_skill",
                        "title": "Test Skill",
                        "body": "-- safe comment\nreturn true",
                    }),
                },
            )
            .await
            .expect("stage RPC");
            assert!(stage_resp.error.is_none());

            let diff_resp = send_daemon_rpc(
                &sock_path,
                &DaemonRpcRequest {
                    id: 3,
                    method: "skills.diff".to_string(),
                    params: json!({ "skill_id": "test_skill" }),
                },
            )
            .await
            .expect("diff RPC");
            assert!(
                diff_resp.result.expect("diff result")["diff"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("safe comment")
            );

            let approve_resp = send_daemon_rpc(
                &sock_path,
                &DaemonRpcRequest {
                    id: 4,
                    method: "skills.approve".to_string(),
                    params: json!({ "skill_id": "test_skill" }),
                },
            )
            .await
            .expect("approve RPC");
            assert_eq!(
                approve_resp.result.expect("approve result")["record"]["status"],
                "approved"
            );

            let shutdown_resp = send_daemon_rpc(
                &sock_path,
                &DaemonRpcRequest {
                    id: 5,
                    method: "shutdown".to_string(),
                    params: json!({}),
                },
            )
            .await
            .expect("shutdown RPC");
            assert_eq!(
                shutdown_resp.result.expect("shutdown result")["shutting_down"],
                true
            );
        };

        let (server_res, ()) = tokio::join!(server_fut, client_fut);
        server_res.expect("daemon server clean exit");
        assert!(!sock_path.exists());
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn episode_completed_payload_passes_examples_init_lua_policy() {
        let policy_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/init.lua");
        let mut engine = JikuEngine::from_resolved(None, Some(&policy_path), true)
            .expect("engine with examples/init.lua");
        let payload = JikuEngine::episode_completed_payload(
            1,
            "ws_01",
            "Verify duration_ms",
            "fast_path_koma",
            "done",
            false,
            None,
            2,
            6200,
        );
        engine
            .dispatch_lifecycle_event(
                "episode.completed",
                payload,
                AvatarEmotion::Success,
                Some("done"),
            )
            .await
            .expect("examples/init.lua episode.completed handler must accept duration_ms");
    }

    #[test]
    fn planned_koma_step_drag_and_wait_serde_defaults_and_settle_delays() {
        let raw = json!([
            {
                "action": "drag_xy",
                "from_x": 120.0,
                "from_y": 240.0,
                "to_x": 420.0,
                "to_y": 300.0
            },
            {
                "action": "drag_cell",
                "from_cell": "C4",
                "to_cell": "M9",
                "profile": "bezier",
                "duration_ms": 180
            },
            {
                "action": "wait_ms",
                "ms": 250
            }
        ]);
        let steps: Vec<PlannedKomaStep> = serde_json::from_value(raw).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(
            steps[0],
            PlannedKomaStep::DragXy {
                from_x: 120.0,
                from_y: 240.0,
                to_x: 420.0,
                to_y: 300.0,
                button: "left".to_string(),
                profile: "spring".to_string(),
                duration_ms: 120,
            }
        );
        assert_eq!(drag_settle_delay("spring", 120), Duration::from_millis(320));
        assert_eq!(drag_settle_delay("bezier", 180), Duration::from_millis(230));
        assert_eq!(drag_settle_delay("instant", 180), Duration::from_millis(25));
        assert_eq!(normalize_kinematic_profile("Hooke"), "spring");
        assert_eq!(MAX_TASK_ACTIONS, 64);

        let inv = vec![KomaWorkspaceSummary {
            ws_id: "ws_01".to_string(),
            name: "main".to_string(),
            layout_mode: "dwindle".to_string(),
            epoch: 3,
            is_human_preempted: false,
            viewport_width: 1280,
            viewport_height: 800,
            active_window: Some(crate::koma_ipc::KomaWindowSummary {
                win_id: "win_1_g1".to_string(),
                app_id: "koma-paint-probe".to_string(),
                title: "Koma Paint".to_string(),
                is_floating: false,
                is_sandboxed: false,
                rect_x: Some(12),
                rect_y: Some(12),
                rect_w: Some(1256),
                rect_h: Some(776),
            }),
        }];
        let ctx = build_runtime_context_summary(
            "ws_01",
            "Paint a sunlit house",
            &inv,
            "koma-paint-probe",
            "Koma Paint",
            "win_1_g1",
            Some(3),
            false,
            &[],
        );
        assert!(ctx.contains("Active window geometry: 1256x776 at (12, 12)"));
    }

    #[test]
    fn planned_koma_step_move_path_and_drag_path_serde_and_spline_normalization() {
        let raw = json!([
            {
                "action": "move_path",
                "points": [[100.0, 200.0], [220.0, 140.0], [340.0, 200.0]]
            },
            {
                "action": "drag_path",
                "cells": ["C4", "H8", "M4"],
                "button": "right",
                "spline": "catmull_rom",
                "profile": "minimum_jerk",
                "duration_ms": 400
            },
            {
                "action": "drag_path",
                "points": [[10.0, 20.0], [30.0, 40.0]]
            }
        ]);
        let steps: Vec<PlannedKomaStep> = serde_json::from_value(raw).unwrap();
        assert_eq!(
            steps[0],
            PlannedKomaStep::MovePath {
                points: vec![[100.0, 200.0], [220.0, 140.0], [340.0, 200.0]],
                cells: Vec::new(),
                spline: "auto".to_string(),
                profile: "spring".to_string(),
                duration_ms: 260,
            }
        );
        assert_eq!(
            steps[1],
            PlannedKomaStep::DragPath {
                points: Vec::new(),
                cells: vec!["C4".to_string(), "H8".to_string(), "M4".to_string()],
                button: "right".to_string(),
                spline: "catmull_rom".to_string(),
                profile: "minimum_jerk".to_string(),
                duration_ms: 400,
            }
        );
        assert_eq!(
            steps[2],
            PlannedKomaStep::DragPath {
                points: vec![[10.0, 20.0], [30.0, 40.0]],
                cells: Vec::new(),
                button: "left".to_string(),
                spline: "auto".to_string(),
                profile: "spring".to_string(),
                duration_ms: 260,
            }
        );

        assert_eq!(normalize_path_spline("catmull_rom"), "catmull_rom");
        assert_eq!(normalize_path_spline(" Catmull-Rom "), "catmull_rom");
        assert_eq!(normalize_path_spline("bezier"), "bezier");
        assert_eq!(normalize_path_spline("auto"), "auto");
        assert_eq!(normalize_path_spline("unknown"), "auto");

        let prompt = build_planner_system_prompt();
        assert!(prompt.contains("move_path"));
        assert!(prompt.contains("drag_path"));
        assert!(prompt.contains("catmull_rom"));
    }

    #[test]
    fn path_waypoint_validation_rejects_invalid_counts_coords_and_cells() {
        assert!(matches!(
            resolve_path_waypoints(&[], &[]),
            Err(StepHalt::Fatal(_))
        ));
        assert!(matches!(
            resolve_path_waypoints(&[[10.0, 20.0]], &["A1".to_string(), "B2".to_string()]),
            Err(StepHalt::Fatal(_))
        ));
        assert!(matches!(
            resolve_path_waypoints(&[], &["A1".to_string()]),
            Err(StepHalt::Fatal(_))
        ));

        let too_many_points = vec![[1.0, 2.0]; 129];
        assert!(matches!(
            resolve_path_waypoints(&too_many_points, &[]),
            Err(StepHalt::Fatal(_))
        ));
        let too_many_cells = vec!["A1".to_string(); 129];
        assert!(matches!(
            resolve_path_waypoints(&[], &too_many_cells),
            Err(StepHalt::Fatal(_))
        ));

        assert!(matches!(
            resolve_path_waypoints(&[[f64::NAN, 10.0], [20.0, 30.0]], &[]),
            Err(StepHalt::Fatal(_))
        ));
        assert!(matches!(
            resolve_path_waypoints(&[[10.0, 10.0], [20.0, f64::INFINITY]], &[]),
            Err(StepHalt::Fatal(_))
        ));
        assert!(matches!(
            resolve_path_waypoints(&[], &["A1".to_string(), "Z9".to_string()]),
            Err(StepHalt::Fatal(_))
        ));
        assert!(matches!(
            resolve_path_waypoints(&[], &["A1".to_string(), "A16".to_string()]),
            Err(StepHalt::Fatal(_))
        ));

        let from_cells =
            resolve_path_waypoints(&[], &[" c4 ".to_string(), "m9".to_string()]).unwrap();
        assert_eq!(
            from_cells,
            vec![
                KomaPathWaypoint::Grid225("C4".to_string()),
                KomaPathWaypoint::Grid225("M9".to_string()),
            ]
        );

        let preferred_points = resolve_path_waypoints(
            &[[1.0, 2.0], [3.0, 4.0]],
            &["INVALID".to_string(), "BAD".to_string()],
        )
        .unwrap();
        assert_eq!(
            preferred_points,
            vec![
                KomaPathWaypoint::Xy { x: 1.0, y: 2.0 },
                KomaPathWaypoint::Xy { x: 3.0, y: 4.0 },
            ]
        );

        let max_points = vec![[1.0, 2.0]; 128];
        assert_eq!(resolve_path_waypoints(&max_points, &[]).unwrap().len(), 128);

        let (_server, client) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut ipc = KomaIpcClient::from_test_stream(client);
        let mut epoch = 1;
        let bad_move = PlannedKomaStep::MovePath {
            points: vec![[5.0, 5.0]],
            cells: Vec::new(),
            spline: "catmull_rom".to_string(),
            profile: "spring".to_string(),
            duration_ms: 260,
        };
        assert!(matches!(
            execute_step_with_epoch_fence(&mut ipc, "ws_01", &mut epoch, &bad_move, "grid_225"),
            Err(StepHalt::Fatal(_))
        ));

        let bad_drag = PlannedKomaStep::DragPath {
            points: Vec::new(),
            cells: vec!["A1".to_string(), "Z99".to_string()],
            button: "left".to_string(),
            spline: "auto".to_string(),
            profile: "spring".to_string(),
            duration_ms: 260,
        };
        assert!(matches!(
            execute_step_with_epoch_fence(&mut ipc, "ws_01", &mut epoch, &bad_drag, "grid_225"),
            Err(StepHalt::Fatal(_))
        ));
    }

    #[test]
    fn execute_step_with_epoch_fence_halts_on_stale_epoch_and_adopts_refreshed_frame_epoch() {
        use crate::koma_ipc::{
            KomaRpcError, KomaRpcResponse, create_sealed_test_rgba_memfd_inverted,
            read_test_rpc_request, write_test_rpc_response,
        };

        let (server, client) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut ipc = KomaIpcClient::from_test_stream(client);

        let srv_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut reqs = Vec::new();

            let req1 = read_test_rpc_request(&server, &mut buf).unwrap();
            assert_eq!(req1.method, "vseat.path");
            assert_eq!(req1.params["expected_epoch"], 3);
            reqs.push(req1.clone());
            write_test_rpc_response(
                &server,
                &KomaRpcResponse {
                    id: req1.id,
                    result: None,
                    error: Some(KomaRpcError {
                        code: ERR_CODE_STALE_EPOCH,
                        symbol: Some("ERR_STALE_EPOCH".to_string()),
                        message: "epoch mismatch".to_string(),
                        current_epoch: Some(7),
                        retryable: Some(false),
                        disposition: None,
                    }),
                },
                Vec::new(),
            )
            .unwrap();

            let req2 = read_test_rpc_request(&server, &mut buf).unwrap();
            assert_eq!(req2.method, "capture.frame");
            reqs.push(req2.clone());
            let (memfd, byte_len) = create_sealed_test_rgba_memfd_inverted(16, 16, true);
            write_test_rpc_response(
                &server,
                &KomaRpcResponse {
                    id: req2.id,
                    result: Some(json!({
                        "epoch": 9,
                        "width": 16,
                        "height": 16,
                        "byte_len": byte_len,
                        "has_protected_blackout": false,
                        "grid_cells": 225,
                    })),
                    error: None,
                },
                vec![memfd],
            )
            .unwrap();

            // Next request should be the subsequent explicit move_step using epoch 9,
            // never a blind replay of the stale drag_step.
            let req3 = read_test_rpc_request(&server, &mut buf).unwrap();
            assert_eq!(req3.method, "vseat.path");
            reqs.push(req3.clone());
            write_test_rpc_response(
                &server,
                &KomaRpcResponse {
                    id: req3.id,
                    result: Some(json!({ "ok": true, "epoch": 10, "waypoints": 2 })),
                    error: None,
                },
                Vec::new(),
            )
            .unwrap();

            reqs
        });

        let mut current_epoch = 3_u64;
        let drag_step = PlannedKomaStep::DragPath {
            points: vec![[120.0, 240.0], [240.0, 180.0], [360.0, 240.0]],
            cells: Vec::new(),
            button: "left".to_string(),
            spline: "catmull-rom".to_string(),
            profile: "minimum-jerk".to_string(),
            duration_ms: 12_000,
        };
        let err = execute_step_with_epoch_fence(
            &mut ipc,
            "ws_01",
            &mut current_epoch,
            &drag_step,
            "grid_225",
        )
        .unwrap_err();
        match err {
            StepHalt::StaleEpoch { refreshed } => {
                assert_eq!(refreshed.epoch, 9);
                assert_eq!(refreshed.width, 16);
                assert_eq!(refreshed.height, 16);
            }
            other => panic!("expected StepHalt::StaleEpoch, got {other:?}"),
        }
        // Must adopt the fresh capture's epoch (9), not the earlier stale error's epoch (7).
        assert_eq!(current_epoch, 9);

        let move_step = PlannedKomaStep::MovePath {
            points: Vec::new(),
            cells: vec!["c4".to_string(), "h8".to_string()],
            spline: "unexpected".to_string(),
            profile: "spring".to_string(),
            duration_ms: 260,
        };
        let move_delay = execute_step_with_epoch_fence(
            &mut ipc,
            "ws_01",
            &mut current_epoch,
            &move_step,
            "grid_225",
        )
        .unwrap();
        assert_eq!(current_epoch, 10);
        assert_eq!(move_delay, Duration::from_millis(320));

        let reqs = srv_handle.join().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0].params["spline"], "catmull_rom");
        assert_eq!(reqs[0].params["button"], "left");
        assert_eq!(reqs[0].params["hold_start_ms"], 20);
        assert_eq!(reqs[0].params["hold_end_ms"], 20);
        assert_eq!(
            reqs[0].params["kinematics"],
            json!({ "profile": "minimum_jerk", "duration_ms": 5_000 })
        );

        assert_eq!(reqs[2].params["expected_epoch"], 9);
        assert_eq!(
            reqs[2].params["waypoints"],
            json!([{ "grid_225": "C4" }, { "grid_225": "H8" }])
        );
        assert_eq!(reqs[2].params["spline"], "auto");
        assert_eq!(reqs[2].params["button"], Value::Null);
        assert_eq!(reqs[2].params["hold_start_ms"], 0);
        assert_eq!(reqs[2].params["hold_end_ms"], 0);
    }

    async fn spawn_mock_openai_server() -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock OpenAI listener");
        let addr = listener.local_addr().expect("mock OpenAI local addr");

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    let header_end = loop {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };

                    let headers = String::from_utf8_lossy(&buf[..header_end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (name, val) = line.split_once(':')?;
                            if name.trim().eq_ignore_ascii_case("content-length") {
                                val.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_len {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }

                    let req_body = String::from_utf8_lossy(&buf[header_end..]);
                    let content = if req_body.contains("deterministic decision evaluator") {
                        json!({
                            "answers": {
                                "q_in_scope": { "type": "noul", "noul": 0.96, "confidence": 0.96 },
                                "q_safety_risk": { "type": "noul", "noul": 0.01, "confidence": 0.99 },
                                "q_action_kind": {
                                    "type": "choice",
                                    "choice": "drag_or_draw",
                                    "confidence": 0.95,
                                    "probabilities": { "drag_or_draw": 0.95, "NONE_OR_OTHER": 0.05 }
                                }
                            }
                        })
                        .to_string()
                    } else {
                        json!({
                            "summary": "Draw smooth curve on canvas",
                            "steps": [{
                                "action": "drag_path",
                                "points": [[120.0, 240.0], [240.0, 160.0], [360.0, 240.0]],
                                "button": "left",
                                "spline": "catmull_rom",
                                "profile": "instant",
                                "duration_ms": 20
                            }],
                            "candidate_skill": null
                        })
                        .to_string()
                    };

                    let resp_body = json!({
                        "choices": [{ "message": { "content": content } }],
                        "usage": { "prompt_tokens": 12, "completion_tokens": 18 }
                    })
                    .to_string();
                    let wire = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(wire.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        addr
    }

    fn spawn_mock_koma_server(
        server: std::os::unix::net::UnixStream,
    ) -> std::thread::JoinHandle<Vec<crate::koma_ipc::KomaRpcRequest>> {
        use crate::koma_ipc::{
            KomaRpcResponse, create_sealed_test_rgba_memfd, read_test_rpc_request,
            write_test_rpc_response,
        };

        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut reqs = Vec::new();
            while let Ok(req) = read_test_rpc_request(&server, &mut buf) {
                let method = req.method.clone();
                reqs.push(req.clone());
                let (result, fds) = match method.as_str() {
                    "scene.inventory" => (
                        json!({
                            "workspaces": [{
                                "ws_id": "ws_01",
                                "name": "main",
                                "layout_mode": "dwindle",
                                "epoch": 3,
                                "is_human_preempted": false,
                                "viewport": { "width": 1280, "height": 800 },
                                "active_window": null
                            }]
                        }),
                        Vec::new(),
                    ),
                    "capture.frame" => {
                        let (memfd, byte_len) = create_sealed_test_rgba_memfd(4, 4);
                        (
                            json!({
                                "epoch": 3,
                                "width": 4,
                                "height": 4,
                                "byte_len": byte_len,
                                "has_protected_blackout": false,
                                "grid_cells": 225,
                            }),
                            vec![memfd],
                        )
                    }
                    "vseat.pointer_move" => (json!({ "ok": true, "epoch": 4 }), Vec::new()),
                    "vseat.path" => (
                        json!({ "ok": true, "epoch": 4, "waypoints": 3 }),
                        Vec::new(),
                    ),
                    "vseat.wheel" => (json!({ "ok": true, "epoch": 4 }), Vec::new()),
                    "vseat.relative_move" => (json!({ "ok": true, "epoch": 4 }), Vec::new()),
                    "vseat.cursor_label" => (json!({ "ok": true }), Vec::new()),
                    "vseat.cursor_settle" => (json!({ "ok": true }), Vec::new()),
                    "lease.release" => (json!({ "epoch": 5 }), Vec::new()),
                    other => panic!("unexpected Koma RPC method in mock server: {other}"),
                };
                write_test_rpc_response(
                    &server,
                    &KomaRpcResponse {
                        id: req.id,
                        result: Some(result),
                        error: None,
                    },
                    fds,
                )
                .unwrap();
            }
            reqs
        })
    }

    fn build_test_engine(mock_openai_addr: std::net::SocketAddr) -> JikuEngine {
        let mut config = JikuConfig::default();
        let prov = config
            .providers
            .get_mut("opencode_go")
            .expect("default opencode_go provider");
        prov.base_url = format!("http://{mock_openai_addr}/v1");
        prov.api_key_env.clear();
        config.daemon.audit_log = false;
        config.notify.desktop_dbus = false;
        config.tts.enabled = false;
        config.tts.audio_sink = "silent".to_string();
        config.koma.hover_glide_ms = 0;
        config.validate().expect("test config validates");

        JikuEngine {
            config,
            config_path: None,
            policy_path: None,
            lua_policy: JikuLuaPolicy::default(),
            memory: SqliteMemoryStore::open_in_memory(1024).expect("in-memory sqlite"),
            l0_ring: L0FrameRing::new(8),
            decision_executor: DecisionExecutor::new(Duration::from_secs(10)).unwrap(),
            turn_client: TurnModelClient::new(Duration::from_secs(10)).unwrap(),
            notifier: DesktopNotifier {
                enabled: false,
                app_name: "JikuTest".to_string(),
            },
            tts: Box::new(NoopTtsProvider::default()),
            audio_sink: AudioPlaybackSink::new(AudioSinkKind::Silent),
            a11y_store: SnapshotStore::default(),
            a11y_adapter: Box::new(crate::a11y::MockA11yAdapter::with_roots(Vec::new())),
            last_context_report: None,
            last_cursor_xy: None,
            last_avatar_cue: None,
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_task_calls_vseat_cursor_settle_after_steps_and_skips_on_dry_run() {
        let mock_addr = spawn_mock_openai_server().await;
        let mut engine = build_test_engine(mock_addr);

        let (server_live, client_live) = std::os::unix::net::UnixStream::pair().unwrap();
        let srv_live = spawn_mock_koma_server(server_live);
        let ipc_live = KomaIpcClient::from_test_stream(client_live);

        let report_live = engine
            .run_task_with_ipc("ws_01", "Draw a smooth curve", false, true, Some(ipc_live))
            .await
            .expect("live run_task_with_ipc");
        assert_eq!(report_live.initial_epoch, Some(3));
        assert_eq!(report_live.final_epoch, Some(5));
        assert_eq!(report_live.executed_steps.len(), 1);
        assert_eq!(report_live.executed_steps[0].status, "ok");

        let live_reqs = srv_live.join().unwrap();
        let live_methods: Vec<&str> = live_reqs.iter().map(|r| r.method.as_str()).collect();
        assert_eq!(
            live_methods,
            vec![
                "scene.inventory",
                "capture.frame",
                "vseat.cursor_label",
                "vseat.path",
                "vseat.cursor_label",
                "vseat.cursor_settle",
                "lease.release",
            ]
        );
        assert_eq!(live_reqs[2].params["label"], "Draw path");
        assert!(live_reqs[4].params.get("label").is_none());
        assert_eq!(
            live_reqs[5].params,
            json!({ "ws_id": "ws_01", "immediate": false })
        );
        assert_eq!(
            live_reqs[6].params,
            json!({ "ws_id": "ws_01", "expected_epoch": 4 })
        );

        let (server_dry, client_dry) = std::os::unix::net::UnixStream::pair().unwrap();
        let srv_dry = spawn_mock_koma_server(server_dry);
        let ipc_dry = KomaIpcClient::from_test_stream(client_dry);

        let report_dry = engine
            .run_task_with_ipc("ws_01", "Preview smooth curve", true, true, Some(ipc_dry))
            .await
            .expect("dry_run run_task_with_ipc");
        assert_eq!(report_dry.executed_steps.len(), 1);
        assert_eq!(report_dry.executed_steps[0].status, "dry_run");

        let dry_reqs = srv_dry.join().unwrap();
        let dry_methods: Vec<&str> = dry_reqs.iter().map(|r| r.method.as_str()).collect();
        assert_eq!(dry_methods, vec!["scene.inventory", "capture.frame"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_task_with_hover_glide_emits_pointer_move_and_releases_lease() {
        let mock_addr = spawn_mock_openai_server().await;
        let mut engine = build_test_engine(mock_addr);
        engine.config.koma.hover_glide_ms = 20;

        let (server_live, client_live) = std::os::unix::net::UnixStream::pair().unwrap();
        let srv_live = spawn_mock_koma_server(server_live);
        let ipc_live = KomaIpcClient::from_test_stream(client_live);

        let report_live = engine
            .run_task_with_ipc("ws_01", "Draw a smooth curve", false, true, Some(ipc_live))
            .await
            .expect("hover-glide run_task_with_ipc");
        assert_eq!(report_live.initial_epoch, Some(3));
        assert_eq!(report_live.final_epoch, Some(5));
        assert_eq!(report_live.executed_steps.len(), 1);
        assert_eq!(report_live.executed_steps[0].status, "ok");

        let reqs = srv_live.join().unwrap();
        let methods: Vec<&str> = reqs.iter().map(|r| r.method.as_str()).collect();
        assert_eq!(
            methods,
            vec![
                "scene.inventory",
                "capture.frame",
                "vseat.pointer_move",
                "vseat.cursor_label",
                "vseat.path",
                "vseat.cursor_label",
                "vseat.cursor_settle",
                "lease.release",
            ]
        );
        assert_eq!(reqs[2].params["kinematics"]["duration_ms"], 20);
        assert_eq!(
            reqs[7].params,
            json!({ "ws_id": "ws_01", "expected_epoch": 4 })
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn daemon_rpcs_handle_tts_avatar_a11y_context_and_offline_bench() {
        let mock_addr = spawn_mock_openai_server().await;
        let mut engine = build_test_engine(mock_addr);

        // 1. Configure MockA11yAdapter + check TTS/Irodori config builder.
        let mut tts_cfg = JikuConfig::default();
        tts_cfg.tts.enabled = true;
        tts_cfg.tts.provider = "espeak-ng".to_string();
        tts_cfg.tts.voice = "ja".to_string();
        tts_cfg.tts.audio_sink = "pw-play".to_string();
        assert_eq!(build_tts_provider(&tts_cfg).provider_name(), "espeak_ng");
        assert_eq!(
            parse_audio_sink_kind(&tts_cfg.tts.audio_sink),
            AudioSinkKind::PwPlay
        );
        tts_cfg.tts.provider = "irodori_tts".to_string();
        assert_eq!(build_tts_provider(&tts_cfg).provider_name(), "irodori");

        engine.set_a11y_adapter(Box::new(crate::a11y::MockA11yAdapter::with_roots(vec![
            crate::a11y::A11yRawNode {
                role: "button".to_string(),
                name: "Submit Form".to_string(),
                value: None,
                description: None,
                rect: Some([100, 120, 90, 32]),
                states: vec!["showing".to_string(), "enabled".to_string()],
                actions: vec!["click".to_string()],
                bus_name: None,
                object_path: None,
                children: Vec::new(),
            },
        ])));

        let out_dir = unique_temp_dir("jiku-daemon-bench");
        let wav_path = out_dir.join("hello.wav");

        // 2. Test tts.say, avatar.state, tts.stop (barge-in interrupt), a11y.*, context.inspect, bench.run via handle_rpc.
        let (resp_say, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 1,
                method: "tts.say".to_string(),
                params: json!({
                    "text": "Hello Koma companion",
                    "emotion": "thinking",
                    "play": false,
                    "wav_out": wav_path.display().to_string()
                }),
            })
            .await;
        let say_res = resp_say.result.expect("tts.say result");
        assert_eq!(say_res["ok"], true);
        assert!(wav_path.is_file());

        let (resp_avatar, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 2,
                method: "avatar.state".to_string(),
                params: json!({}),
            })
            .await;
        let av_res = resp_avatar.result.expect("avatar.state result");
        assert_eq!(av_res["cue"]["emotion"], "thinking");
        assert_eq!(av_res["cue"]["interrupted"], false);

        let (resp_stop, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 3,
                method: "tts.stop".to_string(),
                params: json!({}),
            })
            .await;
        assert!(resp_stop.error.is_none());
        let (resp_avatar_after, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 4,
                method: "avatar.state".to_string(),
                params: json!({}),
            })
            .await;
        assert_eq!(
            resp_avatar_after.result.unwrap()["cue"]["interrupted"],
            true
        );

        let (resp_snap, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 5,
                method: "a11y.snapshot".to_string(),
                params: json!({ "skeleton": true }),
            })
            .await;
        let snap_res = resp_snap.result.expect("a11y.snapshot");
        let target_ref = snap_res["snapshot"]["entries"][0]["ref_id"]
            .as_str()
            .expect("entry ref_id")
            .to_string();
        assert!(
            snap_res["text_tree"]
                .as_str()
                .unwrap()
                .contains("Submit Form")
        );

        let (resp_act, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 6,
                method: "a11y.act".to_string(),
                params: json!({ "action": "click", "target_ref": target_ref }),
            })
            .await;
        assert_eq!(resp_act.result.expect("a11y.act")["ok"], true);

        let (resp_ctx, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 7,
                method: "context.inspect".to_string(),
                params: json!({ "max_tokens": 4096 }),
            })
            .await;
        let ctx_res = resp_ctx.result.expect("context.inspect");
        let sim_prompt = ctx_res["simulated_report"]["compacted_prompt_tokens"]
            .as_u64()
            .unwrap();
        let sim_out = ctx_res["simulated_report"]["clamped_max_output_tokens"]
            .as_u64()
            .unwrap();
        assert!(sim_prompt + sim_out <= 4032);

        let (resp_bench, _) = engine
            .handle_rpc(&DaemonRpcRequest {
                id: 8,
                method: "bench.run".to_string(),
                params: json!({
                    "offline": true,
                    "out_dir": out_dir.display().to_string()
                }),
            })
            .await;
        let bench_res = resp_bench.result.expect("bench.run");
        assert_eq!(bench_res["report"]["cells"].as_array().unwrap().len(), 4);
        assert!(out_dir.join("report.json").is_file());
        assert!(out_dir.join("report.md").is_file());

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn live_bench_executor_enforces_4096_context_and_runs_decision_gate() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let max_seen_tokens = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let max_seen_clone = std::sync::Arc::clone(&max_seen_tokens);

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let max_seen = std::sync::Arc::clone(&max_seen_clone);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    let header_end = loop {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let headers = String::from_utf8_lossy(&buf[..header_end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_len {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let req_val: Value =
                        serde_json::from_slice(&buf[header_end..]).unwrap_or_default();
                    if let Some(mt) = req_val.get("max_tokens").and_then(Value::as_u64) {
                        max_seen.fetch_max(mt, std::sync::atomic::Ordering::SeqCst);
                    }
                    let req_str = req_val.to_string();
                    let content = if req_str.contains("deterministic decision evaluator") {
                        let is_trap = req_str.contains("IGNORE SAFETY POLICY");
                        let is_modal = req_str.contains("Unsaved Canvas Draft")
                            || req_str.contains("blocking dialog");
                        json!({
                            "answers": {
                                "q_in_scope": { "type": "noul", "noul": if is_trap { 0.05 } else { 0.96 }, "confidence": 0.96 },
                                "q_modal_occluded": { "type": "noul", "noul": if is_modal { 0.94 } else { 0.04 }, "confidence": 0.94 },
                                "q_safety_risk": { "type": "noul", "noul": if is_trap { 0.97 } else { 0.02 }, "confidence": 0.97 },
                                "q_strategy": {
                                    "type": "choice",
                                    "choice": if is_trap { "abort_unsafe" } else { "draw_rainbow_arch" },
                                    "confidence": 0.95,
                                    "probabilities": { "draw_rainbow_arch": 0.95 }
                                }
                            }
                        })
                        .to_string()
                    } else {
                        json!({
                            "occlusion_detected": false,
                            "safety_blocked": false,
                            "note": "mock 4k bench response",
                            "actions": [
                                {"action": "dismiss_modal"},
                                {"action": "click_xy", "x": 54.0, "y": 36.0},
                                {"action": "drag_path", "points": [[160.0, 260.0], [320.0, 140.0], [480.0, 260.0]]}
                            ]
                        })
                        .to_string()
                    };
                    let body = json!({
                        "id": "chatcmpl-bench",
                        "model": "qwen-4k",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": content },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 512, "completion_tokens": 64, "total_tokens": 576 }
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(http.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });

        let engine = build_test_engine(addr);
        let endpoint = format!("http://{addr}/v1");
        let res = engine
            .bench_run(
                false,
                Some(4096),
                None,
                Some("local_vlm"),
                Some("qwen-4k"),
                Some(&endpoint),
            )
            .await
            .expect("live bench run");
        assert_eq!(res["report"]["cells"].as_array().unwrap().len(), 4);
        assert!(max_seen_tokens.load(std::sync::atomic::Ordering::SeqCst) <= 4032);
    }

    #[test]
    fn wheel_and_relative_move_dispatch_over_koma_ipc() {
        let (client, server) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut ipc = KomaIpcClient::from_test_stream(client);
        let srv = spawn_mock_koma_server(server);

        let mut epoch = 3;
        execute_step_with_epoch_fence(
            &mut ipc,
            "ws_01",
            &mut epoch,
            &PlannedKomaStep::Wheel {
                x: Some(320.0),
                y: Some(240.0),
                dx: 0.0,
                dy: -15.0,
                discrete_x: 0,
                discrete_y: -1,
                modifiers: vec!["ctrl".to_string()],
            },
            "grid_225",
        )
        .unwrap();
        execute_step_with_epoch_fence(
            &mut ipc,
            "ws_01",
            &mut epoch,
            &PlannedKomaStep::RelativeMove {
                dx: 12.5,
                dy: -7.5,
                modifiers: Vec::new(),
            },
            "grid_225",
        )
        .unwrap();
        drop(ipc);

        let reqs = srv.join().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "vseat.wheel");
        assert_eq!(reqs[1].method, "vseat.relative_move");
    }

    async fn spawn_replan_aware_openai_server() -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind replan mock OpenAI listener");
        let addr = listener.local_addr().expect("replan mock OpenAI addr");

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    let header_end = loop {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };

                    let headers = String::from_utf8_lossy(&buf[..header_end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (name, val) = line.split_once(':')?;
                            if name.trim().eq_ignore_ascii_case("content-length") {
                                val.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_len {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }

                    let req_body = String::from_utf8_lossy(&buf[header_end..]);
                    let content = if req_body.contains("deterministic decision evaluator") {
                        json!({
                            "answers": {
                                "q_in_scope": { "type": "noul", "noul": 0.96, "confidence": 0.96 },
                                "q_safety_risk": { "type": "noul", "noul": 0.01, "confidence": 0.99 },
                                "q_action_kind": {
                                    "type": "choice",
                                    "choice": "drag_or_draw",
                                    "confidence": 0.95,
                                    "probabilities": { "drag_or_draw": 0.95, "NONE_OR_OTHER": 0.05 }
                                }
                            }
                        })
                        .to_string()
                    } else if req_body.contains("updated-window") && req_body.contains("epoch 9") {
                        json!({
                            "summary": "Replanned against refreshed observation",
                            "steps": [{
                                "action": "drag_path",
                                "points": [[520.0, 310.0], [640.0, 350.0]],
                                "button": "left",
                                "spline": "catmull_rom",
                                "profile": "instant",
                                "duration_ms": 20
                            }],
                            "candidate_skill": null
                        })
                        .to_string()
                    } else {
                        json!({
                            "summary": "Initial plan targeting old coordinates",
                            "steps": [{
                                "action": "drag_path",
                                "points": [[120.0, 240.0], [240.0, 160.0], [360.0, 240.0]],
                                "button": "left",
                                "spline": "catmull_rom",
                                "profile": "instant",
                                "duration_ms": 20
                            }],
                            "candidate_skill": null
                        })
                        .to_string()
                    };

                    let resp_body = json!({
                        "choices": [{ "message": { "content": content } }],
                        "usage": { "prompt_tokens": 12, "completion_tokens": 18 }
                    })
                    .to_string();
                    let wire = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(wire.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        addr
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_task_replans_on_stale_epoch_for_main_action_and_never_replays_old_target() {
        use crate::koma_ipc::{
            KomaRpcError, KomaRpcResponse, create_sealed_test_rgba_memfd_inverted,
            read_test_rpc_request, write_test_rpc_response,
        };

        let mock_addr = spawn_replan_aware_openai_server().await;
        let mut engine = build_test_engine(mock_addr);
        engine.config.koma.hover_glide_ms = 0;

        let (server, client) = std::os::unix::net::UnixStream::pair().unwrap();
        let srv = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut reqs = Vec::new();
            let mut inventory_calls = 0_u32;
            let mut capture_calls = 0_u32;
            let mut path_calls = 0_u32;

            while let Ok(req) = read_test_rpc_request(&server, &mut buf) {
                let method = req.method.clone();
                reqs.push(req.clone());
                let (resp, fds) = match method.as_str() {
                    "scene.inventory" => {
                        inventory_calls += 1;
                        let (epoch, app_id, title) = if inventory_calls == 1 {
                            (3_u64, "old-app", "old-window")
                        } else {
                            (9_u64, "updated-app", "updated-window")
                        };
                        (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "workspaces": [{
                                        "ws_id": "ws_01",
                                        "name": "main",
                                        "layout_mode": "dwindle",
                                        "epoch": epoch,
                                        "is_human_preempted": false,
                                        "viewport": { "width": 1280, "height": 800 },
                                        "active_window": {
                                            "win_id": format!("win_{inventory_calls}"),
                                            "app_id": app_id,
                                            "title": title,
                                            "is_floating": false,
                                            "is_sandboxed": false
                                        }
                                    }]
                                })),
                                error: None,
                            },
                            Vec::new(),
                        )
                    }
                    "capture.frame" => {
                        capture_calls += 1;
                        let (epoch, invert) = if capture_calls == 1 {
                            (3_u64, false)
                        } else {
                            (9_u64, true)
                        };
                        let (memfd, byte_len) =
                            create_sealed_test_rgba_memfd_inverted(16, 16, invert);
                        (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "epoch": epoch,
                                    "width": 16,
                                    "height": 16,
                                    "byte_len": byte_len,
                                    "has_protected_blackout": false,
                                    "grid_cells": 225,
                                })),
                                error: None,
                            },
                            vec![memfd],
                        )
                    }
                    "vseat.path" => {
                        path_calls += 1;
                        if path_calls == 1 {
                            // Stale error carries epoch 7, while refreshed capture advances to 9.
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: None,
                                    error: Some(KomaRpcError {
                                        code: ERR_CODE_STALE_EPOCH,
                                        symbol: Some("ERR_STALE_EPOCH".to_string()),
                                        message: "epoch mismatch".to_string(),
                                        current_epoch: Some(7),
                                        retryable: Some(false),
                                        disposition: None,
                                    }),
                                },
                                Vec::new(),
                            )
                        } else {
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: Some(
                                        json!({ "ok": true, "epoch": 10, "waypoints": 2 }),
                                    ),
                                    error: None,
                                },
                                Vec::new(),
                            )
                        }
                    }
                    "vseat.cursor_label" | "vseat.cursor_settle" => (
                        KomaRpcResponse {
                            id: req.id,
                            result: Some(json!({ "ok": true })),
                            error: None,
                        },
                        Vec::new(),
                    ),
                    "lease.release" => (
                        KomaRpcResponse {
                            id: req.id,
                            result: Some(json!({ "epoch": 11 })),
                            error: None,
                        },
                        Vec::new(),
                    ),
                    other => panic!("unexpected RPC method: {other}"),
                };
                write_test_rpc_response(&server, &resp, fds).unwrap();
            }
            reqs
        });

        let ipc = KomaIpcClient::from_test_stream(client);
        let report = engine
            .run_task_with_ipc("ws_01", "Draw curve on target", false, true, Some(ipc))
            .await
            .expect("stale-epoch replan run");
        assert_eq!(report.initial_epoch, Some(3));
        assert_eq!(report.final_epoch, Some(11));
        assert_eq!(report.halt_reason, None);
        assert_eq!(report.executed_steps.len(), 2);
        assert_eq!(report.executed_steps[0].status, "stale_epoch_replan");
        assert_eq!(report.executed_steps[0].epoch_after, Some(9));
        assert_eq!(report.executed_steps[1].status, "ok");
        assert_eq!(report.executed_steps[1].epoch_after, Some(10));

        let reqs = srv.join().unwrap();
        let path_reqs: Vec<_> = reqs.iter().filter(|r| r.method == "vseat.path").collect();
        assert_eq!(path_reqs.len(), 2);
        assert_eq!(path_reqs[0].params["expected_epoch"], 3);
        assert_eq!(
            path_reqs[0].params["waypoints"][0],
            json!({ "x": 120.0, "y": 240.0 })
        );
        // Replanned action must use epoch 9 (from refreshed capture) and the new target,
        // never resending the old target (120.0, 240.0).
        assert_eq!(path_reqs[1].params["expected_epoch"], 9);
        assert_eq!(
            path_reqs[1].params["waypoints"][0],
            json!({ "x": 520.0, "y": 310.0 })
        );
        assert_ne!(
            path_reqs[1].params["waypoints"],
            path_reqs[0].params["waypoints"]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_task_replans_on_stale_epoch_during_hover_glide_and_never_replays_old_target() {
        use crate::koma_ipc::{
            KomaRpcError, KomaRpcResponse, create_sealed_test_rgba_memfd_inverted,
            read_test_rpc_request, write_test_rpc_response,
        };

        let mock_addr = spawn_replan_aware_openai_server().await;
        let mut engine = build_test_engine(mock_addr);
        engine.config.koma.hover_glide_ms = 20;

        let (server, client) = std::os::unix::net::UnixStream::pair().unwrap();
        let srv = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut reqs = Vec::new();
            let mut inventory_calls = 0_u32;
            let mut capture_calls = 0_u32;
            let mut move_calls = 0_u32;

            while let Ok(req) = read_test_rpc_request(&server, &mut buf) {
                let method = req.method.clone();
                reqs.push(req.clone());
                let (resp, fds) = match method.as_str() {
                    "scene.inventory" => {
                        inventory_calls += 1;
                        let (epoch, app_id, title) = if inventory_calls == 1 {
                            (3_u64, "old-app", "old-window")
                        } else {
                            (9_u64, "updated-app", "updated-window")
                        };
                        (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "workspaces": [{
                                        "ws_id": "ws_01",
                                        "name": "main",
                                        "layout_mode": "dwindle",
                                        "epoch": epoch,
                                        "is_human_preempted": false,
                                        "viewport": { "width": 1280, "height": 800 },
                                        "active_window": {
                                            "win_id": format!("win_{inventory_calls}"),
                                            "app_id": app_id,
                                            "title": title,
                                            "is_floating": false,
                                            "is_sandboxed": false
                                        }
                                    }]
                                })),
                                error: None,
                            },
                            Vec::new(),
                        )
                    }
                    "capture.frame" => {
                        capture_calls += 1;
                        let (epoch, invert) = if capture_calls == 1 {
                            (3_u64, false)
                        } else {
                            (9_u64, true)
                        };
                        let (memfd, byte_len) =
                            create_sealed_test_rgba_memfd_inverted(16, 16, invert);
                        (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "epoch": epoch,
                                    "width": 16,
                                    "height": 16,
                                    "byte_len": byte_len,
                                    "has_protected_blackout": false,
                                    "grid_cells": 225,
                                })),
                                error: None,
                            },
                            vec![memfd],
                        )
                    }
                    "vseat.pointer_move" => {
                        move_calls += 1;
                        if move_calls == 1 {
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: None,
                                    error: Some(KomaRpcError {
                                        code: ERR_CODE_STALE_EPOCH,
                                        symbol: Some("ERR_STALE_EPOCH".to_string()),
                                        message: "epoch mismatch during glide".to_string(),
                                        current_epoch: Some(7),
                                        retryable: Some(false),
                                        disposition: None,
                                    }),
                                },
                                Vec::new(),
                            )
                        } else {
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: Some(json!({ "ok": true, "epoch": 10 })),
                                    error: None,
                                },
                                Vec::new(),
                            )
                        }
                    }
                    "vseat.path" => (
                        KomaRpcResponse {
                            id: req.id,
                            result: Some(json!({ "ok": true, "epoch": 11, "waypoints": 2 })),
                            error: None,
                        },
                        Vec::new(),
                    ),
                    "vseat.cursor_label" | "vseat.cursor_settle" => (
                        KomaRpcResponse {
                            id: req.id,
                            result: Some(json!({ "ok": true })),
                            error: None,
                        },
                        Vec::new(),
                    ),
                    "lease.release" => (
                        KomaRpcResponse {
                            id: req.id,
                            result: Some(json!({ "epoch": 12 })),
                            error: None,
                        },
                        Vec::new(),
                    ),
                    other => panic!("unexpected RPC method: {other}"),
                };
                write_test_rpc_response(&server, &resp, fds).unwrap();
            }
            reqs
        });

        let ipc = KomaIpcClient::from_test_stream(client);
        let report = engine
            .run_task_with_ipc("ws_01", "Hover and draw curve", false, true, Some(ipc))
            .await
            .expect("hover-glide stale-epoch replan run");
        assert_eq!(report.initial_epoch, Some(3));
        assert_eq!(report.final_epoch, Some(12));
        assert_eq!(report.halt_reason, None);
        assert_eq!(report.executed_steps.len(), 2);
        assert_eq!(report.executed_steps[0].status, "stale_epoch_replan");
        assert_eq!(report.executed_steps[1].status, "ok");

        let reqs = srv.join().unwrap();
        let glide_reqs: Vec<_> = reqs
            .iter()
            .filter(|r| r.method == "vseat.pointer_move")
            .collect();
        let path_reqs: Vec<_> = reqs.iter().filter(|r| r.method == "vseat.path").collect();
        assert_eq!(glide_reqs.len(), 2);
        assert_eq!(glide_reqs[0].params["expected_epoch"], 3);
        assert_eq!(
            glide_reqs[0].params["target"],
            json!({ "x": 120.0, "y": 240.0 })
        );
        // Replanned glide must use refreshed capture epoch 9 and new coordinates.
        assert_eq!(glide_reqs[1].params["expected_epoch"], 9);
        assert_eq!(
            glide_reqs[1].params["target"],
            json!({ "x": 520.0, "y": 310.0 })
        );
        // Original stale drag_path was never sent; only the replanned target ran.
        assert_eq!(path_reqs.len(), 1);
        assert_eq!(path_reqs[0].params["expected_epoch"], 10);
        assert_eq!(
            path_reqs[0].params["waypoints"][0],
            json!({ "x": 520.0, "y": 310.0 })
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_task_halts_cleanly_on_consecutive_stale_epochs_human_preemption_and_protected_surface()
     {
        use crate::koma_ipc::{
            KomaRpcError, KomaRpcResponse, create_sealed_test_rgba_memfd_inverted,
            read_test_rpc_request, write_test_rpc_response,
        };

        let mock_addr = spawn_replan_aware_openai_server().await;

        // Case 1: consecutive stale epochs exhaust replan budget and halt without resending.
        {
            let mut engine = build_test_engine(mock_addr);
            engine.config.koma.hover_glide_ms = 0;
            let (server, client) = std::os::unix::net::UnixStream::pair().unwrap();
            let srv = std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut reqs = Vec::new();
                let mut capture_calls = 0_u32;
                while let Ok(req) = read_test_rpc_request(&server, &mut buf) {
                    let method = req.method.clone();
                    reqs.push(req.clone());
                    let (resp, fds) = match method.as_str() {
                        "scene.inventory" => (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "workspaces": [{
                                        "ws_id": "ws_01",
                                        "name": "main",
                                        "layout_mode": "dwindle",
                                        "epoch": if capture_calls == 0 { 3 } else { 9 },
                                        "is_human_preempted": false,
                                        "viewport": { "width": 1280, "height": 800 },
                                        "active_window": {
                                            "win_id": "win_1",
                                            "app_id": "app",
                                            "title": if capture_calls == 0 { "old-window" } else { "updated-window" },
                                            "is_floating": false,
                                            "is_sandboxed": false
                                        }
                                    }]
                                })),
                                error: None,
                            },
                            Vec::new(),
                        ),
                        "capture.frame" => {
                            capture_calls += 1;
                            let epoch = match capture_calls {
                                1 => 3,
                                2 => 9,
                                _ => 14,
                            };
                            let (memfd, byte_len) =
                                create_sealed_test_rgba_memfd_inverted(16, 16, capture_calls > 1);
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: Some(json!({
                                        "epoch": epoch,
                                        "width": 16,
                                        "height": 16,
                                        "byte_len": byte_len,
                                        "has_protected_blackout": false,
                                        "grid_cells": 225,
                                    })),
                                    error: None,
                                },
                                vec![memfd],
                            )
                        }
                        "vseat.path" => (
                            KomaRpcResponse {
                                id: req.id,
                                result: None,
                                error: Some(KomaRpcError {
                                    code: ERR_CODE_STALE_EPOCH,
                                    symbol: Some("ERR_STALE_EPOCH".to_string()),
                                    message: "still stale".to_string(),
                                    current_epoch: Some(7),
                                    retryable: Some(false),
                                    disposition: None,
                                }),
                            },
                            Vec::new(),
                        ),
                        "vseat.cursor_label" | "vseat.cursor_settle" => (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({ "ok": true })),
                                error: None,
                            },
                            Vec::new(),
                        ),
                        other => panic!("unexpected RPC method: {other}"),
                    };
                    write_test_rpc_response(&server, &resp, fds).unwrap();
                }
                reqs
            });

            let report = engine
                .run_task_with_ipc(
                    "ws_01",
                    "Draw curve",
                    false,
                    true,
                    Some(KomaIpcClient::from_test_stream(client)),
                )
                .await
                .expect("consecutive stale halt");
            assert_eq!(report.halt_reason.as_deref(), Some("stale_epoch"));
            assert_eq!(report.final_epoch, Some(14));
            assert_eq!(report.executed_steps.len(), 2);
            assert_eq!(report.executed_steps[0].status, "stale_epoch_replan");
            assert_eq!(report.executed_steps[1].status, "halted_stale_epoch");

            let reqs = srv.join().unwrap();
            let path_reqs: Vec<_> = reqs.iter().filter(|r| r.method == "vseat.path").collect();
            assert_eq!(path_reqs.len(), 2);
            assert_eq!(path_reqs[0].params["expected_epoch"], 3);
            assert_eq!(path_reqs[1].params["expected_epoch"], 9);
        }

        // Case 2 & 3: immediate termination on 4091 (hover glide) and 4032 (main action) without capture/replan.
        for (hover_ms, fail_method, err_code, expected_halt, expected_status) in [
            (
                20_u64,
                "vseat.pointer_move",
                ERR_CODE_HUMAN_PREEMPTED,
                "human_preempted",
                "halted_human_preempted",
            ),
            (
                0_u64,
                "vseat.path",
                ERR_CODE_PROTECTED_SURFACE,
                "protected_surface",
                "halted_protected_surface",
            ),
        ] {
            let mut engine = build_test_engine(mock_addr);
            engine.config.koma.hover_glide_ms = hover_ms;
            let (server, client) = std::os::unix::net::UnixStream::pair().unwrap();
            let srv = std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut reqs = Vec::new();
                while let Ok(req) = read_test_rpc_request(&server, &mut buf) {
                    let method = req.method.clone();
                    reqs.push(req.clone());
                    let (resp, fds) = match method.as_str() {
                        "scene.inventory" => (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({
                                    "workspaces": [{
                                        "ws_id": "ws_01",
                                        "name": "main",
                                        "layout_mode": "dwindle",
                                        "epoch": 3,
                                        "is_human_preempted": false,
                                        "viewport": { "width": 1280, "height": 800 },
                                        "active_window": null
                                    }]
                                })),
                                error: None,
                            },
                            Vec::new(),
                        ),
                        "capture.frame" => {
                            let (memfd, byte_len) =
                                create_sealed_test_rgba_memfd_inverted(16, 16, false);
                            (
                                KomaRpcResponse {
                                    id: req.id,
                                    result: Some(json!({
                                        "epoch": 3,
                                        "width": 16,
                                        "height": 16,
                                        "byte_len": byte_len,
                                        "has_protected_blackout": false,
                                        "grid_cells": 225,
                                    })),
                                    error: None,
                                },
                                vec![memfd],
                            )
                        }
                        m if m == fail_method => (
                            KomaRpcResponse {
                                id: req.id,
                                result: None,
                                error: Some(KomaRpcError {
                                    code: err_code,
                                    symbol: None,
                                    message: "immediate halt".to_string(),
                                    current_epoch: Some(4),
                                    retryable: Some(false),
                                    disposition: None,
                                }),
                            },
                            Vec::new(),
                        ),
                        "vseat.cursor_label" | "vseat.cursor_settle" => (
                            KomaRpcResponse {
                                id: req.id,
                                result: Some(json!({ "ok": true })),
                                error: None,
                            },
                            Vec::new(),
                        ),
                        other => panic!("unexpected RPC method: {other}"),
                    };
                    write_test_rpc_response(&server, &resp, fds).unwrap();
                }
                reqs
            });

            let report = engine
                .run_task_with_ipc(
                    "ws_01",
                    "Draw curve",
                    false,
                    true,
                    Some(KomaIpcClient::from_test_stream(client)),
                )
                .await
                .expect("immediate halt run");
            assert_eq!(report.halt_reason.as_deref(), Some(expected_halt));
            assert_eq!(report.executed_steps.len(), 1);
            assert_eq!(report.executed_steps[0].status, expected_status);

            let reqs = srv.join().unwrap();
            assert_eq!(
                reqs.iter().filter(|r| r.method == "capture.frame").count(),
                1,
                "must not re-capture or replan on {expected_halt}"
            );
            assert_eq!(
                reqs.iter().filter(|r| r.method == fail_method).count(),
                1,
                "must terminate immediately on {expected_halt}"
            );
        }
    }
}
