/**
 * The single place that talks to the backend.
 *
 * Every call goes through `request`, so the bearer token, error shape and JSON
 * handling are decided once. The old UI did `fetch` inline in ~40 places and
 * each site invented its own error handling; a 500 usually surfaced as a
 * silently empty panel.
 */

const TOKEN_KEY = 'sprite.apiToken'

export function getToken(): string {
  try {
    return localStorage.getItem(TOKEN_KEY) ?? ''
  } catch {
    return ''
  }
}

export function setToken(token: string) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch {
    /* private browsing - the app still works, it just cannot remember */
  }
}

// --- models -------------------------------------------------------------
// `llm_name` is the IMAGE model and a *brain* is the text model that plans and
// never draws (.ai/domain.md). They are separate shapes here for that reason:
// tokens and tok/s exist only for brains, and one table with blank columns
// would re-create exactly the confusion domain.md records.

export type ModelEntry = {
  name: string
  kind: 'hf-cache' | 'hf-file' | 'checkpoint-tree' | 'local'
  tier: 'required' | 'optional'
  repo: string | null
  dest: string | null
  gated: boolean
  fetch_self: boolean
  size_bytes: number | null
  why: string | null
  skipping: string | null
  provenance: string | null
  present: boolean
  downloadable: boolean
  /**
   * On disk AND re-fetchable. A locally trained adapter is never deletable
   * from the UI: it is hours of GPU time and exists nowhere else.
   */
  deletable: boolean
}

export type BrainStats = {
  calls: number
  failures: number
  out_tokens: number | null
  total_tokens: number | null
  avg_tok_s: number | null
  p50_generate_s: number | null
  p95_generate_s: number | null
  avg_cold_load_s: number | null
  last_used: string | null
}

export type ImageStats = {
  calls: number
  failures: number
  cache_hits: number
  avg_ms: number | null
  p50_ms: number | null
  p95_ms: number | null
  last_used: string | null
}

export type ModelsStatus = {
  manifest_loaded: boolean
  manifest_path: string
  models_dir: string
  declared: ModelEntry[]
  dead: string[]
  missing_required: string[]
  totals: {
    declared: number
    present: number
    required_gb: number
    all_gb: number
    missing_gb: number
  }
  gateway: Record<string, unknown>
  active: string | null
  roster: { value: string; label: string; available: boolean }[]
  brains: Record<string, BrainStats>
  images: Record<string, ImageStats>
  audio: { kind: string; calls: number; failures: number; avg_ms: number | null }[]
  audio_note: string
  timeseries: { day: string; kind: string; calls: number; tokens: number }[]
  days: number
}

export type ModelDownload = {
  id: string
  entry: string
  /** One queue carries both, so a delete can never race a fetch. */
  op: 'download' | 'delete'
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  bytes_total: number | null
  bytes_done: number
  /**
   * Measured from free disk before/after a delete, not the declared size: an
   * HF repo's blobs sit in a shared store, so removing one can reclaim less
   * than its manifest figure.
   */
  bytes_freed: number | null
  /** Clamped server-side; the raw bytes can exceed the total. null = unknown. */
  progress_pct: number | null
  error: string | null
  requested_by: string
  created_at: string
  started_at: string | null
  finished_at: string | null
}

/** An error that carries the server's own explanation, not just a status. */
export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
  }
}

/** Turn FastAPI's `detail` into something a person can act on.
 *
 * For most errors `detail` is a sentence and this returns it unchanged. For a
 * 422 it is an ARRAY of validation objects, and the previous `String(detail)`
 * turned that into the literal text `[object Object]` - so the server said
 * "name: String should have at least 2 characters" and the user was shown
 * nothing at all. Measured against the live endpoint:
 *
 *   {"detail":[{"type":"string_too_short","loc":["body","name"],
 *               "msg":"String should have at least 2 characters"}]}
 *
 * `loc` starts with "body" (or "query"), which is noise to the person reading
 * it - they know where they typed it. Dropped, leaving the field name.
 */
function describeDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  // The brain routes (/api/text, /api/entity-prompt) refuse with
  // {reason, detail, retry_after_s}: show the sentence, not the JSON.
  if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
    const d = detail as { reason?: unknown; detail?: unknown; retry_after_s?: unknown }
    if (typeof d.detail === 'string') {
      const retry = typeof d.retry_after_s === 'number' ? ` Try again in ~${d.retry_after_s} s.` : ''
      return (d.reason === 'busy' ? 'GPU busy - ' : '') + d.detail + retry
    }
  }
  if (!Array.isArray(detail)) return JSON.stringify(detail)

  return detail
    .map((d) => {
      if (typeof d === 'string') return d
      const item = d as { loc?: unknown; msg?: unknown }
      const where = Array.isArray(item.loc)
        ? item.loc.filter((p) => p !== 'body' && p !== 'query').join('.')
        : ''
      const what = typeof item.msg === 'string' ? item.msg : JSON.stringify(d)
      return where ? `${where}: ${what}` : what
    })
    .join('; ')
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  // FormData sets its own multipart boundary; forcing JSON here breaks uploads.
  if (init.body && !(init.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(path, { ...init, headers })
  const text = await res.text()
  let body: unknown = null
  if (text) {
    try {
      body = JSON.parse(text)
    } catch {
      body = text
    }
  }

  if (!res.ok) {
    // FastAPI puts the useful part in `detail`, and it is usually a sentence
    // written for exactly this moment. Prefer it over "Request failed".
    const detail =
      (body && typeof body === 'object' && 'detail' in body
        ? describeDetail((body as { detail: unknown }).detail)
        : typeof body === 'string' && body
          ? body
          : `${res.status} ${res.statusText}`)
    throw new ApiError(res.status, detail)
  }
  return body as T
}

/**
 * Fetch a PROTECTED binary resource and hand back an object URL.
 *
 * WHY THIS EXISTS - THE ONE THING BEARER AUTH CANNOT DO
 *
 * A browser sends no `Authorization` header when it loads `<img src>`, follows
 * `<a href>`, or navigates to a page. So the moment the API starts enforcing
 * keys, every plain `<img src="/api/jobs/{id}/sheet">` 401s - and it looks like
 * a broken image, not an auth failure, which is a miserable thing to debug.
 *
 * This was latent in the repo for a while: `/api/jobs/{id}/sheet` has always
 * called `auth.require`, and it only worked because no key existed yet, so the
 * API was in open mode and authorised everyone. Minting the first key would
 * have broken the sheet and tile previews with no warning.
 *
 * Fetching here instead puts the request back on the XHR path, where the token
 * IS sent. The caller owns the returned URL and must `URL.revokeObjectURL` it -
 * see `useAuthedObjectUrl` in hooks.ts, which does that on unmount.
 *
 * Note this is NOT needed for `/images/*`: that is a StaticFiles mount and is
 * deliberately left unauthenticated. See `.ai/specs/api-auth-lockdown/plan.md`
 * for why that is safe (unguessable names, no directory listing, and every
 * endpoint that enumerates names requires a key).
 */
export async function fetchObjectUrl(path: string): Promise<string> {
  const headers = new Headers()
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)

  const res = await fetch(path, { headers })
  if (!res.ok) {
    // A binary route's error body is JSON from FastAPI, but do not assume it:
    // a proxy or a crash can put HTML here, and `.json()` would then throw and
    // mask the real status.
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body && typeof body === 'object' && 'detail' in body) {
        detail = String((body as { detail: unknown }).detail)
      }
    } catch {
      /* keep the status line */
    }
    throw new ApiError(res.status, detail)
  }
  return URL.createObjectURL(await res.blob())
}

// --- types ----------------------------------------------------------------

export interface AuthMode {
  enforced: boolean
  active_keys: number
  legacy_token: boolean
  message: string
}

export interface ApiKey {
  id: string
  name: string
  key_prefix: string
  scopes: string[]
  created_at: string | null
  last_used_at: string | null
  revoked: boolean
}

export interface NewApiKey extends Omit<ApiKey, 'revoked' | 'last_used_at'> {
  token: string
  bootstrap: boolean
  /** Set by a rotation: the id whose secret this replaced (now revoked). */
  rotated_from?: string
  /** UI-only: this was a rotation, and whether this browser adopted it. */
  rotated?: boolean
  adopted?: boolean
}

export interface Asset {
  id: string
  source: 'image' | 'job'
  kind: string
  title: string
  url: string | null
  created_at: string | null
  job_id: string | null
  model: string | null
  atlas_url: string | null
}

export type ReferenceKind = 'core' | 'sprite' | 'tile' | 'map'

/**
 * One ground type in a map.
 *
 * `color` is not a display hint - it is the colour the biome painting is FORCED
 * to, so quantising is a lookup rather than a nearest-match. `tile` reuses an
 * existing tile and costs no GPU; without it, `prompt` generates one.
 */
export interface Terrain {
  name: string
  color: string
  prompt?: string | null
  tile?: string | null
}

/**
 * How a map's missing props are getting on.
 *
 * `final` is the field to branch on, not `state`. A map can sit at
 * `complete: false` because the resolver is still working or because it died,
 * and those look identical from the outside - so a UI without this either
 * spins forever or gives up on a map that was about to finish.
 *
 * `null` on a map means nothing was ever missing.
 */
export interface PropsStatus {
  state: 'working' | 'partial' | 'failed' | 'lost' | string
  final: boolean
  progress_pct: number | null
  detail: string | null
  job_id: string
}

export interface MapSummary {
  job_id: string
  name: string | null
  status: string
  size: number | null
  terrains: string[]
  picture_url: string | null
  map_url: string | null
  props: PropsStatus | null
  created_at: string | null
}

/**
 * One world's verdict.
 *
 * `per_screen` is the only number here a human can feel: something2's canvas is
 * a fixed 1280x720 and a tile projects to a 128x64 diamond, so a screen is ~225
 * tiles. Under 3 and the world reads as empty space.
 */
export interface WorldRow {
  key: string
  name: string
  biomes: string[]
  density: string
  per_screen: number
  creatures: number
  area: number
  biome_multiplier: number
  flora: string[]
  creature_types: string[]
  variety: number
  leaders: number
  /** surface | deep — a region descends, so this should ramp outward. */
  depth: string | null
  /** Projected JSON per second down ONE socket for a parked player. */
  socket_kib_s: number
  verdict: 'ok' | 'EMPTY' | 'CROWDED'
}

export interface WorldReport {
  worlds: WorldRow[]
  problems: string[]
  ok: boolean
  totals: {
    worlds: number
    creatures: number
    mean_per_screen: number
    min_per_screen: number
    max_per_screen: number
    empty_worlds: number
  }
  notes: string[]
  /** See WorldListItem.hand_edited — the report carries it for the same reason. */
  hand_edited?: boolean
  edited_at?: string | null
}

export interface WorldListItem {
  name: string
  region?: string
  worlds?: number
  creatures?: number
  mean_per_screen?: number
  empty_worlds?: number
  ok?: boolean
  /** Whether the `.gen.json` sidecar exists, i.e. whether PATCH can work. */
  editable?: boolean
  params?: Record<string, unknown> | null
  /**
   * Whether this spec came back from something2's World Map Editor rather than
   * being generated here. A DIFFERENT question from `editable`: a hand-edited
   * region is both, because it CAN be regenerated and doing so discards an
   * admin's work, so it has to be asked for by name.
   */
  hand_edited?: boolean
  edited_at?: string | null
  bytes?: number
  created_at?: number
  spec_url?: string
  preview_url?: string
  error?: string
}

export interface NewMap {
  job_id: string
  name: string
  grid: { w: number; h: number }
  tile: { w: number; h: number; ratio: number }
  picture: { w: number; h: number }
  tiles: { reused: number; to_generate: number }
  projection: string
  poll: string
  map: string
}

export interface Reference {
  id: string
  kind: ReferenceKind
  label: string
  url: string | null
  /** Measurement-grade: palette-locked, hard alpha, isolated. Gates profiles. */
  usable: boolean | null
  why: string
  /** Good enough to train a style on. Far more permissive. Gates training. */
  trainable: boolean | null
  trainable_why: string | null
  /** Small PNG for the grid. Falls back to `url` when not yet generated. */
  thumb_url: string | null
  metrics: Record<string, unknown>
  created_at: string | null
}

export interface ReferenceList {
  items: Reference[]
  total: number
  usable: number
  trainable: number
  enough_to_train: boolean
  enough_to_measure: boolean
}

export interface StyleProfile {
  id: string
  name: string
  palette: string[] | null
  cell_w: number | null
  cell_h: number | null
  colors: number | null
  outline: { width: number; color: string } | null
  projection_ratio: number | null
  elevation: string | null
  lora_path: string | null
  trigger_token: string | null
  gaps?: string[]
}

export interface Job {
  /**
   * The server calls this `job_id`, not `id` — see `_row_to_job` in jobs.py.
   * It is the same name `POST /api/jobs` returns and the name something2 polls
   * on, so the contract is right and the client was wrong. Declaring `id` here
   * typed a field that never arrives, so `job.id.slice(0, 8)` threw on the
   * first poll of every job and took the whole tab down with it.
   */
  job_id: string
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  kind?: string
  progress_pct: number
  progress_msg: string | null
  stage: string | null
  error: string | null
  sheet_url?: string
  created_at: string | null
  updated_at: string | null
}

export interface CoreModel {
  value: string
  label: string
  /** What default_model() returns - scripts and API callers get this one. */
  default: boolean
  /**
   * What the entity tab preselects. Deliberately NOT the same as `default`:
   * the UI wants the best image (Qwen, ~4 min), a batch caller must not get
   * that silently. See .ai/decisions/0012.
   */
  ui_default?: boolean
  available: boolean
  reason: string | null
  missing: string[]
  /** True for adapters trained on this machine, which sort to the top. */
  trained?: boolean
  trigger?: string | null
  /** Served by the long-lived Qwen process (qwen_server.py). */
  persistent?: boolean
}

/**
 * A GGUF image model (`gguf:<stem>`) runs only as a step-1 core, in its own
 * subprocesses. Tiles load through get_sd_pipeline and cannot use one, so
 * they filter it out.
 */
export const isGguf = (m: CoreModel) => m.value.startsWith('gguf:')

/**
 * Can the warm panel load this ahead of time? Diffusers checkpoints, and the
 * persistent Qwen model (warming starts its process). A per-image GGUF such
 * as the 20-step Q3_K_M keeps nothing resident, so there is nothing to warm.
 */
export const isWarmable = (m: CoreModel) => !isGguf(m) || !!m.persistent

export interface TrainingRun {
  id: string
  base_model: string
  config: Record<string, unknown>
  dataset_size: number | null
  status: 'queued' | 'running' | 'done' | 'failed'
  steps_done: number
  steps_total: number | null
  loss: number | null
  output_path: string | null
  error: string | null
  created_at: string | null
  started_at: string | null
  finished_at: string | null
}

/**
 * What a command changes if it runs. Not a boolean, because the three cases
 * want three different treatments: "nothing" runs on a click, "files" says
 * where the output lands, "database" needs a confirmation with a rowcount.
 */
export type CommandWrites = 'nothing' | 'files' | 'database'

export interface Command {
  name: string
  label: string
  group: string
  writes: CommandWrites
  summary: string
  detail: string
  minutes: number
  /** False when the image lacks something the command needs. */
  available: boolean
  unavailable_why: string | null
}

export interface CommandListing {
  commands: Command[]
  groups: string[]
  /** Live reference rows the database write could touch. Null if unreachable. */
  stakes: { trainable: number | null; with_reason: number | null; why?: string }
  /** True while these share the single generation worker. */
  shares_worker: boolean
}

export interface CommandStatus {
  task_id: string
  status: string
  name: string | null
  lines: string[]
  message: string | null
  exit_code: number | null
  /** Killed for exceeding the time limit; `lines` is what it managed. */
  timed_out: boolean
  /** The task itself blew up. A non-zero `exit_code` is NOT this. */
  crashed: boolean
  error: string | null
}

export interface TrainingReadiness {
  ready: boolean
  usable_references: number
  min_images: number
  busy: boolean
  why: string
  kinds: string[]
  per_kind: Record<string, number>
  /** References no successful run has consumed - what incremental would use. */
  new_references: number
  new_per_kind: Record<string, number>
  min_new_images: number
}

export interface SheetEngine {
  /** Fixed by the task, not chosen per request - there is no dropdown. */
  fixed: boolean
  label: string
  transformer?: string
  transformer_repo?: string
  encoder_repo?: string
  steps?: number
  loras?: { repo: string; weight: string; role: string }[]
  /** Repo ids not in the local cache. Repo-level, so empty is not a promise. */
  missing?: string[]
  concept_note?: string
  /** Set instead of the detail when the API process could not read it. */
  unreadable?: string
}

/** One renderer a sheet job may name in `engine` (GET /api/action-catalog). */
export interface SheetEngineOption {
  name: string
  label: string
  summary: string
  experimental: boolean
  /** Which renderer draws the direction views; the pose engines reuse diffusers. */
  turnaround: string
  available: boolean
  unavailable_reason: string | null
}

export interface ActionCatalog {
  actions: { id: string; label: string; max_frames: number }[]
  directions: { id: string; family: string }[]
  engine?: SheetEngine
  engines?: SheetEngineOption[]
  default_engine?: string
}

export interface RecentTask {
  id: number
  timestamp: string
  prompt: string
  file_path: string | null
  duration_ms: number | null
  error: string
  task_id: string | null
  progress_pct: number
  progress_msg: string | null
  image_type: string | null
  llm_name?: string
}

export interface EditCapabilities {
  model: string
  note: string
  enabled?: boolean
  reason?: string | null
}

export interface Core {
  id: number
  file_path: string
  prompt: string
  created_at?: string | null
}

export interface CoreList {
  items: Core[]
  total: number
  limit: number
  offset: number
  /** Tags mined from every core prompt, most used first, for the search box. */
  suggestions: string[]
}

/**
 * One entry in the activity feed: an API call, a queued job, or a UI task.
 *
 * `requested_by` is the API KEY's name, not a person and not a machine. On this
 * network it is the only identity that separates callers - see `client_addr`.
 */
/** Ledger kinds whose file is sound, not pixels. Branch on this, not on the
 * URL's extension: `kind` is what the ledger says the row is. */
export const AUDIO_KINDS = ['music', 'ambience', 'sfx'] as const
export const isAudioKind = (kind: string) =>
  (AUDIO_KINDS as readonly string[]).includes(kind)

/** What a listener needs to judge a loop. Loop points are SAMPLE offsets. */
export interface AudioInfo {
  style: string | null
  seed: number | null
  bpm: number | null
  time_signature: number | string | null
  duration_s: number | null
  sample_rate: number | null
  loop_start: number | null
  loop_end: number | null
  seam_rms_jump_db: number | null
  author: string | null
}

/**
 * How far along an unfinished row is. `pct` and `msg` come straight from the
 * worker - a sheet job counts cells, `cell 75/208` - and nothing in the UI
 * derives them, so they cannot disagree with the job row itself.
 */
export interface JobProgress {
  pct: number | null
  /** The build stage, e.g. `actions-denoise`. Jobs only. */
  stage: string | null
  msg: string | null
}

export interface ActivityItem {
  /**
   * WHO ASKED. Not "which table owns the artefact", which is what this meant
   * before `.ai/decisions/0017` — and why `ui` is gone: the browser calls with
   * an ordinary API key, so its work was filed under `api` and the "This
   * browser" filter only ever matched pre-migration-018 history. `requested_by`
   * is the identity that actually separates callers.
   */
  source: 'api' | 'internal' | 'unknown'
  /** WHAT RAN IT: a `jobs` row owns the work (202/poll), or it does not. */
  lane: 'job' | 'sync'
  id: string
  kind: string
  name: string | null
  status: string
  served_from: string
  title: string
  model: string | null
  url: string | null
  /** Set for audio kinds only. */
  audio?: AudioInfo | null
  /** Set only while a row is queued or running; null once it is finished. */
  progress?: JobProgress | null
  job_id: string | null
  error: string | null
  duration_ms: number | null
  requested_by: string
  /**
   * The address this process SAW, which is the docker bridge gateway
   * (172.18.0.1) for every external caller - there is no reverse proxy, and LAN
   * traffic crosses `netsh interface portproxy` first, which rewrites the
   * source again. Rendered with that caveat attached rather than as an IP.
   */
  client_addr: string | null
  /**
   * Whatever the caller put in `X-Forwarded-For`. Nothing sits in front of this
   * service to set it, so it is volunteered, not verified — useful when a
   * script identifies itself, worthless as proof of origin.
   */
  forwarded_for: string | null
  created_at: string | null
  finished_at: string | null
}

export interface ActivityFeed {
  total: number
  limit: number
  offset: number
  items: ActivityItem[]
  /** Still queued or running, OLDEST FIRST - the order the GPU will reach them. */
  active: ActivityItem[]
  counts: { source: string; lane: string; status: string; n: number }[]
  /**
   * Every caller seen in the feed, most active first; ignores the filters.
   * This is the "who asked" filter's options — a key name, because `api_keys`
   * carries no type column and the address is the docker bridge for everyone.
   */
  principals: { name: string; source: string; n: number }[]
  /**
   * Every model seen in the feed, most used first; ignores the filters.
   * `model_kind` splits brains from image checkpoints: they share this column
   * and must not share one flat list.
   */
  models: { model: string; model_kind: 'brain' | 'image'; n: number }[]
  /** What the card is doing, from the gateway hold and the worker's nvidia-smi sample. */
  gpu?: GpuState
}

/**
 * A registered non-task GPU user (gpu_claim: a probe, spike or hand-run
 * stage). While one exists every gated job is deferred.
 */
export interface GatewayHold {
  token: string
  label: string
  owner: string
  model: string | null
  since: number
  held_for_s: number
  progress: string | null
  pct?: number | null
}

/**
 * `idle` is the ONLY state that may be shown as idle. `unknown` means no fresh
 * hardware reading - never render it as idle.
 */
export type GpuStateName = 'held' | 'working' | 'busy_unregistered' | 'idle' | 'unknown'

export interface GpuState {
  state: GpuStateName
  detail: string
  sample?: {
    used_mb: number
    total_mb: number
    util: number
    util_peak: number
    measured_s_ago: number
  }
  hold?: GatewayHold
}

export interface NamedEntity {
  name: string
  id: string
  prompt: string
  model: string | null
  seed: number | null
  cutout: boolean
  url: string | null
  on_disk: boolean
  finished_at: string | null
}

/**
 * The model gateway: one active image model holds the GPU, jobs for other
 * models are deferred. Spec: .ai/specs/model-gateway/plan.md.
 */
export interface GatewayActive {
  model: string
  pinned: boolean
  since: number
  last_activity: number
  idle_for_s: number
  pin_release_in_s: number | null
}

export type GatewayPhase = 'queued' | 'waiting' | 'loading'

export interface GatewaySwitching {
  from: string | null
  to: string
  started: number
  /** Last MEASURED load for `to` (fallback 10 s). A cold load can exceed it. */
  expected_s: number
  phase: GatewayPhase
  elapsed_s: number
  loading_started?: number
}

export interface GatewayPending {
  task_id: string
  model: string
  task: string
  queued_at: number
  /** The reason, when the worker deferred it. */
  deferred?: string
  running?: boolean
}

export interface GatewayChoice {
  value: string
  label: string
  available: boolean
  /** A fixed-model job label (sheet edit, audio, training), not a checkpoint. */
  fixed?: boolean
}

export interface GatewayStatus {
  active: GatewayActive | null
  switching: GatewaySwitching | null
  /** A registered script holding the card; every gated job defers meanwhile. */
  hold?: GatewayHold | null
  gpu?: GpuState
  pending: GatewayPending[]
  by_model: Record<string, { queued: number; running: number; deferred: number }>
  idle_s: number
  recheck_s: number
  choices: GatewayChoice[]
}

export interface GatewaySwitchResult extends Omit<GatewayStatus, 'choices'> {
  status: 'switching' | 'already_active'
  forced?: boolean
  deferred?: number
}

/** The worker writes `progress_msg = "Deferred - <reason>"` on a deferred row. */
const DEFERRED_PREFIX = 'Deferred - '
export function deferredReason(msg: string | null | undefined): string | null {
  return msg && msg.startsWith(DEFERRED_PREFIX) ? msg.slice(DEFERRED_PREFIX.length) : null
}

/** `images`: concepts, edits, API images. `sprites`: sheets, tiles, maps,
 *  effects and their `_job_` work folders. `audio`: music, ambience, sfx. */
export type CleanupCategory = 'images' | 'sprites' | 'audio'

export type CleanupQuery = {
  older_than_days: number
  categories: CleanupCategory[]
  /** Spare named items something2 fetches by name (all audio is named). */
  keep_named: boolean
}

export type CleanupResult = {
  applied: boolean
  cutoff: string
  per_category: Record<string, { rows: number; files: number; dirs: number; bytes: number }>
  protected: Record<string, number>
  named_kept: Record<string, number>
  rows: number
  files: number
  dirs: number
  bytes: number
  freed_bytes?: number
  error_count?: number
  errors?: string[]
}

// --- calls ----------------------------------------------------------------

export const api = {
  authMode: () => request<AuthMode>('/api/auth/mode'),
  listKeys: () => request<{ keys: ApiKey[]; mode: AuthMode }>('/api/auth/keys'),
  createKey: (name: string, scopes: string[]) =>
    request<NewApiKey>('/api/auth/keys', {
      method: 'POST',
      body: JSON.stringify({ name, scopes }),
    }),
  revokeKey: (id: string) =>
    request<unknown>(`/api/auth/keys/${id}`, { method: 'DELETE' }),
  /** New secret for an existing key: same name and scopes, old one revoked. */
  rotateKey: (id: string) =>
    request<NewApiKey>(`/api/auth/keys/${id}/rotate`, { method: 'POST' }),

  assets: (params: { kind?: string; source?: string; q?: string; limit?: number; offset?: number }) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') qs.set(k, String(v))
    })
    return request<{ total: number; limit: number; offset: number; items: Asset[] }>(
      `/api/assets?${qs}`,
    )
  },
  assetKinds: () =>
    request<{ groups: { source: string; kind: string; n: number }[] }>('/api/assets/kinds'),

  /**
   * The generation feed and the pending list, in one response.
   *
   * Deliberately one call: two would let the pending panel show an item that
   * the history below it already reports as finished, and at a 4s poll that
   * window is frequent rather than theoretical.
   */
  activity: (params: {
    source?: string
    lane?: string
    /** An exact key name from `ActivityFeed.principals`, not a substring. */
    requested_by?: string
    status?: string
    kind?: string
    model?: string
    q?: string
    limit?: number
    offset?: number
  } = {}) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') qs.set(k, String(v))
    })
    const s = qs.toString()
    return request<ActivityFeed>(`/api/activity${s ? `?${s}` : ''}`)
  },

  /** Named entities the facade can serve from cache, newest first. */
  entities: () => request<{ entities: NamedEntity[]; count: number }>('/api/entities'),
  /**
   * Hide an asset, or with `purge` delete its file from disk too.
   *
   * The job row survives either way - something2 may still be polling that id.
   * `purge` is what reclaims the disk, and it is the half that cannot be undone.
   */
  deleteAsset: (source: string, id: string, purge = false) =>
    request<{ deleted: { source: string; id: string }; purged: string[] }>(
      `/api/assets/${source}/${id}${purge ? '?purge=true' : ''}`,
      { method: 'DELETE' },
    ),

  /** What an age-based cleanup WOULD delete. Deletes nothing; takes seconds. */
  cleanupPreview: (q: CleanupQuery) =>
    request<CleanupResult>(
      `/api/assets/cleanup?${new URLSearchParams({
        older_than_days: String(q.older_than_days),
        categories: q.categories.join(','),
        keep_named: String(q.keep_named),
      })}`,
    ),

  /** Delete generated output older than N days. Irreversible; needs `admin`. */
  cleanupApply: (q: CleanupQuery) =>
    request<CleanupResult>('/api/assets/cleanup', {
      method: 'POST',
      body: JSON.stringify({ ...q, confirm: true }),
    }),

  /**
   * File an already-generated image as a reference. EXPLICIT and one at a time.
   *
   * Never call this in a loop over a listing. References are what style
   * profiles and LoRA training read, so bulk-admitting model output makes the
   * model its own yardstick — see the endpoint's docstring and ADR 0009.
   */
  promoteAsset: (body: {
    source: string
    id: string
    kind: ReferenceKind
    label?: string
  }) =>
    request<{
      id: string
      kind: string
      url: string | null
      label: string
      usable: boolean | null
      why: string
      trainable?: boolean | null
    }>('/api/references/from-asset', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  references: (kind?: ReferenceKind) =>
    request<ReferenceList>(`/api/references${kind ? `?kind=${kind}` : ''}`),
  uploadReference: (kind: ReferenceKind, file: File, label?: string) => {
    const fd = new FormData()
    fd.set('kind', kind)
    fd.set('file', file)
    if (label) fd.set('label', label)
    return request<Reference>('/api/references', { method: 'POST', body: fd })
  },
  deleteReference: (id: string) =>
    request<unknown>(`/api/references/${id}`, { method: 'DELETE' }),
  remeasure: (id: string) =>
    request<Reference>(`/api/references/${id}/remeasure`, { method: "POST" }),
  remeasureAll: (kind?: ReferenceKind) =>
    request<{
      remeasured: number
      by_kind: { kind: string; total: number; usable: number; trainable: number }[]
    }>(`/api/references/remeasure-all${kind ? `?kind=${kind}` : ""}`, { method: "POST" }),

  profiles: () => request<{ items: StyleProfile[]; total: number }>('/api/style-profiles'),
  deriveProfile: (name: string, reference_ids: string[] = []) =>
    request<StyleProfile>('/api/style-profiles/derive', {
      method: 'POST',
      body: JSON.stringify({ name, reference_ids }),
    }),
  deleteProfile: (id: string) =>
    request<unknown>(`/api/style-profiles/${id}`, { method: 'DELETE' }),

  jobs: (limit = 25) => request<{ jobs: Job[] }>(`/api/jobs?limit=${limit}`),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  // `Record<string, unknown>` here, and on startTraining and createTile, is
  // where TypeScript stops helping: any key at all type-checks, and the API
  // silently DROPS one its pydantic model does not declare. That pairing cost
  // a real bug - JobSpec never declared `concept_check` while the server's own
  // refusal message told callers to send it, so the documented escape hatch
  // never worked. See scripts/test-spec-fields.py.
  //
  // Checked from this side too, 2026-08-27: all 12 call sites in
  // frontend/src that pass an object body, against the 56 declared model
  // fields and 24 Query/Form params. Every key is declared; nothing the UI
  // sends is being dropped. 12 is the complete denominator - of 64 `api.*`
  // call sites the other 52 pass scalars or nothing.
  //
  // Not automated, and worth knowing why: the suites run in a container that
  // mounts only src/sprite_generator and scripts, so a check living there
  // cannot see frontend/. Typing these three bodies would move the guarantee
  // into the compiler and is the real fix.
  createJob: (spec: Record<string, unknown>) =>
    request<{ job_id: string; status: string }>('/api/jobs', {
      method: 'POST',
      body: JSON.stringify(spec),
    }),
  cancelJob: (id: string) => request<unknown>(`/api/jobs/${id}`, { method: 'DELETE' }),

  coreModels: () => request<{ models: CoreModel[] }>("/api/core-models"),

  training: () =>
    request<{ items: TrainingRun[]; total: number; min_images: number }>("/api/training"),
  trainingReadiness: (kinds: string[] = ["sprite", "core"]) =>
    request<TrainingReadiness>(`/api/training/readiness?kinds=${kinds.join(",")}`),
  startTraining: (body: Record<string, unknown>) =>
    request<{
      run_id: string
      status: string
      dataset_size: number
      trigger: string
      kinds: string[]
      mixed_kinds: boolean
      note: string | null
      mode: "incremental" | "full"
      resuming: boolean
    }>(
      "/api/training",
      { method: "POST", body: JSON.stringify(body) },
    ),
  deleteRun: (id: string) =>
    request<unknown>(`/api/training/${id}`, { method: "DELETE" }),

  commands: () => request<CommandListing>("/api/commands"),
  /**
   * `confirm` is only consulted for a command that writes to the database.
   * Sent every time so there is one call shape; the server decides whether it
   * matters, which keeps the rule in one place rather than two.
   */
  runCommand: (name: string, confirm = false) =>
    request<{ task_id: string; name: string; writes: CommandWrites; status: string }>(
      `/api/commands/${name}`,
      { method: "POST", body: JSON.stringify({ confirm }) },
    ),
  commandStatus: (taskId: string) =>
    request<CommandStatus>(`/api/commands/${taskId}`),

  recentTasks: () => request<RecentTask[]>("/api/tasks/recent"),
  retryTask: (id: number) =>
    request<unknown>(`/api/task/${id}/retry`, { method: "POST" }),
  deleteTask: (id: number) =>
    request<unknown>(`/api/task/${id}`, { method: "DELETE" }),
  warm: (model: string) => {
    const fd = new FormData()
    fd.set("model", model)
    return request<unknown>("/api/warm", { method: "POST", body: fd })
  },
  editCapabilities: () => request<EditCapabilities>("/api/edit-capabilities"),
  edit: (source: string, instruction: string) => {
    const fd = new FormData()
    fd.set("source", source)
    fd.set("instruction", instruction)
    return request<{ task_id?: string; status?: string }>("/api/edit", {
      method: "POST",
      body: fd,
    })
  },
  crop: (source_id: number, x: number, y: number, w: number, h: number) =>
    request<{ status?: string; url?: string }>("/api/crop", {
      method: "POST",
      body: JSON.stringify({ source_id, x, y, w, h }),
    }),

  createTile: (body: Record<string, unknown>) =>
    request<{
      job_id: string
      tile: { w: number; h: number; ratio: number }
      projection: string
    }>("/api/tiles", { method: "POST", body: JSON.stringify(body) }),
  /**
   * Entities, newest first. Paged since the server stopped hard-capping at 24
   * rows; pass `q` to filter by prompt substring.
   */
  cores: (params: { q?: string; limit?: number; offset?: number } = {}) => {
    const qs = new URLSearchParams()
    if (params.q) qs.set('q', params.q)
    if (params.limit != null) qs.set('limit', String(params.limit))
    if (params.offset) qs.set('offset', String(params.offset))
    const s = qs.toString()
    return request<CoreList>(`/api/cores${s ? `?${s}` : ''}`)
  },
  createWorld: (body: {
    name: string
    worlds: number
    target_per_screen: number
    size: number
    theme?: string | null
    author: 'rules' | 'llm'
    overwrite?: boolean
    /** An overwrite IS a regeneration, so a hand-edited region needs this too. */
    discard_hand_edits?: boolean
  }) =>
    request<{
      name: string
      author: string
      report: WorldReport
      spec_url: string
      preview_url: string
      seed_with: string
      spec: unknown
    }>('/api/worlds', { method: 'POST', body: JSON.stringify(body) }),
  /**
   * Change one thing about a region and rebuild it.
   *
   * Fields not named are carried over, including the biome plan - so raising
   * the creature target does not re-roll which biomes the region is made of.
   * `reauthor` is the opt-in that does re-ask the LLM.
   *
   * A region whose spec came back from the World Map Editor refuses this with a
   * 409 unless `discard_hand_edits` is passed: a PATCH rebuilds from parameters,
   * which would throw the hand edits away.
   */
  editWorld: (
    name: string,
    edit: {
      worlds?: number
      target_per_screen?: number
      size?: number
      theme?: string | null
      reauthor?: boolean
      discard_hand_edits?: boolean
    },
  ) =>
    request<{
      name: string
      author: string
      params: Record<string, unknown>
      report: WorldReport
      changed: string[]
      spec: unknown
    }>(`/api/worlds/${name}`, { method: 'PATCH', body: JSON.stringify(edit) }),
  worlds: () => request<{ items: WorldListItem[]; total: number }>('/api/worlds'),
  worldReport: (name: string) => request<WorldReport>(`/api/worlds/${name}/report`),
  deleteWorld: (name: string) =>
    request<{ deleted: string[] }>(`/api/worlds/${name}`, { method: 'DELETE' }),
  createMap: (body: {
    name: string
    terrains: Terrain[]
    size: number
    prompt?: string | null
    painting_from?: string | null
    tile_w?: number
    style_profile?: string | null
    colors?: number
    seed?: number
    llm_name?: string | null
    // The region graph. `regions: 0` is a map of bare ground, which is a
    // perfectly good map; anything above it names places and routes roads
    // between them on the FINISHED terrain.
    regions?: number
    theme?: string | null
    region_llm?: boolean
    road_tile?: string | null
  }) => request<NewMap>('/api/maps', { method: 'POST', body: JSON.stringify(body) }),
  // Terrain colours read off a reference, with the share each would capture.
  // Guessing a colour by eye loses the terrain silently: a muted-blue sea
  // declared against a navy #2850c8 measured 2.4% water on a real reference.
  mapPalette: (referenceId: string, terrains: number) =>
    request<{
      asked_for: number
      terrains: { name: string; color: string; coverage: number; near_neutral: boolean }[]
      separation: number
      warnings: string[]
    }>(`/api/maps/palette/${referenceId}?terrains=${terrains}`),
  maps: () => request<{ items: MapSummary[]; total: number }>('/api/maps'),
  mapData: (jobId: string) =>
    request<Record<string, unknown>>(`/api/maps/${jobId}`),
  // Retry only the missing art. The terrain and every placement stay exactly
  // where they are - rebuilding the map to recover one prop would repaint
  // ground that was never wrong.
  resolveMap: (jobId: string) =>
    request<{ props_job: string; retrying: string[]; attempt: number }>(
      `/api/maps/${jobId}/resolve`, { method: 'POST' }),
  // --- models -----------------------------------------------------------
  // Declared vs on disk vs in use, plus how each one actually performs. The
  // statistics are not new instrumentation: every brain call already stored
  // its `usage` and `timings` in the generations ledger, this just reads them.
  modelsStatus: (days = 30) =>
    request<ModelsStatus>(`/api/models/status?days=${days}`),
  modelDownloads: (limit = 50) =>
    request<{ downloads: ModelDownload[] }>(`/api/models/downloads?limit=${limit}`),
  // Queues a fetch for the downloader container; it does NOT download here.
  // One writer per /models cache - see .ai/decisions/0014.
  queueModelDownload: (entry: string) =>
    request<{ id: string; entry: string; status: string; bytes_total: number | null }>(
      '/api/models/download',
      { method: 'POST', body: JSON.stringify({ entry }) }),
  // Removes the FILES. The manifest keeps declaring the model, so it stays
  // listed and can be fetched again with one click - "free the disk", never
  // "stop wanting this". Refused for a locally trained adapter and for the
  // model currently holding the card.
  deleteModel: (entry: string) =>
    request<{ id: string; entry: string; op: string; status: string }>(
      '/api/models/delete', { method: 'POST', body: JSON.stringify({ entry }) }),
  cancelModelDownload: (id: string) =>
    request<{ id: string; status: string }>(
      `/api/models/downloads/${id}/cancel`, { method: 'POST' }),

  actionCatalog: () => request<ActionCatalog>('/api/action-catalog'),
  computeInfo: () => request<Record<string, unknown>>('/api/compute-info'),

  gatewayStatus: () => request<GatewayStatus>('/api/model-gateway'),
  /** 409 = jobs pending and not forced; 400 = model unavailable. */
  gatewaySwitch: (model: string, force: boolean) =>
    request<GatewaySwitchResult>('/api/model-gateway/switch', {
      method: 'POST',
      body: JSON.stringify({ model, force }),
    }),

  generateCore: (prompt: string, llm_name: string) => {
    const fd = new FormData()
    fd.set('prompt', prompt)
    fd.set('llm_name', llm_name)
    return request<{ task_id?: string; status?: string }>('/api/generate_core', {
      method: 'POST',
      body: fd,
    })
  },
}

/** `/app/images/x.png` -> `/images/x.png`, matching the static mount. */
export function imageUrl(filePath: string | null): string {
  if (!filePath) return ''
  const name = filePath.split('/').pop()
  return name ? `/images/${name}` : ''
}

// ---------------------------------------------------------------------------
// Audio (music / ambience). Kept as its own object rather than inside `api`
// so the audio surface can be read in one place. See .ai/specs/audio/.
// ---------------------------------------------------------------------------

export interface AudioSlotSpec {
  type: 'int' | 'enum'
  default: number | string
  min?: number
  max?: number
  values?: string[]
}

export interface AudioStyle {
  value: string
  label: string
  kind: 'music' | 'ambience'
  default: boolean
  time_signature: string | null
  slots: Record<string, AudioSlotSpec>
}

export interface AudioRow {
  id: string
  kind: string
  name: string | null
  status: string
  served_from: string
  style: string | null
  prompt: string | null
  seed: number | null
  author: string | null
  duration_s: number | null
  sample_rate: number | null
  loop_start: number | null
  loop_end: number | null
  bars: number | null
  seam_rms_jump_db: number | null
  error: string | null
  duration_ms: number | null
  requested_by: string | null
  created_at: string | null
  finished_at: string | null
  /** The open /audio static URL of the OGG; the WAV master sits beside it. */
  url: string | null
  download_url: string | null
  /** sfx only: every variant's OGG URL, and how the cue was addressed. */
  variants?: string[] | null
  cue?: string | null
  entity?: string | null
  engine?: string | null
  engine_from?: string | null
}

/** One sfx cue from `GET /api/audio/styles?kind=sfx`. */
export interface SfxCue {
  value: string
  label: string
  default_engine: string
  /** Engines that have a recipe for this cue; others are refused (422). */
  engines: string[]
  duration_s: number
  entity_default: string
}

export interface SfxItemBody {
  cue: string
  entity?: string
  engine?: string
}

export interface AudioGenerateBody {
  kind: 'music' | 'ambience'
  name: string
  style?: string
  prompt?: string
  slots?: Record<string, string | number>
  seed?: number
  duration_s?: number
}

/**
 * The outcome of a generate call, NOT thrown: a 503 is a normal answer here.
 * `reason: building` means the track is still being made and has not been
 * cancelled - the tab polls the list until it lands. `busy` and `gpu_faulted`
 * carry a Retry-After and are shown, never auto-retried.
 */
export type AudioGenerateOutcome =
  | { ok: true; info: Record<string, unknown> }
  | {
      ok: false
      status: number
      reason: 'building' | 'busy' | 'gpu_faulted' | 'error'
      detail: string
      retry_after_s: number | null
    }

export interface AudioProposal {
  kind: string
  style: string
  slots: Record<string, string | number>
  /** Who chose: the brain (named), or the keyword rules and why. */
  author: string
  prompt: string
  adjusted: string[]
}

/** A brain in `/api/text/models` (decisions/0013). */
export interface Brain {
  id: string
  label: string
  default: boolean
  thinking: boolean
  available: boolean
}

export interface TextBody {
  prompt: string
  system?: string
  schema?: unknown
  temperature?: number
  max_tokens?: number
  model?: string
}

export interface TextAnswer {
  text: string
  json?: unknown
  model: string
  usage?: { prompt_tokens?: number; completion_tokens?: number }
  timings?: { load_s?: number; generate_s?: number; decode_tok_s?: number }
}

export const textApi = {
  models: () => request<{ data: Brain[] }>('/api/text/models'),
  /** Blocks until answered. Busy is a 503/409 straight away, never a queue. */
  complete: (body: TextBody) =>
    request<TextAnswer>('/api/text', { method: 'POST', body: JSON.stringify(body) }),
  /** The brain writes a step-1 entity prompt from a rough idea. Busy = 503/409. */
  entityPrompt: (idea: string, kind: EntityKind) =>
    request<{ prompt: string; model: string; kind: EntityKind }>('/api/entity-prompt', {
      method: 'POST',
      body: JSON.stringify({ idea, kind }),
    }),
  /** The brain writes a ground-tile material from a rough idea (CPU brain). */
  tilePrompt: (idea: string) =>
    request<{ prompt: string; model: string }>('/api/tile-prompt', {
      method: 'POST',
      body: JSON.stringify({ idea }),
    }),
}

export type EntityKind = 'auto' | 'character' | 'creature' | 'prop' | 'item'

export const audioApi = {
  styles: (kind?: string) =>
    request<AudioStyle[]>(`/api/audio/styles${kind ? `?kind=${kind}` : ''}`),

  /** A style for a map description, from the brain or the rules. No GPU. */
  propose: (context: string, kind: string) =>
    request<AudioProposal>('/api/audio/propose', {
      method: 'POST',
      body: JSON.stringify({ context, kind }),
    }),


  list: (params: { kind?: string; name?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') qs.set(k, String(v))
    })
    return request<{ items: AudioRow[]; count: number }>(`/api/audio?${qs}`)
  },

  /** Blocks until built, or until the server's budget runs out (a 503). The
   * base64 body is dropped: the tab plays the file from the static mount. */
  generate: (body: AudioGenerateBody) => postOutcome('/api/audio', body),

  cues: () => request<SfxCue[]>('/api/audio/styles?kind=sfx'),

  /** One cue, 1-5 variants. Same 503-is-an-answer contract as `generate`. */
  sfx: (body: SfxItemBody & { world?: string; variants: number; seed?: number }) =>
    postOutcome('/api/audio/sfx', body),

  /** Many cues in one model load; the response lists each cue's result. */
  sfxPack: (body: { items: SfxItemBody[]; world?: string; variants: number; seed?: number }) =>
    postOutcome('/api/audio/sfx-pack', body),
}

async function postOutcome(path: string, body: unknown): Promise<AudioGenerateOutcome> {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const res = await fetch(path, { method: 'POST', headers, body: JSON.stringify(body) })
  let json: any = null
  try {
    json = await res.json()
  } catch {
    /* non-JSON error page */
  }
  if (res.ok) return { ok: true, info: json?.info ?? json ?? {} }
  const d = json?.detail
  const obj = d && typeof d === 'object' && !Array.isArray(d) ? d : null
  const reason = obj?.reason
  return {
    ok: false,
    status: res.status,
    reason:
      reason === 'building' || reason === 'busy' || reason === 'gpu_faulted'
        ? reason
        : 'error',
    detail: obj?.detail ?? (typeof d === 'string' ? d : describeDetail(d)) ?? `${res.status}`,
    retry_after_s:
      obj?.retry_after_s ?? (Number(res.headers.get('retry-after')) || null),
  }
}
