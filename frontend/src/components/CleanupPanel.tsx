import { useState } from 'react'
import { api } from '../api'
import type { CleanupCategory, CleanupQuery, CleanupResult } from '../api'

const AGES: { days: number; label: string }[] = [
  { days: 1, label: '1 day' },
  { days: 3, label: '3 days' },
  { days: 7, label: '1 week' },
]

const CATS: { key: CleanupCategory; label: string; hint: string }[] = [
  { key: 'images', label: 'Images', hint: 'concepts, edits, API images' },
  {
    key: 'sprites',
    label: 'Sprites',
    hint: 'sheets, tiles, maps, effects, and their build folders',
  },
  { key: 'audio', label: 'Audio', hint: 'music, ambience, sfx' },
]

const PROTECTED_LABEL: Record<string, string> = {
  keep_list: 'pinned in cleanup-keep.txt',
  named: 'named (something2 cache)',
  referenced_by_newer_job: 'needed by a newer job',
  shared_files: 'files shared with something kept',
  outside_roots: 'outside images/ and audio/',
}

// `.row > *` gives every child a 180px basis, which stacked the age buttons
// vertically and spread the checkboxes across the card. Size these to content.
const AUTO = { flex: '0 0 auto' } as const

function gb(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`
  return `${Math.round(bytes / 1e3)} KB`
}

function sameQuery(a: CleanupQuery, b: CleanupQuery): boolean {
  return (
    a.older_than_days === b.older_than_days &&
    a.keep_named === b.keep_named &&
    a.categories.join() === b.categories.join()
  )
}

/**
 * Delete generated output older than 1 day / 3 days / 1 week.
 *
 * Preview first, always: the Delete button only appears for the exact settings
 * that were previewed, and shows the size it is about to remove. The server
 * recomputes the plan on delete rather than trusting this one, so the result
 * line reports what was really freed.
 *
 * Most of the space is sheet build folders (`_job_<id>/`, ~490 MB each), so
 * deleting a sheet here also ends its ability to be redrawn.
 */
export default function CleanupPanel({ onDone }: { onDone: () => void }) {
  const [days, setDays] = useState(7)
  const [cats, setCats] = useState<CleanupCategory[]>(['images', 'sprites', 'audio'])
  const [keepNamed, setKeepNamed] = useState(true)
  const [preview, setPreview] = useState<{ q: CleanupQuery; r: CleanupResult } | null>(null)
  const [done, setDone] = useState<CleanupResult | null>(null)
  const [busy, setBusy] = useState<'preview' | 'apply' | null>(null)
  const [error, setError] = useState<string | null>(null)

  const query: CleanupQuery = {
    older_than_days: days,
    categories: CATS.map((c) => c.key).filter((k) => cats.includes(k)),
    keep_named: keepNamed,
  }
  const current = preview && sameQuery(preview.q, query) ? preview.r : null

  function toggleCat(k: CleanupCategory) {
    setCats((prev) => (prev.includes(k) ? prev.filter((c) => c !== k) : [...prev, k]))
  }

  async function runPreview() {
    setBusy('preview')
    setError(null)
    setDone(null)
    try {
      setPreview({ q: query, r: await api.cleanupPreview(query) })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  async function runApply() {
    if (!current) return
    const ok = window.confirm(
      `Permanently delete ${current.rows} items (${gb(current.bytes)}) generated before ` +
        `${new Date(current.cutoff).toLocaleString()}?\n\n` +
        `Files are removed from disk and cannot be recovered. Deleted sheets can no ` +
        `longer be redrawn. something2 can still poll old job ids, but their images ` +
        `will be gone.`,
    )
    if (!ok) return
    setBusy('apply')
    setError(null)
    try {
      const r = await api.cleanupApply(query)
      setDone(r)
      setPreview(null)
      onDone()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const protectedRows = current
    ? Object.entries(current.protected).filter(([, n]) => n > 0)
    : []

  return (
    <details className="card" style={{ marginBottom: 16 }}>
      <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Free up space</summary>
      <p className="hint" style={{ marginTop: 10 }}>
        Delete everything generated before a cutoff. Preview shows what would go and how
        much space it frees; nothing is deleted until you confirm. Running jobs, references
        and the pinned evidence jobs are never touched.
      </p>

      {error && <div className="note err">{error}</div>}
      {done && (
        <div className={`note ${done.error_count ? 'warn' : 'ok'}`}>
          Freed {gb(done.freed_bytes ?? 0)} — {done.rows} items, {done.files} files,{' '}
          {done.dirs} build folders.
          {!!done.error_count && (
            <>
              {' '}
              {done.error_count} could not be removed:
              <br />
              {done.errors?.slice(0, 5).join('; ')}
            </>
          )}
        </div>
      )}

      <div className="row tight" style={{ alignItems: 'flex-end', marginBottom: 12 }}>
        <div style={{ flex: '0 0 auto' }}>
          <label>Older than</label>
          <div className="row tight" style={{ gap: 6 }}>
            {AGES.map((a) => (
              <button
                key={a.days}
                type="button"
                style={AUTO}
                className={`btn sm ${days === a.days ? '' : 'ghost'}`}
                aria-pressed={days === a.days}
                onClick={() => setDays(a.days)}
              >
                {a.label}
              </button>
            ))}
          </div>
        </div>
        <div style={{ flex: '1 1 260px' }}>
          <label>What</label>
          <div className="row tight" style={{ gap: 14 }}>
            {CATS.map((c) => (
              <label key={c.key} className="check" title={c.hint} style={AUTO}>
                <input
                  type="checkbox"
                  checked={cats.includes(c.key)}
                  onChange={() => toggleCat(c.key)}
                />
                {c.label}
              </label>
            ))}
          </div>
        </div>
      </div>

      <label className="check" style={{ marginBottom: 12 }}>
        <input
          type="checkbox"
          checked={keepNamed}
          onChange={(e) => setKeepNamed(e.target.checked)}
        />
        Keep named items something2 fetches by name (entities, tiles, maps, all audio) —
        deleting them makes it regenerate on the GPU next time
      </label>

      <div className="row tight" style={{ gap: 8 }}>
        <button
          className="btn ghost"
          style={AUTO}
          disabled={busy !== null || query.categories.length === 0}
          onClick={() => void runPreview()}
        >
          {busy === 'preview' ? 'Measuring… (up to ~30 s)' : 'Preview'}
        </button>
        {current && current.rows > 0 && (
          <button
            className="btn danger"
            style={AUTO}
            disabled={busy !== null}
            onClick={() => void runApply()}
          >
            {busy === 'apply'
              ? 'Deleting… (can take minutes)'
              : `Delete ${current.rows} items · ${gb(current.bytes)}`}
          </button>
        )}
      </div>

      {current && (
        <div style={{ marginTop: 14 }}>
          {current.rows === 0 ? (
            <div className="empty">Nothing matches — no space to free with these settings.</div>
          ) : (
            <table>
              <thead>
                <tr>
                  <th style={{ textAlign: 'left' }}>Category</th>
                  <th style={{ textAlign: 'right' }}>Items</th>
                  <th style={{ textAlign: 'right' }}>Files</th>
                  <th style={{ textAlign: 'right' }}>Build folders</th>
                  <th style={{ textAlign: 'right' }}>Size</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(current.per_category).map(([cat, v]) => (
                  <tr key={cat}>
                    <td>{CATS.find((c) => c.key === cat)?.label ?? cat}</td>
                    <td style={{ textAlign: 'right' }}>{v.rows}</td>
                    <td style={{ textAlign: 'right' }}>{v.files}</td>
                    <td style={{ textAlign: 'right' }}>{v.dirs}</td>
                    <td style={{ textAlign: 'right' }}>{gb(v.bytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {keepNamed && (current.named_kept.audio ?? 0) > 0 && cats.includes('audio') && (
            <p className="muted" style={{ fontSize: 12, marginTop: 8 }}>
              {current.named_kept.audio} old audio items are kept because they are named —
              untick "Keep named items" to include them.
            </p>
          )}
          {protectedRows.length > 0 && (
            <p className="muted" style={{ fontSize: 12, marginTop: 4 }}>
              Kept:{' '}
              {protectedRows
                .map(([k, n]) => `${n} ${PROTECTED_LABEL[k] ?? k}`)
                .join(' · ')}
            </p>
          )}
        </div>
      )}
    </details>
  )
}
