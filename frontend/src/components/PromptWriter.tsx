import { useState } from 'react'

export interface PromptWriterProps {
  /** Unique per tab, so the label/input ids do not collide. */
  id: string
  placeholder: string
  /** Optional "Kind" select: [value, label] pairs. */
  kinds?: readonly (readonly [string, string])[]
  /** Calls the server's prompt writer (CPU brain) and returns the prompt. */
  write: (idea: string, kind: string) => Promise<{ prompt: string; model: string }>
  onPrompt: (prompt: string) => void
}

/**
 * "An idea in, a full prompt out" - shared by the Entity and Tiles tabs.
 *
 * The server runs this on the CPU brain (brain_cpu.py), so it answers while a
 * GPU job holds the card. An empty idea asks for a random one.
 */
export default function PromptWriter({ id, placeholder, kinds, write, onPrompt }: PromptWriterProps) {
  const [idea, setIdea] = useState('')
  const [kind, setKind] = useState(kinds?.[0]?.[0] ?? '')
  const [writing, setWriting] = useState(false)
  const [status, setStatus] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function run() {
    setWriting(true)
    setError(null)
    setStatus('Writing on the CPU (does not wait for the GPU) - ~5-30 s, longer on the first call.')
    try {
      const r = await write(idea.trim(), kind)
      onPrompt(r.prompt)
      setStatus(`Prompt written by ${r.model}. Edit it if you like, then generate.`)
    } catch (e) {
      setStatus(null)
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setWriting(false)
    }
  }

  return (
    <>
      {error && <div className="note err">{error}</div>}
      {status && <div className="note info">{status}</div>}
      <div className="row tight">
        <div style={{ flex: '3 1 260px' }}>
          <label htmlFor={`${id}-idea`}>Idea (the LLM writes the prompt; empty = random)</label>
          <input
            id={`${id}-idea`}
            type="text"
            value={idea}
            onChange={(e) => setIdea(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !writing) void run()
            }}
            placeholder={placeholder}
          />
        </div>
        {kinds && (
          <div style={{ flex: '1 1 140px' }}>
            <label htmlFor={`${id}-kind`}>Kind</label>
            <select id={`${id}-kind`} value={kind} onChange={(e) => setKind(e.target.value)}>
              {kinds.map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </div>
        )}
        <div style={{ flex: '0 0 auto', alignSelf: 'flex-end' }}>
          <button
            className="btn ghost"
            disabled={writing}
            onClick={() => void run()}
            title={idea.trim() ? undefined : 'No idea given: the LLM invents a random one'}
          >
            {writing ? 'Writing…' : idea.trim() ? '✨ Generate prompt' : '🎲 Random prompt'}
          </button>
        </div>
      </div>
      <div className="spacer" />
    </>
  )
}
