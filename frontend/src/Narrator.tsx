import { useEffect, useRef, useState } from 'react'

import { paragraphSpeech, sentenceAt } from './speechText'
import type { NarrationChunk } from './speechText'
import type { BackgroundMusic } from './backgroundMusic'

const paces = {
  gentle: { label: 'Gentle', rate: 0.82 },
  regular: { label: 'Regular', rate: 1 },
} as const

type Playback = 'idle' | 'reading' | 'paused'
export type ReadingPace = keyof typeof paces
export type ReadingPosition = { paragraph: number; sentence: number | null }

type NarratorProps = {
  title: string
  paragraphs: string[]
  pace: ReadingPace
  onPaceChange: (pace: ReadingPace) => void
  onPositionChange: (position: ReadingPosition | null) => void
  music: BackgroundMusic
}

const speechError = "Read aloud couldn't start or continue. Try again or use another browser."

function cancelSpeech(speech: SpeechSynthesis): boolean {
  try {
    speech.cancel()
    // Some browsers keep the global queue paused even when it becomes empty.
    if (speech.paused) speech.resume()
    return true
  } catch {
    return false
  }
}

function supportsNarration() {
  return Boolean(window.speechSynthesis && typeof window.SpeechSynthesisUtterance === 'function')
}

export function MusicControls({ music }: { music: BackgroundMusic }) {
  if (!supportsNarration()) return null

  return (
    <div className="music-control">
      <button type="button" className="secondary"
        aria-label={music.muted ? 'Unmute background music' : 'Mute background music'}
        onClick={music.toggle}>
        <span aria-hidden="true">{music.muted ? '\u{1F507}' : '\u{1F3B5}'}</span>
      </button>
      <input type="range" min="0" max="100" value={music.volume}
        aria-label="Background music volume" aria-valuetext={music.volume + '%'}
        onChange={event => music.changeVolume(event.currentTarget.valueAsNumber)} />
    </div>
  )
}

export function Narrator({ title, paragraphs, pace, onPaceChange, onPositionChange, music }: NarratorProps) {
  const speech = window.speechSynthesis
  const supported = supportsNarration()
  const [playback, setPlayback] = useState<Playback>('idle')
  const [error, setError] = useState('')
  const [spokenPace, setSpokenPace] = useState<ReadingPace | null>(null)
  const selectedPace = useRef(pace)
  const active = useRef<SpeechSynthesisUtterance | null>(null)
  const speechTimer = useRef<number | undefined>(undefined)
  const paragraphActive = useRef(false)
  const paused = useRef(false)
  const { setParagraphAudible } = music

  function setParagraphActivity(activeParagraph: boolean) {
    paragraphActive.current = activeParagraph
    setParagraphAudible(activeParagraph && !paused.current)
  }

  useEffect(() => () => {
    setParagraphAudible(false)
    window.clearTimeout(speechTimer.current)
    if (active.current) {
      active.current = null
      cancelSpeech(speech)
    }
  }, [speech, setParagraphAudible])

  function resetPlayback() {
    active.current = null
    paused.current = false
    setParagraphActivity(false)
    window.clearTimeout(speechTimer.current)
    setPlayback('idle')
    onPositionChange(null)
  }

  function failPlayback() {
    resetPlayback()
    cancelSpeech(speech)
    setError(speechError)
  }

  function watchSpeech(utterance: SpeechSynthesisUtterance, timeout: number) {
    window.clearTimeout(speechTimer.current)
    speechTimer.current = window.setTimeout(() => {
      if (active.current === utterance) failPlayback()
    }, timeout)
  }

  function choosePace(value: ReadingPace) {
    // Playback callbacks keep running after this render, so read the latest choice from the ref.
    selectedPace.current = value
    onPaceChange(value)
  }

  function start() {
    if (active.current) return
    setError('')
    setSpokenPace(null)
    paused.current = false
    setParagraphActivity(false)

    const chunks: NarrationChunk[] = [
      { text: title, start: 0, paragraph: null, sentences: [] },
      ...paragraphs.flatMap((text, paragraph) => {
        const { sentences, chunks } = paragraphSpeech(text)
        return chunks.map(chunk => ({ ...chunk, paragraph, sentences }))
      }),
    ]

    function speakChunk(index: number) {
      if (index >= chunks.length) {
        resetPlayback()
        return
      }

      try {
        const chunk = chunks[index]
        const utterance = new SpeechSynthesisUtterance(chunk.text)
        const chunkPace = selectedPace.current
        utterance.rate = paces[chunkPace].rate
        const first = sentenceAt(chunk.sentences, chunk.start)
        const last = sentenceAt(chunk.sentences, chunk.start + chunk.text.length - 1)
        let sentence = first >= 0 && first === last ? first : null
        utterance.onstart = () => {
          if (active.current === utterance) {
            watchSpeech(utterance, 60_000)
            setSpokenPace(chunkPace)
            setParagraphActivity(chunk.paragraph !== null)
            onPositionChange(chunk.paragraph === null ? null : { paragraph: chunk.paragraph, sentence })
          }
        }
        utterance.onboundary = ({ charIndex }) => {
          if (active.current !== utterance || chunk.paragraph === null) return
          // Some voices never report a position beyond zero. Keep paragraph highlighting for those.
          if (!Number.isInteger(charIndex) || charIndex <= 0 || charIndex >= chunk.text.length) return
          const next = sentenceAt(chunk.sentences, chunk.start + charIndex)
          if (next >= 0 && next !== sentence) {
            sentence = next
            onPositionChange({ paragraph: chunk.paragraph, sentence })
          }
        }
        utterance.onend = () => {
          if (active.current !== utterance) return
          if (chunks[index + 1]?.paragraph !== chunk.paragraph) setParagraphActivity(false)
          speakChunk(index + 1)
        }
        utterance.onerror = () => {
          if (active.current === utterance) failPlayback()
        }
        active.current = utterance
        watchSpeech(utterance, 10_000)
        speech.speak(utterance)
      } catch {
        failPlayback()
      }
    }

    setPlayback('reading')
    speakChunk(0)
    if (active.current) music.prepare()
  }

  function pauseOrResume() {
    const utterance = active.current
    if (!utterance) return
    try {
      if (playback === 'paused') {
        paused.current = false
        speech.resume()
        if (active.current === utterance) {
          watchSpeech(utterance, 60_000)
          setPlayback('reading')
          setParagraphAudible(paragraphActive.current)
          music.prepare()
        }
      } else {
        paused.current = true
        setParagraphAudible(false)
        speech.pause()
        if (active.current === utterance) {
          window.clearTimeout(speechTimer.current)
          setPlayback('paused')
        }
      }
    } catch {
      failPlayback()
    }
  }

  function stop() {
    resetPlayback()
    if (!cancelSpeech(speech)) {
      setError("The browser couldn't stop narration. Reload the page if it keeps playing.")
    }
  }

  return (
    <div className="narrator">
      {!supported ? <p>Read aloud isn’t available in this browser.</p> : (
        <div className="narrator-settings">
          <div className="narrator-controls">
            {playback === 'idle' ? (
              <button className="secondary" type="button" onClick={start}>▶ Read aloud</button>
            ) : (
              <>
                <button className="secondary" type="button" onClick={pauseOrResume}>
                  {playback === 'paused' ? 'Resume' : 'Pause'}
                </button>
                <button className="secondary" type="button" onClick={stop}>Stop</button>
              </>
            )}
          </div>
          <fieldset className="reading-pace">
            <legend>Reading pace</legend>
            <div className="pace-options">
              {(['gentle', 'regular'] as const).map(value => (
                <label key={value}>
                  <input type="radio" name="reading-pace" checked={pace === value} onChange={() => choosePace(value)} />
                  {paces[value].label}
                </label>
              ))}
            </div>
          </fieldset>
        </div>
      )}
      {(playback === 'reading' || playback === 'paused') && spokenPace !== null && pace !== spokenPace && (
        <p className="pace-notice" role="status">Pace changes at the next break.</p>
      )}
      {music.unavailable && <p className="pace-notice" role="status">Background music could not play.</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  )
}
