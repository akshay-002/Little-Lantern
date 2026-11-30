import { useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { apiRequest, isReviewerResult, isStoryResult } from './api'
import type { Result, ReviewerResult, Story } from './api'
import { ErrorBoundary } from './ErrorBoundary'
import { EditorNotes, paragraphId } from './ReviewerDetails'
import { MusicControls, Narrator } from './Narrator'
import type { ReadingPace, ReadingPosition } from './Narrator'
import { sentenceSpans } from './speechText'
import { useBackgroundMusic } from './backgroundMusic'
import type { BackgroundMusic } from './backgroundMusic'
import './style.css'

type Adventure = 'cozy' | 'mystery' | 'personalized'
const adventureLabels: Record<Adventure, string> = {
  cozy: 'Cozy adventure',
  mystery: 'Mystery with clues',
  personalized: 'Personalized story',
}
const animalAvatars = [
  { value: 'fox', label: 'Fox', emoji: '\u{1F98A}' },
  { value: 'rabbit', label: 'Rabbit', emoji: '\u{1F430}' },
  { value: 'owl', label: 'Owl', emoji: '\u{1F989}' },
  { value: 'bear', label: 'Bear', emoji: '\u{1F43B}' },
  { value: 'cat', label: 'Cat', emoji: '\u{1F431}' },
  { value: 'turtle', label: 'Turtle', emoji: '\u{1F422}' },
] as const
type Animal = typeof animalAvatars[number]['value']
const cozyStarters = ['A dragon who lost its yawn', 'A rabbit with a pocket full of stars']
const mysteryCards = [
  { id: 'search', title: 'Find something lost', description: 'Something is missing. Follow the clues to find it.' },
  { id: 'explanation', title: 'Why did that happen?', description: 'Something surprising happened. Can you work out why?' },
  { id: 'identification', title: 'Who was here?', description: 'Someone left a clue behind. Can you find out who?' },
] as const
type MysteryCard = typeof mysteryCards[number]
type MysteryDraw = { position: number; card: MysteryCard }

function errorText(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
}

function PromptLengths() {
  return (
    <details className="prompt-lengths">
      <summary>Prompt lengths</summary>
      <p>Each Claude call includes a shared 492-word bedtime rubric. These totals include the role's instructions.</p>
      <dl>
        <div><dt>Cozy first draft</dt><dd>595 words</dd></div>
        <div><dt>Personalized first draft</dt><dd>842 words</dd></div>
        <div><dt>Mystery card ending</dt><dd>591-595 words</dd></div>
        <div><dt>Cozy edit planner</dt><dd>680 words</dd></div>
        <div><dt>Cozy and Personalized story review</dt><dd>1,092 words</dd></div>
        <div><dt>Mystery editor</dt><dd>1,189-1,225 words</dd></div>
        <div><dt>Final age-suitability check</dt><dd>687 words</dd></div>
      </dl>
      <p>Counts cover instructions. Story text and schemas are sent separately. See Claude token usage after a live run.</p>
    </details>
  )
}

function ReviewerView({ result, open, onToggle }: {
  result: Result
  open: boolean
  onToggle: () => void
}) {
  const [details, setDetails] = useState<ReviewerResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function loadDetails() {
    if (busy || details) return
    setBusy(true)
    setError('')
    try {
      const notes = await apiRequest('/stories/' + result.id + '/review', isReviewerResult)
      setDetails(notes)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (open) void loadDetails()
  }, [open])

  return (
    <footer className="reviewer">
      <button type="button" className="secondary" aria-expanded={open} aria-controls="reviewer-panel" onClick={onToggle}>
        {open ? 'Close reviewer view' : 'Reviewer view'}
      </button>
      {open && (
        <section id="reviewer-panel" className="reviewer-panel" aria-label="Reviewer view" aria-busy={busy}>
          <PromptLengths />
          {busy && <p role="status">Loading editor notes…</p>}
          {details && <EditorNotes details={details} story={result.story} />}
          {error && (
            <>
              <p className="error" role="alert">{error}</p>
              <button className="secondary" type="button" onClick={loadDetails}>Try again</button>
            </>
          )}
        </section>
      )}
    </footer>
  )
}

function StoryText({ story, pace, onPaceChange, music }: {
  story: Story
  pace: ReadingPace
  onPaceChange: (pace: ReadingPace) => void
  music: BackgroundMusic
}) {
  const [position, setPosition] = useState<ReadingPosition | null>(null)
  const sentences = useMemo(() => story.paragraphs.map(sentenceSpans), [story.paragraphs])
  return (
    <>
      <ErrorBoundary fallback={<p role="alert">Read aloud is unavailable. You can still read the story below.</p>}>
        <Narrator title={story.title} paragraphs={story.paragraphs} pace={pace}
          onPaceChange={onPaceChange} onPositionChange={setPosition} music={music} />
      </ErrorBoundary>
      <div className="prose">
        {sentences.map((paragraph, index) => {
          const reading = position?.paragraph === index ? position : null
          return (
            <p key={index} id={paragraphId(index + 1)} tabIndex={-1} aria-current={reading?.sentence === null ? 'true' : undefined}>
              {paragraph.map((sentence, sentenceIndex) => (
                <span key={sentence.start} aria-current={reading?.sentence === sentenceIndex ? 'true' : undefined}>
                  {sentence.text}
                </span>
              ))}
            </p>
          )
        })}
      </div>
    </>
  )
}

function PersonalStoryFields({ name, onNameChange, animal, onAnimalChange }: {
  name: string
  onNameChange: (value: string) => void
  animal: Animal | null
  onAnimalChange: (value: Animal) => void
}) {
  const invalidName = !!name.trim() && !validStoryName(name)
  return (
    <div className="personal-story-fields">
      <label htmlFor="character-name">What’s your name?</label>
      <input id="character-name" value={name} onChange={e => onNameChange(e.target.value)}
        maxLength={40} placeholder="Akshay" autoComplete="off"
        aria-invalid={invalidName || undefined} aria-describedby={invalidName ? 'name-help' : undefined} />
      {invalidName && <p id="name-help" className="error">Use a first name or nickname with letters.</p>}
      <fieldset className="avatars">
        <legend>Which animal will you be?</legend>
        <div className="avatar-options">
          {animalAvatars.map(({ value, label, emoji }) => (
            <label key={value} className="avatar-option">
              <input type="radio" name="animal" value={value} checked={animal === value}
                onChange={() => onAnimalChange(value)} />
              <span className="avatar-tile"><span className="avatar-emoji" aria-hidden="true">{emoji}</span>{label}</span>
            </label>
          ))}
        </div>
      </fieldset>
    </div>
  )
}

function validStoryName(value: string) {
  const name = value.trim()
  return /\p{L}/u.test(name) && /^[\p{L}\p{M} .'\u2019-]+$/u.test(name)
}

function App() {
  const [adventure, setAdventure] = useState<Adventure | null>(null)
  const [idea, setIdea] = useState('')
  const [mysteryDraw, setMysteryDraw] = useState<MysteryDraw | null>(null)
  const [characterName, setCharacterName] = useState('')
  const [animal, setAnimal] = useState<Animal | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [reviewerOpen, setReviewerOpen] = useState(false)
  const [pace, setPace] = useState<ReadingPace>('gentle')
  const music = useBackgroundMusic()
  const [change, setChange] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const title = useRef<HTMLHeadingElement>(null)
  const waitingTitle = useRef<HTMLHeadingElement>(null)
  const coverError = useRef<HTMLParagraphElement>(null)
  const avatar = animalAvatars.find(option => option.value === animal)
  const personalized = adventure === 'personalized'
  const openingMystery = adventure === 'mystery' && busy && !result
  const canOpenStory = personalized ? validStoryName(characterName) && !!avatar
    : adventure === 'mystery' ? !!mysteryDraw
    : adventure === 'cozy' && !!idea.trim()

  useEffect(() => {
    if (result) title.current?.focus()
  }, [result])

  useEffect(() => {
    if (openingMystery) waitingTitle.current?.focus()
    else if (error && !result) coverError.current?.focus()
  }, [openingMystery, error, result])

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (busy || (result ? !change.trim() : !canOpenStory)) return
    setBusy(true)
    setError('')
    try {
      const updated = result
        ? await apiRequest('/stories/' + result.id + '/changes', isStoryResult, { change })
        : await apiRequest('/stories', isStoryResult, personalized
          ? { adventure, character: { name: characterName.trim(), animal } }
          : adventure === 'mystery' ? { adventure, mystery_choice: mysteryDraw?.card.id } : { adventure, idea })
      setResult(updated)
      setChange('')
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  function flipMysteryCard(position: number) {
    if (busy || mysteryDraw) return
    const card = mysteryCards[Math.floor(Math.random() * mysteryCards.length)]
    setMysteryDraw({ position, card })
    setError('')
  }

  function startOver() {
    setResult(null)
    setReviewerOpen(false)
    setAdventure(null)
    setIdea('')
    setMysteryDraw(null)
    setCharacterName('')
    setAnimal(null)
    setChange('')
    setError('')
  }

  return (
    <>
      <header className="top">
        <a className="brand" href="/" aria-label="Little Lantern home">
          <span aria-hidden="true">✦</span> Little Lantern
        </a>
      </header>
      <main>
        {result ? (
          <article className="reading">
            <header className="story-header">
              <div className="story-identity">
                <p className="mode">{adventure ? adventureLabels[adventure] : 'Cozy adventure'}</p>
                {personalized && avatar && (
                  <p className="story-character"><span aria-hidden="true">{avatar.emoji}</span> {characterName.trim()} the {avatar.label.toLowerCase()}</p>
                )}
              </div>
              <MusicControls music={music} />
            </header>
            <h1 ref={title} tabIndex={-1}>{result.story.title}</h1>
            <StoryText key={result.id} story={result.story} pace={pace} onPaceChange={setPace} music={music} />
            <span className="end" aria-hidden="true">✦</span>
            <form onSubmit={submit} className="change">
              <label htmlFor="change">Change one thing</label>
              <p id="change-help" className="pace-notice">You can change one thing in the story’s big moment. What could your hero say, try, or discover?</p>
              <div className="change-row">
                <input id="change" aria-describedby="change-help" value={change} onChange={e => setChange(e.target.value)} placeholder="Can Bob find the last clue?" maxLength={300} disabled={busy} />
                <button className="primary" disabled={busy || !change.trim()}>Update story</button>
              </div>
              {busy && <p role="status">{adventure === 'mystery'
                ? 'The editor is checking your change and how the clues fit together…'
                : 'Writing and checking your change…'}</p>}
              {error && <p className="error" role="alert">{error}</p>}
            </form>
            <button className="secondary restart" type="button" onClick={startOver} disabled={busy}>Start another story</button>
          </article>
        ) : openingMystery ? (
          <section className="reading mystery-opening" aria-labelledby="mystery-opening-title">
            <span className="mystery-opening-star" aria-hidden="true">{"\u2726"}</span>
            <h1 id="mystery-opening-title" ref={waitingTitle} tabIndex={-1}>Your mystery is taking shape</h1>
            <p role="status">We&#8217;re writing your story and making sure the clues fit together.</p>
          </section>
        ) : (
          <section className="cover">
            <div className="night" aria-hidden="true"><div className="moon" /><div className="hills" /><div className="glimmer">✦</div></div>
            <div className="cover-content">
              <h1>What shall we<br />dream up tonight?</h1>
              <form onSubmit={submit}>
                <fieldset disabled={busy}>
                  <legend>Choose your adventure</legend>
                  <div className="adventures">
                    <button type="button" className="choice" aria-pressed={adventure === 'cozy'} onClick={() => setAdventure('cozy')}><span aria-hidden="true">☾</span><strong>Cozy adventure</strong><small>A little wonder and a warm ending</small></button>
                    <button type="button" className="choice" aria-pressed={adventure === 'mystery'} onClick={() => setAdventure('mystery')}><span aria-hidden="true">✧</span><strong>Mystery with clues</strong><small>A gentle puzzle to solve together</small></button>
                    <button type="button" className="choice" aria-pressed={personalized} onClick={() => setAdventure('personalized')}>
                      <span aria-hidden="true">{String.fromCodePoint(0x2728)}</span><strong>Personalized story</strong><small>Be the hero of your own animal adventure</small>
                    </button>
                  </div>
                  {personalized ? (
                    <PersonalStoryFields name={characterName} onNameChange={setCharacterName}
                      animal={animal} onAnimalChange={setAnimal} />
                  ) : adventure === 'mystery' ? (
                    <div id="mystery-choices" role="group" aria-labelledby="mystery-label">
                      <p id="mystery-label" className="mystery-label">Flip a mystery card</p>
                      <div className="mystery-cards">
                        {mysteryCards.map((_, position) => {
                          const revealed = mysteryDraw?.position === position ? mysteryDraw.card : null
                          return (
                            <button key={position} type="button"
                              className={'choice mystery-card' + (revealed ? ' mystery-card-revealed' : '')}
                              aria-label={revealed ? undefined : 'Flip mystery card ' + (position + 1)}
                              aria-disabled={mysteryDraw !== null}
                              onClick={() => flipMysteryCard(position)}>
                              {revealed ? (
                                <span className="mystery-face">
                                  <strong>{revealed.title}</strong><small>{revealed.description}</small>
                                </span>
                              ) : (
                                <span className="mystery-back"><span aria-hidden="true">{"\u2726"}</span><strong>Flip me</strong></span>
                              )}
                            </button>
                          )
                        })}
                      </div>
                      <span className="mystery-announcement" role="status">
                        {mysteryDraw && mysteryDraw.card.title + ' ' + mysteryDraw.card.description}
                      </span>
                    </div>
                  ) : adventure === 'cozy' && (
                    <>
                      <label htmlFor="idea">What should be in your story?</label>
                      <textarea id="idea" rows={2} value={idea} onChange={e => setIdea(e.target.value)} maxLength={500} placeholder="A cat, a tiny train, and a very peculiar ticket…" />
                      <div className="chips">{cozyStarters.map(starter => <button key={starter} type="button" onClick={() => setIdea(starter)}>{starter}</button>)}</div>
                    </>
                  )}
                </fieldset>
                <button className="primary open" disabled={busy || !canOpenStory}>Open my story</button>
                {busy && <p role="status">Writing and checking your story{"\u2026"}</p>}
                {error && <p ref={coverError} tabIndex={-1} className="error" role="alert">{error}</p>}
              </form>
            </div>
          </section>
        )}
        {result && (
          <ErrorBoundary key={result.id}
            fallback={<p className="reviewer" role="alert">Editor notes could not be displayed.</p>}>
            <ReviewerView result={result}
              open={reviewerOpen} onToggle={() => setReviewerOpen(open => !open)} />
          </ErrorBoundary>
        )}
      </main>
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <ErrorBoundary fallback={
    <main className="reading" role="alert">
      <h1>Little Lantern couldn't open</h1>
      <a href="/">Reload Little Lantern</a>
    </main>
  }>
    <App />
  </ErrorBoundary>,
)
