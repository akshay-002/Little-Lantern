import { useState } from 'react'
import type { Review, ReviewerResult, Story, StoryQuote, TokenUsage, VerifiedClue, Workflow } from './api'

export function paragraphId(number: number) {
  return 'story-paragraph-' + number
}

type Row = { before: number | null; after: number | null }

function alignParagraphs(before: string[], after: string[]): Row[] {
  // Keep identical passages aligned when an earlier paragraph was added or removed.
  const lengths = Array.from({ length: before.length + 1 }, () => Array<number>(after.length + 1).fill(0))
  for (let i = before.length - 1; i >= 0; i--) {
    for (let j = after.length - 1; j >= 0; j--) {
      lengths[i][j] = before[i] === after[j]
        ? 1 + lengths[i + 1][j + 1]
        : Math.max(lengths[i + 1][j], lengths[i][j + 1])
    }
  }
  const rows: Row[] = []
  let i = 0
  let j = 0
  let beforeStart = 0
  let afterStart = 0
  function flush() {
    for (let offset = 0; offset < Math.max(i - beforeStart, j - afterStart); offset++) {
      rows.push({
        before: beforeStart + offset < i ? beforeStart + offset : null,
        after: afterStart + offset < j ? afterStart + offset : null,
      })
    }
  }
  while (i < before.length && j < after.length) {
    if (before[i] === after[j]) {
      flush()
      rows.push({ before: i++, after: j++ })
      beforeStart = i
      afterStart = j
    } else if (lengths[i + 1][j] >= lengths[i][j + 1]) {
      i++
    } else {
      j++
    }
  }
  i = before.length
  j = after.length
  flush()
  return rows
}

function Passage({ text, evidence }: { text: string; evidence?: string | null }) {
  const start = evidence ? text.indexOf(evidence) : -1
  return <blockquote>{evidence && start >= 0 ? <>
    {text.slice(0, start)}<mark>{evidence}</mark>{text.slice(start + evidence.length)}
  </> : text}</blockquote>
}

function Comparison({ before, story, label, evidence }: {
  before: Story; story: Story; label: string; evidence?: string | null
}) {
  const changed = alignParagraphs(before.paragraphs, story.paragraphs).filter(row =>
    row.before === null || row.after === null || before.paragraphs[row.before] !== story.paragraphs[row.after])
  const titleChanged = before.title !== story.title
  const added = changed.filter(row => row.before === null).length
  const removed = changed.filter(row => row.after === null).length
  let summary = 'All ' + story.paragraphs.length + ' paragraphs stayed the same.'
  if (changed.length) {
    summary = added || removed
      ? [
          changed.length - added - removed && (changed.length - added - removed) + ' changed',
          added && added + ' added',
          removed && removed + ' removed',
        ].filter(Boolean).join(', ') + '.'
      : changed.length + ' of ' + story.paragraphs.length + ' paragraphs changed.'
  }
  return (
    <section className="review-comparison">
      <h3>{label}</h3>
      <p>{titleChanged && 'Title updated. '}{summary}</p>
      {titleChanged && <div className="comparison">
        <figure><figcaption>Before</figcaption><Passage text={before.title} /></figure>
        <figure><figcaption>Approved title</figcaption><Passage text={story.title} /></figure>
      </div>}
      {changed.map(({ before: left, after: right }) => (
        <div className="comparison" key={left + ':' + right}>
          <figure>
            <figcaption>{left === null ? 'New paragraph' : 'Before - Paragraph ' + (left + 1)}</figcaption>
            {left !== null && <Passage text={before.paragraphs[left]} evidence={evidence} />}
          </figure>
          <figure>
            <figcaption>{right === null ? 'Paragraph removed' : <a href={'#' + paragraphId(right + 1)}>Approved paragraph {right + 1}</a>}</figcaption>
            {right !== null && <Passage text={story.paragraphs[right]} />}
          </figure>
        </div>
      ))}
    </section>
  )
}

const stepLabels: Record<Workflow['steps'][number]['action'], string> = {
  orchestrate: 'Plan Cozy story', assign_repair: 'Assign Cozy repair',
  draft: 'Draft', apply_change: 'Apply reader edit', review: 'First review', revise: 'Revise',
  enrich: 'Try enrichment', final_check: 'Final check', keep_draft: 'Return to first draft',
  safety_check: 'Age-suitability check',
}
const decisions = { approve: 'Approved', revise: 'Revision requested', enrich: 'Enrichment suggested' } as const

function WorkflowDetails({ workflow, draft, firstReview }: {
  workflow: Workflow; draft: Story; firstReview?: Review
}) {
  const [openStage, setOpenStage] = useState<'draft' | 'review' | null>(null)
  const evidence = firstReview?.evidence
  const elapsed = (workflow.elapsed_ms / 1000).toLocaleString(undefined, { maximumFractionDigits: 1 })
  return (
    <section>
      <h3>Workflow</h3>
      <ol className="review-workflow">
        {workflow.steps.map(({ action, decision }, i) => {
          const stage = !workflow.reviewer_redacted && (action === 'draft' || action === 'apply_change') ? 'draft'
            : !workflow.reviewer_redacted && action === 'review' && firstReview ? 'review' : null
          return (
            <li key={i}>
              {stage ? <button type="button" aria-expanded={openStage === stage}
                aria-controls="review-workflow-detail"
                onClick={() => setOpenStage(openStage === stage ? null : stage)}>
                {stage === 'draft' ? (action === 'apply_change' ? 'Read proposed edit' : 'Read draft') : 'Read first review'}
              </button> : <strong>{stepLabels[action]}</strong>}
              {decision && <span>{decisions[decision]}</span>}
            </li>
          )
        })}
      </ol>
      <div id="review-workflow-detail" className="review-stage-detail" hidden={!openStage}>
        {openStage === 'draft' && <>
          <h4>{draft.title}</h4>
          {draft.paragraphs.map((paragraph, i) => <p key={i}>{paragraph}</p>)}
        </>}
        {openStage === 'review' && firstReview && <>
          <h4>First review</h4>
          <p><strong>{decisions[firstReview.decision]}</strong></p>
          <p>{firstReview.feedback}</p>
          {evidence && draft.paragraphs.some(p => p.includes(evidence)) && <Passage text={evidence} />}
          {firstReview.preserve && <p><strong>What the editor wanted to keep:</strong> {firstReview.preserve}</p>}
        </>}
      </div>
      <p>Server time {elapsed} seconds</p>
    </section>
  )
}

const specialistLabels: Record<NonNullable<Workflow['specialist']>, string> = {
  relationships: 'Relationships', growth: 'Growth', discovery: 'Discovery',
  search: 'Search', explanation: 'Explanation', identification: 'Identification',
  hero: 'Hero storyteller',
}

function WriterAssignment({ workflow }: { workflow: Workflow }) {
  const { specialist, previous_specialist: previous, cozy_plan: plan } = workflow
  if (!specialist) return null
  return <section>
    <h3>Writer assignment</h3>
    <p>{previous && previous !== specialist ? specialistLabels[previous] + ' → ' : ''}<strong>{specialistLabels[specialist]}</strong></p>
    {plan && <>
      <p>{plan.reason}</p>
      <p><strong>Writing brief</strong> {plan.brief}</p>
      {plan.target_paragraphs.length > 0 &&
        <p><strong>Edit paragraphs</strong> {plan.target_paragraphs.join(', ')}</p>}
    </>}
  </section>
}

function EditorialRepairs({ repairs }: { repairs: NonNullable<Workflow['repairs']> }) {
  return <details>
    <summary>Reviewer repair instructions</summary>
    <ol>
      {repairs.map((repair, index) => <li key={index}>
        {repair.paragraph && <strong>Paragraph {repair.paragraph}</strong>}
        <p>{repair.instruction}</p>
        {repair.evidence && <Passage text={repair.evidence} />}
        <p><strong>Preserve</strong> {repair.preserve}</p>
      </li>)}
    </ol>
  </details>
}

function QuoteLink({ quote, label }: { quote: StoryQuote; label: string }) {
  return <figure>
    <figcaption><a href={'#' + paragraphId(quote.paragraph)}>{label} - Paragraph {quote.paragraph}</a></figcaption>
    <Passage text={quote.text} />
  </figure>
}

function MysteryClues({ clues }: { clues: VerifiedClue[] }) {
  return <section>
    <h3>Mystery clues</h3>
    {clues.map(({ clue, setup, payoff }, i) => <div key={i}>
      <h4>{clue}</h4>
      <div className="comparison"><QuoteLink label="Clue" quote={setup} /><QuoteLink label="Payoff" quote={payoff} /></div>
    </div>)}
  </section>
}

function UsageDetails({ usage }: { usage: TokenUsage }) {
  const rows = [
    ['Claude responses', usage.responses],
    ['Uncached input tokens', usage.input_tokens],
    ['Output tokens', usage.output_tokens],
    ['Cache write tokens', usage.cache_creation_input_tokens],
    ['Cache read tokens', usage.cache_read_input_tokens],
  ] as const
  return <details>
    <summary>Claude token usage</summary>
    <dl className="token-usage">
      {rows.map(([label, count]) => <div key={label}><dt>{label}</dt><dd>{count.toLocaleString()}</dd></div>)}
    </dl>
  </details>
}

export function EditorNotes({ details, story }: { details: ReviewerResult; story: Story }) {
  const { review, draft, previous, workflow, usage } = details
  const repairs = workflow?.repairs ?? []
  const firstReview = workflow?.first_review
    ?? (workflow?.steps.find(step => step.action === 'review')?.decision === review.decision ? review : undefined)
  const evidence = review.evidence
  const evidenceIndex = evidence && draft ? draft.paragraphs.findIndex(p => p.includes(evidence)) : -1
  const corresponding = draft && evidenceIndex >= 0
    ? alignParagraphs(draft.paragraphs, story.paragraphs).find(row => row.before === evidenceIndex)?.after
    : undefined
  const clues = workflow?.clues.filter(clue => [clue.setup, clue.payoff].every(quote =>
    story.paragraphs[quote.paragraph - 1]?.includes(quote.text))) ?? []
  return (
    <section className="editor-notes">
      <h2>Behind the story</h2>
      {!workflow?.reviewer_redacted && <p><strong>Story idea:</strong> {details.idea}</p>}
      {workflow?.reviewer_redacted && <p>Some details are hidden to keep this view suitable for young readers.</p>}
      {details.requested_change && <p><strong>Requested change:</strong> {details.requested_change}</p>}
      <p className="verdict">{{ approve: 'Approved', revise: 'Revised and approved', enrich: 'Enriched and approved' }[review.decision]}</p>
      <p>{review.feedback}</p>
      {workflow?.specialist && !workflow.reviewer_redacted && <WriterAssignment workflow={workflow} />}
      {workflow && workflow.steps.length > 0 && <WorkflowDetails workflow={workflow} draft={draft ?? story} firstReview={firstReview} />}
      {repairs.length > 0 && !workflow?.reviewer_redacted && <EditorialRepairs repairs={repairs} />}
      {previous && <Comparison before={previous} story={story} label="Reader edit" />}
      {draft && <>
        {evidenceIndex >= 0 && evidence && <section>
          <h3>Editor evidence</h3>
          <div className="comparison">
            <figure><figcaption>Draft paragraph {evidenceIndex + 1}</figcaption>
              <Passage text={draft.paragraphs[evidenceIndex]} evidence={evidence} />
            </figure>
            {corresponding != null && <QuoteLink label="Approved" quote={{ paragraph: corresponding + 1, text: story.paragraphs[corresponding] }} />}
          </div>
        </section>}
        {review.preserve && <p><strong>What the editor wanted to keep:</strong> {review.preserve}</p>}
        <Comparison before={draft} story={story} label="Editor changes" evidence={evidence} />
        {!workflow?.steps.length && <details><summary>Read the complete draft</summary>{draft.paragraphs.map((p, i) => <p key={i}>{p}</p>)}</details>}
      </>}
      {clues.length > 0 && <MysteryClues clues={clues} />}
      {usage && usage.responses > 0 && <UsageDetails usage={usage} />}
    </section>
  )
}
