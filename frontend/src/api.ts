export type Story = { title: string; paragraphs: string[] }
export type Result = { id: string; story: Story }
export type TokenUsage = {
  responses: number
  input_tokens: number
  output_tokens: number
  cache_creation_input_tokens: number
  cache_read_input_tokens: number
}
export type StoryQuote = { paragraph: number; text: string }
export type VerifiedClue = { clue: string; setup: StoryQuote; payoff: StoryQuote }
type Decision = 'approve' | 'revise' | 'enrich'
export type Review = { decision: Decision; feedback: string; evidence: string | null; preserve: string | null }
const cozySpecialists = ['relationships', 'growth', 'discovery'] as const
const specialists = [...cozySpecialists, 'search', 'explanation', 'identification', 'hero'] as const
type CozySpecialist = typeof cozySpecialists[number]
type CozyPlan = {
  specialist: CozySpecialist
  brief: string
  reason: string
  target_paragraphs: number[]
  mood_shift_requested: boolean
}
type EditorialAction = { paragraph: number | null; evidence: string | null; instruction: string; preserve: string }
const workflowActions = ['orchestrate', 'assign_repair', 'draft', 'apply_change', 'review', 'revise', 'enrich', 'final_check', 'keep_draft', 'safety_check'] as const
export type Workflow = {
  steps: { action: typeof workflowActions[number]; decision: Decision | null }[]
  clues: VerifiedClue[]
  elapsed_ms: number
  specialist?: typeof specialists[number] | null
  previous_specialist?: CozySpecialist | null
  cozy_plan?: CozyPlan | null
  repairs?: EditorialAction[]
  first_review?: Review | null
  reviewer_redacted?: boolean
}

export type ReviewerResult = {
  idea: string
  requested_change: string | null
  draft: Story | null
  previous?: Story | null
  workflow?: Workflow | null
  usage?: TokenUsage
  review: Review
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isText(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function isOptionalText(value: unknown): value is string | null {
  return value === null || typeof value === 'string'
}

function isStory(value: unknown): value is Story {
  return isRecord(value) && isText(value.title) && Array.isArray(value.paragraphs)
    && value.paragraphs.length >= 2 && value.paragraphs.every(isText)
}

export function isStoryResult(value: unknown): value is Result {
  return isRecord(value) && isText(value.id) && isStory(value.story)
}

function isTokenUsage(value: unknown): value is TokenUsage {
  if (!isRecord(value)) return false
  return ['responses', 'input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens']
    .every(key => typeof value[key] === 'number' && Number.isSafeInteger(value[key]) && value[key] >= 0)
}

function isDecision(value: unknown): value is Decision {
  return value === 'approve' || value === 'revise' || value === 'enrich'
}

function isReview(value: unknown): value is Review {
  if (!isRecord(value)) return false
  const { decision, feedback, evidence, preserve } = value
  return isDecision(decision) && isText(feedback) && isOptionalText(evidence) && isOptionalText(preserve)
    && (decision === 'approve' || (isText(evidence) && isText(preserve)))
}

function isParagraphNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
}

function isCozyPlan(value: unknown): value is CozyPlan {
  return isRecord(value) && cozySpecialists.some(specialist => specialist === value.specialist)
    && isText(value.brief) && isText(value.reason) && typeof value.mood_shift_requested === 'boolean'
    && Array.isArray(value.target_paragraphs) && value.target_paragraphs.every(isParagraphNumber)
}

function isEditorialAction(value: unknown): value is EditorialAction {
  return isRecord(value) && (value.paragraph === null || isParagraphNumber(value.paragraph))
    && isOptionalText(value.evidence) && isText(value.instruction) && isText(value.preserve)
}

function isStoryQuote(value: unknown): value is StoryQuote {
  return isRecord(value) && isParagraphNumber(value.paragraph) && isText(value.text)
}

function isWorkflow(value: unknown): value is Workflow {
  return isRecord(value) && typeof value.elapsed_ms === 'number'
    && Number.isSafeInteger(value.elapsed_ms) && value.elapsed_ms >= 0
    && (value.specialist == null || specialists.some(specialist => specialist === value.specialist))
    && (value.previous_specialist == null || cozySpecialists.some(specialist => specialist === value.previous_specialist))
    && (value.cozy_plan == null || isCozyPlan(value.cozy_plan))
    && (value.repairs === undefined || (Array.isArray(value.repairs) && value.repairs.every(isEditorialAction)))
    && (value.first_review == null || isReview(value.first_review))
    && (value.reviewer_redacted === undefined || typeof value.reviewer_redacted === 'boolean')
    && Array.isArray(value.steps) && value.steps.every(step => isRecord(step)
      && workflowActions.some(action => action === step.action) && (step.decision === null || isDecision(step.decision)))
    && Array.isArray(value.clues) && value.clues.every(clue => isRecord(clue)
      && isText(clue.clue) && isStoryQuote(clue.setup) && isStoryQuote(clue.payoff))
}

export function isReviewerResult(value: unknown): value is ReviewerResult {
  if (!isRecord(value) || !isText(value.idea) || !isOptionalText(value.requested_change)
    || (value.draft !== null && !isStory(value.draft)) || !isReview(value.review)
    || (value.previous != null && !isStory(value.previous))
    || (value.workflow != null && !isWorkflow(value.workflow))
    || (value.usage !== undefined && !isTokenUsage(value.usage))) return false

  return true
}

export async function apiRequest<T>(
  path: string,
  validate: (value: unknown) => value is T,
  body?: object,
): Promise<T> {
  const controller = new AbortController()
  // Generation can involve multiple Claude calls. Review reads only from the story cache.
  const timer = window.setTimeout(() => controller.abort(), body ? 180_000 : 15_000)
  const invalidResponse = 'Little Lantern received an unexpected response. Please try again.'

  try {
    let response: Response
    try {
      response = await fetch('/api' + path, {
        signal: controller.signal,
        ...(body ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        } : {}),
      })
    } catch {
      throw new Error('Couldn’t reach Little Lantern. Check your connection and try again.')
    }

    const payload: unknown = await response.json().catch(() => null)
    if (!response.ok) {
      if (isRecord(payload) && isText(payload.detail)) throw new Error(payload.detail)
      if (response.status === 422) {
        const details = isRecord(payload) && Array.isArray(payload.detail) ? payload.detail : []
        const oldMysteryServer = details.some(issue => isRecord(issue) && issue.type === 'extra_forbidden'
          && Array.isArray(issue.loc) && issue.loc[0] === 'body' && issue.loc[1] === 'mystery_choice')
        if (oldMysteryServer) {
          throw new Error('This server is running an older version of Little Lantern. Restart the server and reload the page.')
        }
        throw new Error('Check your story idea or requested change and try again.')
      }
      throw new Error('Little Lantern couldn’t complete that request. Please try again.')
    }
    if (!validate(payload)) throw new Error(invalidResponse)
    return payload
  } catch (error) {
    if (controller.signal.aborted) throw new Error('That request took too long. Please try again.')
    throw error
  } finally {
    window.clearTimeout(timer)
  }
}
