const segmenter = typeof Intl.Segmenter === 'function'
  ? new Intl.Segmenter('en', { granularity: 'sentence' })
  : null

export function sentenceSpans(text: string) {
  return segmenter
    ? Array.from(segmenter.segment(text), ({ segment, index }) => ({ text: segment, start: index }))
    : [{ text, start: 0 }]
}

export function paragraphSpeech(text: string) {
  const sentences = sentenceSpans(text)
  const chunks: { text: string; start: number }[] = []

  for (let start = 0; start < text.length;) {
    let end = Math.min(start + 220, text.length)
    if (end < text.length) {
      const breakBefore = sentences.filter(sentence => sentence.start > start && sentence.start <= end).at(-1)
      if (breakBefore) {
        end = breakBefore.start
      } else {
        // Split unusually long sentences at whitespace when possible.
        let space = end
        while (space > start && !/\s/.test(text[space])) space--
        if (space > start) {
          end = space
        } else {
          // Keep a Unicode surrogate pair together when splitting an unbroken word.
          const before = text.charCodeAt(end - 1)
          const after = text.charCodeAt(end)
          if (before >= 0xd800 && before <= 0xdbff && after >= 0xdc00 && after <= 0xdfff) end--
        }
      }
    }
    const slice = text.slice(start, end)
    const spoken = slice.trimStart()
    if (spoken.trimEnd()) {
      chunks.push({ text: spoken.trimEnd(), start: start + slice.length - spoken.length })
    }
    start = end
  }

  return { sentences, chunks }
}

export function sentenceAt(sentences: ReturnType<typeof sentenceSpans>, offset: number) {
  return sentences.findIndex(sentence => offset >= sentence.start && offset < sentence.start + sentence.text.length)
}

export type NarrationChunk = {
  text: string
  start: number
  paragraph: number | null
  sentences: ReturnType<typeof sentenceSpans>
}
