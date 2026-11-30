import assert from 'node:assert/strict'
import test from 'node:test'
import { paragraphSpeech, sentenceAt } from '../src/speechText.ts'

test('narration offsets select the sentence spoken in the original paragraph', () => {
  const paragraph = '  Bob found the train. Then he climbed aboard.'
  const { chunks, sentences } = paragraphSpeech(paragraph)
  assert.equal(chunks.length, 1)
  assert.equal(chunks[0].start, 2)
  assert.equal(sentenceAt(sentences, chunks[0].start), 0)
  assert.equal(sentenceAt(sentences, paragraph.indexOf('Then')), 1)
  assert.equal(sentenceAt(sentences, paragraph.length), -1)
})

test('long sentences split at whitespace while retaining the original offsets', () => {
  const paragraph = 'Bob '.repeat(125).trimEnd()
  const { chunks } = paragraphSpeech(paragraph)
  assert.ok(chunks.length > 1)
  for (const { text, start } of chunks) {
    assert.ok(text.length <= 220)
    assert.equal(text, paragraph.slice(start, start + text.length))
    assert.equal(text.trim(), text)
  }
  assert.equal(chunks.map(chunk => chunk.text).join(' '), paragraph)
})

test('a forced split preserves an emoji that crosses the chunk limit', () => {
  const moon = String.fromCodePoint(0x1f319)
  const paragraph = 'x'.repeat(219) + moon + 'y'.repeat(220)
  const { chunks } = paragraphSpeech(paragraph)
  assert.equal(chunks[0].text.length, 219)
  assert.ok(chunks[1].text.startsWith(moon))
  assert.equal(chunks.map(chunk => chunk.text).join(''), paragraph)
  for (const { text, start } of chunks) {
    assert.ok(text.length <= 220)
    assert.equal(text, paragraph.slice(start, start + text.length))
  }
})
