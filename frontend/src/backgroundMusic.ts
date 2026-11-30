import { useCallback, useEffect, useRef, useState } from 'react'

const musicUrl = new URL('./assets/moonlit-room.wav', import.meta.url).href
const defaultVolume = 55

type MusicOutput = { context: AudioContext; gain: GainNode }

export function useBackgroundMusic() {
  const output = useRef<MusicOutput | null>(null)
  const [muted, setMuted] = useState(false)
  const [volume, setVolume] = useState(defaultVolume)
  const [unavailable, setUnavailable] = useState(false)
  const preferenceMuted = useRef(false)
  const volumeLevel = useRef(defaultVolume)
  const paragraphAudible = useRef(false)

  const syncGain = useCallback(() => {
    const level = !preferenceMuted.current && paragraphAudible.current ? volumeLevel.current / 100 : 0
    if (output.current) output.current.gain.gain.value = level
  }, [])

  function prepare() {
    if (preferenceMuted.current) return

    function handleError(failedOutput: MusicOutput | null) {
      if (output.current !== failedOutput) return
      output.current = null
      if (failedOutput) void failedOutput.context.close().catch(() => {})
      setUnavailable(true)
    }

    try {
      if (!output.current) {
        const context = new AudioContext()
        const gain = context.createGain()
        const current = { context, gain }
        output.current = current
        syncGain()
        gain.connect(context.destination)

        void fetch(musicUrl).then(response => {
          if (!response.ok) throw new Error('Music download failed.')
          return response.arrayBuffer()
        }).then(bytes => context.decodeAudioData(bytes)).then(buffer => {
          if (output.current !== current) return
          const source = context.createBufferSource()
          source.buffer = buffer
          source.loop = true
          source.connect(gain)
          source.start()
          setUnavailable(false)
        }).catch(() => handleError(current))
      }

      const current = output.current
      if (current.context.state !== 'running') {
        // Resume directly from Read aloud, Resume, or the music toggle.
        void current.context.resume().catch(() => handleError(current))
      }
    } catch {
      handleError(output.current)
    }
  }

  const setParagraphAudible = useCallback((audible: boolean) => {
    paragraphAudible.current = audible
    syncGain()
  }, [syncGain])

  function toggle() {
    preferenceMuted.current = !preferenceMuted.current
    setMuted(preferenceMuted.current)
    setUnavailable(false)
    syncGain()
    if (paragraphAudible.current) prepare()
  }

  function changeVolume(value: number) {
    volumeLevel.current = value
    setVolume(value)
    syncGain()
  }

  useEffect(() => () => {
    const current = output.current
    output.current = null
    if (current) void current.context.close().catch(() => {})
  }, [])

  return { muted, volume, unavailable, toggle, changeVolume, setParagraphAudible, prepare }
}

export type BackgroundMusic = ReturnType<typeof useBackgroundMusic>
