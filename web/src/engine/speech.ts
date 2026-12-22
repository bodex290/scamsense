/** Some browser voices send text to a server to be spoken. Only voices that run on the device are allowed. */
export function localVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | undefined {
  const local = voices.filter((v) => v.localService && v.lang.toLowerCase().startsWith('en'))
  return local.find((v) => v.lang === 'en-GB') ?? local[0]
}
