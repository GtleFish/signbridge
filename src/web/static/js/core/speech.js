export function createSpeaker() {
  const synthesizer = globalThis.speechSynthesis;
  function localVoice() {
    return synthesizer?.getVoices().find(voice => voice.localService && /^vi(?:[-_]|$)/i.test(voice.lang));
  }
  return {
    speak(text) {
      const voice = localVoice();
      if (!voice) return false;
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = "vi-VN";
      utterance.voice = voice;
      synthesizer.speak(utterance);
      return true;
    },
    available: () => Boolean(localVoice()),
    stop: () => synthesizer?.cancel(),
  };
}
