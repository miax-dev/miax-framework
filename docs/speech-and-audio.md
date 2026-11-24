# Speech and audio architecture

Status: accepted architecture; dictation, independent synthesis and optional
Neural inference operations implemented.

Audio preparation, local transcription and independent local synthesis are
implemented. Reference-based echo cancellation and live interaction remain future capabilities.
Build working components as each feature needs them, without empty runtime scaffolding.

## Terminology and responsibilities

| Component | Responsibility | Example |
| --- | --- | --- |
| Speech Transcriber | Recognize speech and produce text | Turn a microphone clip into an editable draft |
| Speech Synthesizer | Generate spoken audio from text using a voice profile | Read an assistant response aloud |
| Audio subsystem | Handle audio capture, playback, formats, buffering, and signal processing | Decode a clip, resample it, or adjust playback volume |
| Voice Interaction Engine | Coordinate a live spoken exchange | Detect turns, request responses, coordinate speech and handle interruption |

Use **speech** for language-related capabilities, **audio** for underlying sound
data and its handling, and **sound** for effects such as notification tones.
Use the specific component names above instead of an ambiguous "voice engine"
that mixes synthesis, device access, and conversation orchestration.

These are logical responsibilities. They do not require separate repositories,
processes, or one large class per component. Transcription and synthesis remain
usable independently of live conversation.

## Ownership

MIAX owns reusable transcription and synthesis contracts and implementations,
audio-processing components, and eventually live voice coordination. Reuse
existing speech and signal-processing runtimes through adapters where suitable;
owning a capability does not mean rewriting its underlying algorithms.

The assistant application owns its identity, personality, selected voice profile,
configuration, resources, transport endpoints, and interaction policies. Its
interfaces own microphone/speaker access, controls, and presentation appropriate
to each device. A browser, desktop application, or physical endpoint must be able
to use the framework without adopting another interface's implementation.

Voice coordination uses the assistant's existing context and memory mechanisms.
It does not create another assistant instance or make an ongoing task belong to
a microphone connection or recorded chat. Conversation logic determines the
assistant's response; voice coordination manages spoken input/output timing.

## Voice profiles

A voice profile selects a compatible synthesis implementation, model and speaker
identity or voice asset, together with supported delivery settings. The synthesis
implementation produces the audio. Multiple profiles can use the same
implementation; a separate engine per voice is not required.

Treat delivery settings as capabilities of the selected implementation. Expose
supported controls and handle unsupported requests explicitly instead of
pretending every model supports the same pitch, speed, or expressiveness knobs.
Assistant personality and acoustic voice selection remain separately configurable.

## Neural inference integration

`SpeechTranscription` (`speech.transcribe`) and `SpeechSynthesis` (`speech.speak`)
use the direct provider contracts with Neural Engine request handles.
They capture prepared PCM or text, use explicit connection/model or catalog
selection, check capabilities/settings, and return a final `Transcript` or
`AudioClip` with the usual observation, cancellation and evidence semantics.
They do not move audio preparation, device access, playback or live coordination
into the Neural Engine. Direct speech APIs remain independently usable.

Piper and whisper.cpp implement the provider contracts directly and expose only
explicitly configured available resources. Metadata discovery neither starts inference nor installs
resources. Host-configured provider-model IDs are not proof of actual weights.
Language and profile delivery settings are fixed to the selected configuration;
unsupported/conflicting requests fail before inference. Resource paths and
speech input/output are not catalog metadata. Receipts retain fixed-setting evidence; identities and usage/cost remain unknown
when the backend does not report them independently of configuration.

Current Whisper/Piper backends produce complete results, not incremental
transcripts or audio chunks. Local capabilities report streaming unsupported;
observing request events is not a streaming-speech guarantee. Cancellation
propagates into the existing owned-worker/process cleanup. Completing a request
does not close a shared transcriber/synthesizer. Hosts shut down the inference
engine first, then close their speech resources. No hosted speech integration,
automatic retry or live Voice Interaction Engine is required or enabled.

The optional `pywhispercpp` adapter runs an explicitly selected model and language
in a warm worker; it is an independently maintained whisper.cpp binding, and the
currently published wheels are CPU-only. Piper can also run from a separately
supplied Python package environment. `PyAVAudioProcessor` uses the independently
maintained PyAV binding and its FFmpeg libraries for the same decoding, mono
resampling and optional `afftdn` noise reduction. These adapters do not download
or select resources. The host supplies the worker entry point and each provider
environment. Workers receive a reduced environment and a private working
directory, but process separation is not a security sandbox.

## Portable audio processing

Provide a framework-controlled processing baseline that works independently of
browser speech enhancement on supported platforms. Include real implementations
for the effects a feature promises, rather than contracts or pass-through stages
presented as completed processing. Decoding, channel conversion and resampling,
noise suppression, gain handling, and echo cancellation belong to this subsystem
as needed by the feature and its input/output conditions.

Device, operating-system, and browser processing can supplement this baseline.
They are useful optional capabilities, not the sole implementation of a promised
effect. The pipeline must remain usable with input from a non-browser endpoint.
Equivalent functionality does not require identical execution placement on
every device.

Make processing selection and order explicit:

- Interface adapters report effective capture format and processing settings
  where observable. Preserve an unknown state when a device does not expose them;
  requested settings alone are not proof that an effect was applied.
- Configure which device and framework stages are active. Additional processing
  is selected deliberately, not by enabling every available filter or applying
  the same effect twice without evaluation.
- Track the effective processing path so a recording or quality issue can be
  understood. Keep metadata limited to what the feature needs.
- Validate supported raw/non-browser input as well as enhanced browser input.
  Reliability is established with actual audio, not inferred from a setting.

Portable does not mean that all processing runs in the assistant's backend.
Acoustic echo cancellation needs the playback reference and its timing relative
to microphone capture; place it where that information is available, commonly
near the endpoint's audio devices. Sending only a microphone clip to the backend
does not supply that reference. A framework-provided processor can therefore run
at an endpoint, while other processing runs on the backend. Device adapters and
their required inputs are part of the design.

The [WebRTC Audio Processing API](https://webrtc.googlesource.com/src/+/refs/heads/main/api/audio/audio_processing.h)
documents capture/render streams and processing placement; its
[module overview](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/g3doc/audio_processing_module.md)
also describes standalone use. These are examples of reusable mechanisms, not a
selected dependency. Browser adapters can inspect reported settings through
[`MediaStreamTrack.getSettings()`](https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrack/getSettings).

## Delivery sequence

1. **Dictation:** capture a bounded clip, transcribe it, insert the result into
   the originating editable draft, and send only on the user's explicit action.
   Preserve typed text and reject late results after cancellation or navigation.
   Transcription needs no chat ID and does not itself invoke the assistant, retain
   conversational context, or write memory. Microphone audio is temporary by
   default. Audio clips are distinct from recorded conversation histories.
2. **Independent read-aloud:** synthesize selected text with a voice profile and
   play it through the interface. Playback controls work without live listening.
3. **Live voice:** add the Voice Interaction Engine when implementing turn-taking,
   incremental transcription and speech output, and interruption. Speech activity
   detection and deciding that a conversational turn is finished are separate
   responsibilities. Keep capture, transcription, response generation and playback
   lifecycles independently controllable. Track what actually played rather than
   assuming generated text was heard; interruption must not cancel unrelated work.

This sequence does not require implementing every processing effect, a live
engine, or a new service as part of dictation. Choose runtimes, models, limits,
and concrete APIs when implementing the corresponding capability.

## Revising the architecture

These boundaries and terms are approved decisions, not optional brainstorming.
Before replacing them, present the proposed change, its rationale, and the impact
on assistants and interfaces for user review and agreement. Record an agreed
replacement here; do not silently override the architecture in implementation.
Routine implementation choices and refactoring within these boundaries do not
require reopening the design.
