# Open Questions & Known Limitations

This document tracks design trade-offs, model dependencies, and research questions that affect the reliability and generalizability of the suite.

## 1. Dependency on Diarization Quality

The entire downstream analysis (transcription, gender classification, interruption detection, duration calculations) depends on the quality of the speaker diarization step. Current limitations include:

- **Oversegmentation / undersegmentation**: overlapping speakers, background noise, or music can create spurious segments or merge distinct speakers.
- **Unknown number of speakers**: PyAnnote estimates the number of speakers automatically, but errors in speaker count propagate to all per-speaker metrics.
- **Cross-session identity**: the current pipeline treats each audio file independently. It does not link the same physical speaker across multiple sessions (e.g., Day 1 and Day 2 of a conference).

### Mitigations
- Manual correction workflows (not yet implemented).
- External speaker registry (`speakers.csv`) for name-to-speaker mapping and validation.

## 2. Gender Classification Accuracy

The dual-classifier (pitch F0 threshold + wav2vec2) is a heuristic compromise:

- **Pitch-based threshold** (165 Hz) fails for prepubescent voices, smokers, or speakers with atypical vocal ranges.
- **Wav2vec2 gender model** is trained on English audiobook data (Librispeech-like). Performance degrades on non-English speech, noisy audio, or heavily accented voices.
- **Binary assumption**: the system currently forces a binary `male` / `female` label. Non-binary or undetermined cases are collapsed into one of the two classes.

### Future directions
- Confidence-based abstention: if both classifiers disagree or confidence is low, flag the segment for manual review.
- Speaker-level aggregation: classify the speaker (not the segment) by majority vote across all their interventions.

## 3. Language and Domain Generalization

- Whisper transcription quality varies by language. Low-resource languages may produce hallucinations or poor diarization alignment.
- The suite has been validated primarily on academic round-table discussions. Performance on parliamentary debates, podcasts, or noisy street interviews is untested.

## 4. Interruption and Overlap Detection

- **Definition**: an "interruption" is currently defined as a segment that starts before the previous segment ends. This is a time-based heuristic, not a semantic one. It does not distinguish cooperative overlap from hostile interruption.
- **False positives**: short backchannel utterances ("mm-hmm", "yes") are counted as interruptions if they overlap.

### Future directions
- NLP-based classification of overlapping speech intent.
- Prosodic features (rise in pitch, volume) to distinguish backchannels from interruptions.

## 5. Scalability

- The current pipeline runs synchronously in a single process. A full day of conference recordings (8+ hours) would block the CLI / API for a long time.
- The FastAPI backend uses a simple in-memory flag for concurrency control. A production deployment should use Celery + Redis for background task queues.

## 6. Reproducibility

- Random seeds are fixed where possible (e.g., K-Means in clustering), but some components (PyAnnote, Whisper) may have non-deterministic behavior across GPU / CPU backends.
- Model weights are downloaded from Hugging Face. Version pinning and offline caching are recommended for reproducible research.
