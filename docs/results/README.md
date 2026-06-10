# Sample Pipeline Results

This directory documents the output of a full end-to-end run on a real conference video located at `data_test/videos/`.

## Input

- **Video**: `YTDown_YouTube_Mesa-redonda-una-conversacion-entre-cien_Media_KH9uD3TXkb4_002_360p.mp4`
- **Duration**: ~58 minutes (360p, downloaded from YouTube)
- **Event**: Round-table academic discussion

## Pipeline Execution Summary

| Step | Status | Details |
|------|--------|---------|
| extract | success | Audio extracted to WAV mono 16 kHz |
| normalize | success | EBU R128 loudnorm applied |
| diarize | success | 8 speakers identified, 230 segments, 37 overlaps |
| transcribe | success | 230 segments transcribed (Whisper base) |
| classify | success | Gender classified per speaker (pitch + wav2vec2) |
| report | success | CSV + Excel reports generated |
| stats | success | 4 statistical modules executed |

**Total execution time**: ~6 minutes (subsequent runs reuse cached artefacts).

## Key Findings

### Participation Metrics

| Metric | Female | Male |
|--------|--------|------|
| Interventions | 146 (63.5%) | 84 (36.5%) |
| Total duration | 1,308.6 s (73.8%) | 463.5 s (26.2%) |
| Overlaps | 31 | 6 |
| Interruptions received | 31 | 6 |

### Effect Sizes

| Variable | Effect Size | Magnitude |
|----------|-------------|-----------|
| Duration | -0.2552 | Small |
| Overlap duration | -0.2623 | Small |

Negative effect sizes indicate that female speakers have longer average turn durations and more overlap time than male speakers in this sample.

### Interruption Directionality

- **Total interruptions**: 37
- **Chi-square test**: χ² = 0.0, p = 1.0 (no significant directional bias in this sample)

### Regression Output

The logistic and OLS regression models converged but are not reported here because the effect sizes already capture the primary differences. In larger samples, regression helps isolate the unique contribution of gender while controlling for overlap presence.

## Generated Files

```
data_test/reports/
  csv/
    YTDown_..._report.csv
  excel/
    YTDown_..._report.xlsx
  stats/
    effect_sizes/
      effect_sizes_numeric.csv
    gender_bias/
      gender_bias_summary.csv
    interruption/
      interruption_matrix.csv
      interruption_summary.json
    regression/
      regression_results.csv
```

## Interpretation Caveats

1. **Single video**: this is a single round-table discussion. The results reflect this specific event, not a general pattern.
2. **YouTube download**: the 360p MP4 has been re-compressed; audio quality is lower than original source.
3. **Whisper base**: the lightweight transcription model may miss domain-specific terminology.
4. **Binary gender**: the system forces a male/female label. Non-binary speakers are not represented.

See `docs/open_questions.md` for a full discussion of limitations.
