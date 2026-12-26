# Workflow review: what other projects do, and what was wrong here

Reviewed 2026-12-26. Numbers for this repository are in [RESULTS.md](RESULTS.md).

## How comparable projects work

"Dry known" means the unprocessed audio is available when estimating, as it is here.

| Project | Dry known | Training data | Test data | Checks the settings themselves? |
|---|---|---|---|---|
| [Barchiesi & Reiss 2010](https://joshreiss.github.io/documents/2010/BarchiesiReiss-ReverseEngineeringofaMix.pdf) | yes, multitrack | none: least squares per song | 4, 6 and 8-track recordings, about 30 s | filter and gain curves, by eye |
| [Colonel & Reiss compressor](https://www.eecs.qmul.ac.uk/~josh/documents/2022/21915.pdf) | yes | none: gradient descent per clip | a test signal and speech through ReaComp | yes, against the plugin's own values |
| [Music mixing graphs, 2025](https://arxiv.org/html/2509.15948v1) | yes, stems | none: optimised per song | MedleyDB (188 songs), MixingSecrets (472), private (579), stereo | no, there is no ground truth. Audio distance and listening test |
| [ST-ITO 2024](https://arxiv.org/html/2410.21233v1) | input clip, other target | 20,000 clips of about 11 s from 7 public datasets, 63 plugins, 10 presets each | DAPS, MUSDB18, IDMT and VocalSet recordings, plus unseen plugins | yes, one control at a time |
| [ST-ITO with a prior, 2025](https://arxiv.org/html/2505.11315v2) | input clip, other target | 365 real vocal presets | 70 MedleyDB vocal tracks | yes. A plain "average preset" beat unregularised search (5.3 against 7.8) |
| [Peladeau & Peeters 2024](https://arxiv.org/abs/2310.11781) | no | MUSDB18 songs, 10 s clips, settings drawn fresh each epoch | MUSDB18's own test songs | yes, against random settings and unprocessed audio |
| [Prediction + search, 2026](https://arxiv.org/html/2604.22276) | no | 2,231 guitar chunks of 10 s, 33 renders each (205 h) | 5% of dry tracks, none shared with training | yes, for the last effect |
| [LLM2Fx-Tools, ICLR 2026](https://arxiv.org/pdf/2512.01559) | yes, and blind | 99,900 examples from 2,019 MedleyDB tracks, 9 effects | 900 examples, no shared tracks | yes, against random and "no effect" |
| [TAPE 2026](https://arxiv.org/html/2610.40759) | yes | about 2 million renders of 300 recordings, 68 plugins | 60 pairs from held-out tracks | no |

Read from the papers' pages, not reproduced here. The TAPE authors split MUSDB18 by stem,
so stems of one song can cross their split. That is worth avoiding, not copying.

### What they have in common

1. **Real recordings go in, and only the effects are synthetic.** Settings are random, so
   labels are free and exact.
2. **The split happens on the recording, before rendering.** Test songs are never heard
   in training.
3. **Many renders per recording**: thousands to millions of pairs.
4. **Settings are drawn where they can be heard.** Ranges are narrowed, switches and
   untestable controls are fixed, and near-silent or no-effect renders are redrawn.
5. **Level is controlled**, by normalising or by random gain.
6. **Clips run 4 to 11 seconds**, often dropping the first second.
7. **Predict first, then search.** The 2026 guitar paper does what this project does, but
   scores the search on the audio itself because it can rebuild the exact signal.
8. **Results sit beside trivial baselines**: random settings, average settings, no effect.

## Errors found in this workflow

### Training data (the main problem)

| # | Error | Evidence | Fix |
|---|---|---|---|
| 1 | **Training audio was one steady 440 Hz tone plus noise.** No onsets, gaps or level changes, so compressor timing and reverb decay leave no trace. | `train_regressor.build_xy` ignored the manifest's pitch and used the default for every row | Real drums, piano and instrument recordings plus varied synthetic music (`data/pool.py`) |
| 2 | **Train and test shared the same dry audio.** The clip seed restarted for each split, so test row *i* was train row *i*. The song split protected nothing. | `rng(1)` inside `build_xy` | Sources are split first. Each split has its own random stream. The gate refuses to score a source seen in training |
| 3 | **Half the examples had a frozen reverb.** `freeze_mode` was sampled from 0 to 1, and above 0.5 room size, damping, wet level and width stop working. | Output is identical at 0.6 and 1.0, and identical at 0 and 0.4 | Pinned off and never searched |
| 4 | **Mono audio made two controls inseparable.** | In mono, width 0 with wet 0.6 is sample-for-sample identical to width 1 with wet 0.3 | Everything is rendered and loaded in stereo |
| 5 | **Many compressors did nothing.** Thresholds were drawn from -40 to 0 dB whatever the clip's level. | Clips peaked near -12 dB, so about 30% of thresholds sat above the signal | Drawn 3 to 30 dB below the peak. Examples where a plugin is inaudible are redrawn |
| 6 | **About 114 training rows for 1,008 inputs**, unscaled, with no validation set. | `configs/regressor.yaml`: 24 songs x 6 clips | 12,000 pairs, 286 scaled inputs, stopping point chosen on validation sources |
| 7 | **Time and ratio controls were drawn on a linear scale**, so 90% of attack times exceeded 10 ms. | Range 0.1 to 100 ms | Log scale for sampling, search and scoring |
| 8 | **MUSDB rendering started from finished mixes**, which already contain compression and reverb. | `musdb_stem: mixture` | Isolated stems |

### Test and scoring

| # | Error | Fix |
|---|---|---|
| 9 | The pass mark was an error of 0.28, and answering 0.5 every time scores about 0.25. The gate could not fail an estimator that ignores the audio. | Every setting must beat "always answer the training median", with a 95% interval that resamples whole sources |
| 10 | The comparison with random search used embedding distance, which improves while the settings get worse, and gave random search less than a third of the renders. | Setting error is the main score. All searches get the same budget |
| 11 | Hard settings (attack, release, damping, width) were labelled "non-identifiable" and left out of the score. | Only the freeze switch is excluded |
| 12 | Testing used the same tone as training. | Held-out real sources, plus piano, which is never used in training |

### Estimation and the plugin

| # | Error | Fix |
|---|---|---|
| 13 | Inputs described the music, not the change. | Inputs measure the change: gain against level, gain around onsets, and the reverb's impulse response (`embeddings/paired.py`) |
| 14 | The search compared time-averaged embeddings although dry and target line up exactly, so many settings looked equally good. | It compares the spectra directly (`estimators/objective.py`), and falls back to embeddings when the target is a different performance |
| 15 | A missing or unreadable file was silently replaced with a test tone, and settings for the tone were returned. | It is an error |
| 16 | The results table's "True" column was the current knob positions. | Renamed "Knob now" and "Change". The JSON carries `truth_known` |
| 17 | Files with different sample rates or plugin latency were compared as they were. | Resampled and lined up |
| 18 | `estimate_ito.py` took the first two plugins in the config, gain and compressor, not the compressor and reverb it was meant to test. | Uses the default chain |

## What correct data looks like here

**Training:** dry, isolated recordings of many instruments, in stereo, at varied levels.
Each is rendered many times through the chain with audible, randomly drawn settings, which
are saved as the label. Clips are 4 seconds after a 1 second run-in.

**Validation:** the same recipe on sources kept out of training. Used to stop training and
to tune anything else.

**Test:** the same recipe on sources used for neither, plus one kind of instrument that
training never contains. Run it for final numbers only.

To add your own, put dry stems in `data/real_audio/<family>/<song>/*.wav`. All files in
one `<song>` folder stay in the same split.

## Still open

- Targets are made with the same plugins the search uses. Nothing here shows how well a
  Waves or FabFilter chain, or a finished commercial mix, can be matched.
- Effects run in one assumed order, one of each at most. See [RESULTS.md](RESULTS.md) for how well they are detected.
- AFx-Rep was not compared, because its weights could not be downloaded where this was run.
