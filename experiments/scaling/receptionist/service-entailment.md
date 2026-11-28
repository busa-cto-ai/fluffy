# Which service does a clock describe?

The receptionist should speak a time for public admission only when the selected READ supports that use. A branch can publish different hours for receiving guests, answering the phone and accepting deliveries. The caller requests a weekday and either opening or closing. The experiment holds the English listener, directory, candidate 05 voice, Mimi weights and speech context fixed.

## Readers and training

The existing pointer proposes up to two exact clock occurrences for one field. All verifiers preserve its abstentions and delegate room and legacy handbook requests to the existing reader. The control ranks the same two proposals using the ModernBERT representations of the clock and its line. The challenger encodes the whole passage and an English claim about the proposed opening or closing time with frozen DeBERTa. It pools the classification token and the contextual tokens overlapping that particular occurrence. A separate control accepts the first proposal whose frozen classifier predicts entailment. An overlength passage–claim pair causes the DeBERTa verifier to abstain. Each READ has a fresh decision cache. [Reader](code/service_reader.py) · [Pretrained cross-encoder and upstream training data](https://huggingface.co/cross-encoder/nli-deberta-v3-small)

Each learned head has 99,137 parameters. Its inputs are 1,536 contextual features, weekday, field, original score and rank. Each seed uses the same sampled batches, 6,000 AdamW updates and checkpoints every 500 steps. The heads see 1,280 generated English passages. In paired editions the times stay fixed while the service labels change. The calibration and synthetic test sets each contain 192 further passages. Thresholds from −4 to +4 are compared on synthetic calibration. Correct supported spans and correct abstentions receive equal weight. The published evaluation passages are excluded from the Fluffy fits. The cross-encoder adds 141,897,731 frozen parameters per verifier using it. [Generation](code/service_pairs.py) · [Fit and input fingerprints](results/service-entailment-fit.json)

The external manifest contains eight excerpts from seven institutions, with 14 supported requests and ten that lack an explicit public-access time. Opening and closing requests from the same notice share evidence. One pair of Drexel schedules lists the same clock values under different service headings. The Hailsham notice lists both visitor and telephone times. Each score refers to the archived text and the requested field. [Evaluation manifest](../../../datasets/receptionist-v1/service-entailment.json) · [Drexel hours](https://library.drexel.edu/about/hours) · [Hailsham notice](https://www.hailsham-tc.gov.uk/news/hailsham-town-council-change-to-public-reception-opening-times-2/)

## Transfer to published notices

| Reader | Correct occurrence on 14 supported requests | Abstentions on 10 unsupported requests | Correct occurrence on 28 previously supported requests |
| --- | ---: | ---: | ---: |
| Existing clock pointer | 8 | 0 | 28 |
| Frozen entailment classifier | 1 | 2 | 6 |
| Trained ModernBERT features, seeds 37 / 83 | 8 / 8 | 3 / 3 | 28 / 28 |
| Trained DeBERTa features, seeds 37 / 83 | 8 / 7 | 3 / 3 | 26 / 26 |

The unchanged pointer made the correct occurrence reachable for 12/14 supported requests. It abstained before proposing the Drexel public closing time. For Strafford's Monday closing it proposed two later-day occurrences. A better verifier of the same shortlist cannot recover either answer. On eight earlier raw notices the existing pointer selected 20/25 supported spans. The ModernBERT heads selected 11 and 8, and the DeBERTa heads 18 and 15. On the generated test set the ModernBERT heads abstained on 58 and 62 of 81 unsupported requests. DeBERTa abstained on 75 and 71. Its advantage on those synthetic cases did not carry over to the public-access panel. [All panels and seeds](results/service-entailment-written.json)

The public notices expose differences hidden by the aggregate counts. At seed 37 the ModernBERT head recovered both Hailsham visiting hours and rejected both times from Drexel's staffed-desk schedule. DeBERTa abstained on Hailsham opening and selected the telephone closing time. Both trained heads supplied numeric answers on the Epsom closure. The public-access assumption is fixed in the query. Answering callers who ask for a different service requires recognizing that service in speech. [Decisions and alternatives at exact source offsets](../../../runs/receptionist-service-entailment-01/written.json)

## From the microphone recording to the spoken answer

Four readers each processed 32 offline calls, using the same 16 English recordings and candidate 05. Whisper independently transcribed the emitted PCM. On the 24 published-notice requests, the original pointer retrieved the correct source and revision on every turn and delivered 8/14 supported times from the correct occurrence. It gave a number on all ten unsupported requests. Both trained seed-37 heads retained 8/14 complete supported answers and reduced unsupported numeric replies to seven. All four arms spoke the correct numeric value whenever the speech plan was correct. Across 128 responses, all 16 repeated speech plans had identical active PCM whenever they recurred. These calls isolate the reader's effect on the answer. The [blind voice review](results/voice-review-05.json) remains the evidence for perceived voice quality. [Paired call audit](results/service-entailment-calls.json) · [Hailsham opening audio](../../../runs/receptionist-service-entailment-01/calls/context-37/public-access-hailsham-development-slt-0-0-1-0.wav) · [Closing audio](../../../runs/receptionist-service-entailment-01/calls/context-37/public-access-hailsham-development-slt-0-0-1-1.wav)

On four authored revisions the public and telephone labels exchange places, public hours disappear, and a new public range appears. The learned heads each passed 8/8 recorded single-field requests. The unchanged pointer passed 6/8 and spoke the old telephone range after the label swap. Median READ-to-decision latency across the 32 calls was 43 ms for the pointer, 55 ms for the trained ModernBERT head and 71 ms for the trained DeBERTa head. The corresponding p95 values were 53, 60 and 83 ms. This clocks the asynchronous evidence worker. Actual playout is measured separately. [Call timings and counts](results/service-entailment-calls.json)

In paced Chromium playback, one recorded telephone caller requested both office hours. The test supplied the office identity and repeated identical audio across five directory states. The listener selected Wednesday. All three readers passed 3/5 turns, including the revised 11 a.m.–3 p.m. range, telephone-only abstention and empty-corpus abstention. Each said “I don't know” on the first two supported ranges. The original reader omitted the opening occurrence on the first edition and the closing occurrence on the second. A verifier that preserves those abstentions cannot recover both fields. Each run captured 651 continuous frames with zero missing microphone samples, missed playout slots or speech ticks over 80 ms. Retain candidate 05 for development. Both new readers remain experimental. For the next reader, test all clock occurrences under the service and weekday in one decision, including simultaneous opening and closing requests. [Original pointer](results/service-entailment-browser-pointer.json) · [ModernBERT head](results/service-entailment-browser-context-37.json) · [DeBERTa head](results/service-entailment-browser-nli-37.json)

## Reproduction

Install the pinned cross-encoder into the ignored local asset directory. The fit checks the weights against SHA-256 `ebc79588dd73ccfb6a3f6078519cfbf512c5305384c5ea1845bc71cd32216e86`. The [clock-range experiment](clock-ranges.md) supplies the starting pointer. Run from the project root in the receptionist PyTorch environment.

```bash
hf download cross-encoder/nli-deberta-v3-small --revision fa2804872c3b4bd748f38c0185cc85775361e735 --include model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json spm.model --local-dir work/receptionist/nli-deberta-v3-small
run=runs/receptionist-service-entailment-01
python -m experiments.scaling.receptionist.code.service_fit "$run"
python -m experiments.scaling.receptionist.code.service_eval "$run" written
python -m experiments.scaling.receptionist.code.service_eval "$run" calls
python -m experiments.scaling.receptionist.code.service_report "$run"
python -m experiments.scaling.receptionist.code.service_eval "$run" browser --arms pointer context-37 nli-37
```
