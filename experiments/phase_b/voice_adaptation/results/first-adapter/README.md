# First no-tool adaptation

Eight paired synthetic examples trained 12,288 weights in three aligned-text output rows (red, blue and padding). The temporal backbone, depth decoder and Mimi stayed frozen. Over 80 AdamW steps the training loss fell from 10.68 to 0.0029. Each evaluation started with fresh streaming state, supplied only user audio codes to the generator and allowed eight seconds for the conversation. The replay used a CPU. [Configuration and per-case measurements](report.json) · [Training split and scoring](../../data/README.md)

| User voice and target | Frozen Moshiko speech | Adapted speech |
| --- | --- | --- |
| awb, red | [Greeting](frozen/awb-red/audio_transcription.json) | [ASR returned “That the you?”](adapted/awb-red/audio_transcription.json) |
| awb, blue | [Greeting, then “The Vatican is”](frozen/awb-blue/audio_transcription.json) | [Empty transcript](adapted/awb-blue/audio_transcription.json) |
| rms, red | [Greeting](frozen/rms-red/audio_transcription.json) | [Empty transcript](adapted/rms-red/audio_transcription.json) |
| rms, blue | [Greeting](frozen/rms-blue/audio_transcription.json) | [Empty transcript](adapted/rms-blue/audio_transcription.json) |

Both arms scored 0/2 on red and 0/2 on blue. The frozen model produced recognizable greetings. The adapter emitted no words on its internal text stream on any case. Empty ASR output measures the absence of transcribed words and can occur even when the waveform contains sound. Intelligibility here was assessed through ASR only.

Both arms generated all 99 expected 80 ms output frames per case (7.92 seconds after one tick of model delay). One seed and two held-out synthetic voices establish a narrow failure to transfer from teacher-forced training to free-running speech. The first adapter is retained for offline comparison.
