# Waveform-to-decision latency by utterance length

Values are mean ± sample SD across five checkpoint-level percentiles. Each checkpoint uses the same 120 utterances and three repetitions; the median repetition is taken first.

| Device | Model | Duration | Utterances per checkpoint | p50 (ms) | p95 (ms) |
|---|---|---|---:|---:|---:|
| cpu | Dense reference | <2 s | 28 | 21.648 ± 0.433 | 22.507 ± 0.667 |
| cpu | Dense reference | 2 to <4 s | 65 | 23.666 ± 0.353 | 26.040 ± 0.717 |
| cpu | Dense reference | >=4 s | 27 | 27.566 ± 0.490 | 32.525 ± 0.585 |
| cuda:0 | Dense reference | <2 s | 28 | 11.351 ± 0.261 | 14.664 ± 4.150 |
| cuda:0 | Dense reference | 2 to <4 s | 65 | 12.735 ± 2.355 | 16.016 ± 4.863 |
| cuda:0 | Dense reference | >=4 s | 27 | 13.674 ± 1.243 | 18.728 ± 3.721 |
| cpu | AFBP | <2 s | 28 | 16.408 ± 0.295 | 17.207 ± 0.330 |
| cpu | AFBP | 2 to <4 s | 65 | 18.181 ± 0.324 | 19.641 ± 0.692 |
| cpu | AFBP | >=4 s | 27 | 21.383 ± 0.245 | 24.786 ± 0.804 |
| cuda:0 | AFBP | <2 s | 28 | 11.387 ± 0.306 | 14.208 ± 2.208 |
| cuda:0 | AFBP | 2 to <4 s | 65 | 12.658 ± 2.399 | 15.791 ± 4.788 |
| cuda:0 | AFBP | >=4 s | 27 | 13.146 ± 0.985 | 18.015 ± 2.992 |
| cpu | Global unweighted | <2 s | 28 | 16.433 ± 0.410 | 17.626 ± 0.885 |
| cpu | Global unweighted | 2 to <4 s | 65 | 18.017 ± 0.318 | 19.728 ± 0.468 |
| cpu | Global unweighted | >=4 s | 27 | 20.847 ± 0.331 | 24.737 ± 0.288 |
| cuda:0 | Global unweighted | <2 s | 28 | 11.114 ± 0.215 | 14.753 ± 2.932 |
| cuda:0 | Global unweighted | 2 to <4 s | 65 | 12.759 ± 2.791 | 15.412 ± 4.047 |
| cuda:0 | Global unweighted | >=4 s | 27 | 13.082 ± 1.606 | 18.704 ± 4.488 |
| cpu | Global-L1 | <2 s | 28 | 15.993 ± 0.379 | 16.923 ± 0.297 |
| cpu | Global-L1 | 2 to <4 s | 65 | 17.796 ± 0.397 | 19.352 ± 0.776 |
| cpu | Global-L1 | >=4 s | 27 | 20.814 ± 0.574 | 24.450 ± 0.602 |
| cuda:0 | Global-L1 | <2 s | 28 | 10.988 ± 0.298 | 14.385 ± 2.631 |
| cuda:0 | Global-L1 | 2 to <4 s | 65 | 13.052 ± 1.606 | 17.653 ± 5.004 |
| cuda:0 | Global-L1 | >=4 s | 27 | 12.922 ± 0.780 | 16.927 ± 4.301 |
| cpu | Global-SNIP | <2 s | 28 | 16.492 ± 0.350 | 17.454 ± 0.399 |
| cpu | Global-SNIP | 2 to <4 s | 65 | 17.982 ± 0.377 | 19.244 ± 0.613 |
| cpu | Global-SNIP | >=4 s | 27 | 20.945 ± 1.088 | 24.571 ± 0.656 |
| cuda:0 | Global-SNIP | <2 s | 28 | 11.053 ± 0.212 | 13.584 ± 2.760 |
| cuda:0 | Global-SNIP | 2 to <4 s | 65 | 12.746 ± 2.098 | 15.376 ± 4.035 |
| cuda:0 | Global-SNIP | >=4 s | 27 | 13.269 ± 1.206 | 17.673 ± 4.663 |
