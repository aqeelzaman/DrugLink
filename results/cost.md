| method     | setting     |   train_time_sec |   infer_time_sec |   gpu_hours |   cost_usd |   infer_sec_per_1k |   n_runs | hardware   |
|:-----------|:------------|-----------------:|-----------------:|------------:|-----------:|-------------------:|---------:|:-----------|
| baseline   | allnone     |           0.0000 |           0.0000 |      0.0000 |     0.0000 |             0.0000 |        1 | cpu        |
| baseline   | majoritypos |           0.0000 |           0.0000 |      0.0000 |     0.0000 |             0.0000 |        1 | cpu        |
| baseline   | random      |           0.0000 |           0.0000 |      0.0000 |     0.0000 |             0.0000 |        1 | cpu        |
| llama3-8b  | fewshot5    |           0.0000 |        4380.0000 |      1.2167 |     0.0000 |           766.2701 |        1 | 1x T4 16GB |
| llama3-8b  | zeroshot    |           0.0000 |        2212.0000 |      0.6144 |     0.0000 |           386.9839 |        1 | 1x T4 16GB |
| pubmedbert | finetune    |         964.0740 |           6.8720 |      0.2697 |     0.0000 |             1.2022 |        3 | 1x T4 16GB |
