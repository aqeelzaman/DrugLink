| method     | setting     |   seed |   micro_f1 |   ci_low |   ci_high |
|:-----------|:------------|-------:|-----------:|---------:|----------:|
| baseline   | allnone     |      0 |     0.0000 |   0.0000 |    0.0000 |
| baseline   | majoritypos |      0 |     0.1074 |   0.0927 |    0.1225 |
| baseline   | random      |     42 |     0.0500 |   0.0300 |    0.0722 |
| llama3-8b  | fewshot5    |      0 |     0.3430 |   0.3146 |    0.3710 |
| llama3-8b  | zeroshot    |      0 |     0.3457 |   0.3169 |    0.3743 |
| llama3-8b  | zeroshot-v1 |      0 |     0.1779 |   0.1597 |    0.1968 |
| pubmedbert | finetune    |      1 |     0.8540 |   0.8249 |    0.8810 |
| pubmedbert | finetune    |      2 |     0.8483 |   0.8182 |    0.8767 |
| pubmedbert | finetune    |      3 |     0.8136 |   0.7803 |    0.8450 |
