| method     | setting     |   seed |   micro_f1 |   ci_low |   ci_high |
|:-----------|:------------|-------:|-----------:|---------:|----------:|
| baseline   | allnone     |      0 |     0.0000 |   0.0000 |    0.0000 |
| baseline   | majoritypos |      0 |     0.1075 |   0.0973 |    0.1181 |
| baseline   | random      |     42 |     0.0375 |   0.0258 |    0.0503 |
| llama3-8b  | fewshot5    |      0 |     0.3484 |   0.3297 |    0.3670 |
| llama3-8b  | zeroshot    |      0 |     0.3375 |   0.3188 |    0.3564 |
| pubmedbert | finetune    |      1 |     0.8307 |   0.8100 |    0.8510 |
| pubmedbert | finetune    |      2 |     0.8279 |   0.8062 |    0.8484 |
| pubmedbert | finetune    |      3 |     0.8294 |   0.8077 |    0.8496 |
