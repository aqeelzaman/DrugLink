| method_a   | setting_a   | method_b   | setting_b   |   n_comparisons |   n_significant |   n_significant_holm |   max_p_holm |
|:-----------|:------------|:-----------|:------------|----------------:|----------------:|---------------------:|-------------:|
| baseline   | allnone     | baseline   | majoritypos |               1 |               1 |                    1 |            0 |
| baseline   | allnone     | baseline   | random      |               1 |               1 |                    1 |    6.36e-134 |
| baseline   | allnone     | llama3-8b  | fewshot5    |               1 |               1 |                    1 |    1.89e-186 |
| baseline   | allnone     | llama3-8b  | zeroshot    |               1 |               1 |                    1 |    2.91e-184 |
| baseline   | allnone     | pubmedbert | finetune    |               3 |               3 |                    3 |    6.77e-125 |
| baseline   | majoritypos | baseline   | random      |               1 |               1 |                    1 |            0 |
| baseline   | majoritypos | llama3-8b  | fewshot5    |               1 |               1 |                    1 |            0 |
| baseline   | majoritypos | llama3-8b  | zeroshot    |               1 |               1 |                    1 |            0 |
| baseline   | majoritypos | pubmedbert | finetune    |               3 |               3 |                    3 |            0 |
| baseline   | random      | llama3-8b  | fewshot5    |               1 |               1 |                    1 |     7.46e-65 |
| baseline   | random      | llama3-8b  | zeroshot    |               1 |               1 |                    1 |     1.94e-61 |
| baseline   | random      | pubmedbert | finetune    |               3 |               3 |                    3 |    5.71e-270 |
| llama3-8b  | fewshot5    | llama3-8b  | zeroshot    |               1 |               0 |                    0 |       0.0763 |
| llama3-8b  | fewshot5    | pubmedbert | finetune    |               3 |               3 |                    3 |            0 |
| llama3-8b  | zeroshot    | pubmedbert | finetune    |               3 |               3 |                    3 |            0 |
