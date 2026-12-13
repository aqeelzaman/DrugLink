| method_a   | setting_a   | method_b   | setting_b   |   n_comparisons |   n_significant |   n_significant_holm |   max_p_holm |
|:-----------|:------------|:-----------|:------------|----------------:|----------------:|---------------------:|-------------:|
| baseline   | allnone     | baseline   | majoritypos |               1 |               1 |                    1 |       0.0025 |
| baseline   | allnone     | baseline   | random      |               1 |               1 |                    1 |       0.0025 |
| baseline   | allnone     | llama3-8b  | fewshot5    |               1 |               1 |                    1 |       0.0025 |
| baseline   | allnone     | llama3-8b  | zeroshot    |               1 |               1 |                    1 |       0.0025 |
| baseline   | allnone     | pubmedbert | finetune    |               3 |               3 |                    3 |       0.0025 |
| baseline   | majoritypos | baseline   | random      |               1 |               1 |                    1 |       0.0025 |
| baseline   | majoritypos | llama3-8b  | fewshot5    |               1 |               1 |                    1 |       0.0025 |
| baseline   | majoritypos | llama3-8b  | zeroshot    |               1 |               1 |                    1 |       0.0025 |
| baseline   | majoritypos | pubmedbert | finetune    |               3 |               3 |                    3 |       0.0025 |
| baseline   | random      | llama3-8b  | fewshot5    |               1 |               1 |                    1 |       0.0025 |
| baseline   | random      | llama3-8b  | zeroshot    |               1 |               1 |                    1 |       0.0025 |
| baseline   | random      | pubmedbert | finetune    |               3 |               3 |                    3 |       0.0025 |
| llama3-8b  | fewshot5    | llama3-8b  | zeroshot    |               1 |               1 |                    1 |       0.0243 |
| llama3-8b  | fewshot5    | pubmedbert | finetune    |               3 |               3 |                    3 |       0.0025 |
| llama3-8b  | zeroshot    | pubmedbert | finetune    |               3 |               3 |                    3 |       0.0025 |
