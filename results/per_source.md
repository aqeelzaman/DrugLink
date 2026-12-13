| method     | setting     | source   |   n_positive |        micro_f1 |    detection_f1 |   type_accuracy |   n_seeds |
|:-----------|:------------|:---------|-------------:|----------------:|----------------:|----------------:|----------:|
| baseline   | allnone     | all      |          979 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | all      |          979 |      0.1075 ± - |      0.2925 ± - |      0.3677 ± - |         1 |
| baseline   | random      | all      |          979 |      0.0375 ± - |      0.1369 ± - |      0.2742 ± - |         1 |
| llama3-8b  | fewshot5    | all      |          979 |      0.3484 ± - |      0.3953 ± - |      0.8811 ± - |         1 |
| llama3-8b  | zeroshot    | all      |          979 |      0.3375 ± - |      0.3989 ± - |      0.8462 ± - |         1 |
| pubmedbert | finetune    | all      |          979 | 0.8293 ± 0.0014 | 0.9060 ± 0.0052 | 0.9154 ± 0.0060 |         3 |
| baseline   | allnone     | DrugBank |          884 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | DrugBank |          884 |      0.0969 ± - |      0.2875 ± - |      0.3371 ± - |         1 |
| baseline   | random      | DrugBank |          884 |      0.0363 ± - |      0.1391 ± - |      0.2609 ± - |         1 |
| llama3-8b  | fewshot5    | DrugBank |          884 |      0.3417 ± - |      0.3875 ± - |      0.8820 ± - |         1 |
| llama3-8b  | zeroshot    | DrugBank |          884 |      0.3358 ± - |      0.3916 ± - |      0.8575 ± - |         1 |
| pubmedbert | finetune    | DrugBank |          884 | 0.8415 ± 0.0038 | 0.9184 ± 0.0066 | 0.9164 ± 0.0067 |         3 |
| baseline   | allnone     | MedLine  |           95 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | MedLine  |           95 |      0.2271 ± - |      0.3480 ± - |      0.6526 ± - |         1 |
| baseline   | random      | MedLine  |           95 |      0.0510 ± - |      0.1146 ± - |      0.4444 ± - |         1 |
| llama3-8b  | fewshot5    | MedLine  |           95 |      0.4259 ± - |      0.4877 ± - |      0.8734 ± - |         1 |
| llama3-8b  | zeroshot    | MedLine  |           95 |      0.3578 ± - |      0.4856 ± - |      0.7368 ± - |         1 |
| pubmedbert | finetune    | MedLine  |           95 | 0.7092 ± 0.0252 | 0.7837 ± 0.0143 | 0.9048 ± 0.0165 |         3 |
