| method     | setting     | source   |   n_positive |        micro_f1 |    detection_f1 |   type_accuracy |   n_seeds |
|:-----------|:------------|:---------|-------------:|----------------:|----------------:|----------------:|----------:|
| baseline   | allnone     | all      |          401 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | all      |          401 |      0.1074 ± - |      0.2548 ± - |      0.4214 ± - |         1 |
| baseline   | random      | all      |          401 |      0.0500 ± - |      0.1575 ± - |      0.3175 ± - |         1 |
| llama3-8b  | fewshot5    | all      |          401 |      0.3430 ± - |      0.3946 ± - |      0.8693 ± - |         1 |
| llama3-8b  | zeroshot    | all      |          401 |      0.3457 ± - |      0.4156 ± - |      0.8320 ± - |         1 |
| llama3-8b  | zeroshot-v1 | all      |          401 |      0.1779 ± - |      0.2699 ± - |      0.6591 ± - |         1 |
| pubmedbert | finetune    | all      |          401 | 0.8386 ± 0.0219 | 0.8826 ± 0.0140 | 0.9501 ± 0.0100 |         3 |
| baseline   | allnone     | DrugBank |          390 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | DrugBank |          390 |      0.1088 ± - |      0.2618 ± - |      0.4154 ± - |         1 |
| baseline   | random      | DrugBank |          390 |      0.0515 ± - |      0.1572 ± - |      0.3279 ± - |         1 |
| llama3-8b  | fewshot5    | DrugBank |          390 |      0.3474 ± - |      0.3972 ± - |      0.8746 ± - |         1 |
| llama3-8b  | zeroshot    | DrugBank |          390 |      0.3497 ± - |      0.4152 ± - |      0.8423 ± - |         1 |
| llama3-8b  | zeroshot-v1 | DrugBank |          390 |      0.1857 ± - |      0.2779 ± - |      0.6684 ± - |         1 |
| pubmedbert | finetune    | DrugBank |          390 | 0.8497 ± 0.0210 | 0.8935 ± 0.0138 | 0.9509 ± 0.0098 |         3 |
| baseline   | allnone     | MedLine  |           11 |      0.0000 ± - |      0.0000 ± - |           - ± - |         1 |
| baseline   | majoritypos | MedLine  |           11 |      0.0833 ± - |      0.1310 ± - |      0.6364 ± - |         1 |
| baseline   | random      | MedLine  |           11 |      0.0000 ± - |      0.1667 ± - |      0.0000 ± - |         1 |
| llama3-8b  | fewshot5    | MedLine  |           11 |      0.2105 ± - |      0.3158 ± - |      0.6667 ± - |         1 |
| llama3-8b  | zeroshot    | MedLine  |           11 |      0.1622 ± - |      0.4324 ± - |      0.3750 ± - |         1 |
| llama3-8b  | zeroshot-v1 | MedLine  |           11 |      0.0382 ± - |      0.1274 ± - |      0.3000 ± - |         1 |
| pubmedbert | finetune    | MedLine  |           11 | 0.5282 ± 0.0586 | 0.5777 ± 0.0568 | 0.9153 ± 0.0750 |         3 |
