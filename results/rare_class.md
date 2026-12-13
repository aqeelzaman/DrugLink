# Rare-class analysis (test)

Recall and F1 are the mean ± std over seeds (`-` for a single seed). Train counts come from the train split. In the int tables, the diagonal cell (`int`) is the number of correct int predictions.

## int at a glance

| source   | method     | setting     |   test int n |          recall |              f1 |   n_seeds |
|:---------|:-----------|:------------|-------------:|----------------:|----------------:|----------:|
| all      | baseline   | allnone     |           96 |      0.0000 ± - |      0.0000 ± - |         1 |
| all      | baseline   | majoritypos |           96 |      0.0000 ± - |      0.0000 ± - |         1 |
| all      | baseline   | random      |           96 |      0.0000 ± - |      0.0000 ± - |         1 |
| all      | llama3-8b  | fewshot5    |           96 |      0.0208 ± - |      0.0385 ± - |         1 |
| all      | llama3-8b  | zeroshot    |           96 |      0.0417 ± - |      0.0476 ± - |         1 |
| all      | pubmedbert | finetune    |           96 | 0.4792 ± 0.0208 | 0.5821 ± 0.0156 |         3 |
| DrugBank | baseline   | allnone     |           94 |      0.0000 ± - |      0.0000 ± - |         1 |
| DrugBank | baseline   | majoritypos |           94 |      0.0000 ± - |      0.0000 ± - |         1 |
| DrugBank | baseline   | random      |           94 |      0.0000 ± - |      0.0000 ± - |         1 |
| DrugBank | llama3-8b  | fewshot5    |           94 |      0.0213 ± - |      0.0396 ± - |         1 |
| DrugBank | llama3-8b  | zeroshot    |           94 |      0.0319 ± - |      0.0426 ± - |         1 |
| DrugBank | pubmedbert | finetune    |           94 | 0.4787 ± 0.0213 | 0.5999 ± 0.0199 |         3 |
| MedLine  | baseline   | allnone     |            2 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | baseline   | majoritypos |            2 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | baseline   | random      |            2 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | llama3-8b  | fewshot5    |            2 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | llama3-8b  | zeroshot    |            2 |      0.5000 ± - |      0.0741 ± - |         1 |
| MedLine  | pubmedbert | finetune    |            2 | 0.5000 ± 0.0000 | 0.2526 ± 0.0318 |         3 |

## All sources

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |      1187 |      4.74 |      302 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | baseline   | random      |      0.0430 ± - |      0.0459 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | llama3-8b  | fewshot5    |      0.8675 ± - |      0.3251 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | llama3-8b  | zeroshot    |      0.8212 ± - |      0.3001 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | pubmedbert | finetune    | 0.8389 ± 0.0116 | 0.8506 ± 0.0058 |         3 |
| effect    |      1518 |      6.06 |      360 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | baseline   | majoritypos |      1.0000 ± - |      0.1185 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | baseline   | random      |      0.0361 ± - |      0.0367 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | llama3-8b  | fewshot5    |      0.7750 ± - |      0.3563 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | llama3-8b  | zeroshot    |      0.6750 ± - |      0.3657 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | pubmedbert | finetune    | 0.8509 ± 0.0105 | 0.8239 ± 0.0060 |         3 |
| advise    |       743 |      2.97 |      221 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       743 |      2.97 |      221 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       743 |      2.97 |      221 | baseline   | random      |      0.0362 ± - |      0.0408 ± - |         1 |
| advise    |       743 |      2.97 |      221 | llama3-8b  | fewshot5    |      0.7964 ± - |      0.4161 ± - |         1 |
| advise    |       743 |      2.97 |      221 | llama3-8b  | zeroshot    |      0.8462 ± - |      0.4198 ± - |         1 |
| advise    |       743 |      2.97 |      221 | pubmedbert | finetune    | 0.8989 ± 0.0379 | 0.8980 ± 0.0129 |         3 |
| int       |       171 |      0.68 |       96 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       171 |      0.68 |       96 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       171 |      0.68 |       96 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       171 |      0.68 |       96 | llama3-8b  | fewshot5    |      0.0208 ± - |      0.0385 ± - |         1 |
| int       |       171 |      0.68 |       96 | llama3-8b  | zeroshot    |      0.0417 ± - |      0.0476 ± - |         1 |
| int       |       171 |      0.68 |       96 | pubmedbert | finetune    | 0.4792 ± 0.0208 | 0.5821 ± 0.0156 |         3 |
| none      |     21426 |     85.55 |     4737 | baseline   | allnone     |      1.0000 ± - |      0.9063 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | baseline   | random      |      0.8505 ± - |      0.8375 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | llama3-8b  | fewshot5    |      0.5075 ± - |      0.6583 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | llama3-8b  | zeroshot    |      0.5237 ± - |      0.6714 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | pubmedbert | finetune    | 0.9827 ± 0.0026 | 0.9808 ± 0.0009 |         3 |

### Gold int pairs (n=96): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   96.0 |         1 |
| baseline   | majoritypos |         0.0 |     96.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         3.0 |      4.0 |      4.0 |   0.0 |   85.0 |         1 |
| llama3-8b  | fewshot5    |         3.0 |      5.0 |      5.0 |   2.0 |   81.0 |         1 |
| llama3-8b  | zeroshot    |         9.0 |      2.0 |     11.0 |   4.0 |   70.0 |         1 |
| pubmedbert | finetune    |         2.0 |     38.0 |      0.0 |  46.0 |   10.0 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         4.0 |      2.0 |      1.0 |   0.0 |   40.0 |    47.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      0.0 |      0.0 |   2.0 |    6.0 |     8.0 |         1 |
| llama3-8b  | zeroshot    |         9.0 |     14.0 |      0.0 |   4.0 |   45.0 |    72.0 |         1 |
| pubmedbert | finetune    |         7.0 |      0.3 |      2.0 |  46.0 |    6.7 |    62.0 |         3 |

## DrugBank

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |      1128 |      4.82 |      278 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | baseline   | random      |      0.0432 ± - |      0.0458 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | llama3-8b  | fewshot5    |      0.8777 ± - |      0.3211 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | llama3-8b  | zeroshot    |      0.8453 ± - |      0.2994 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | pubmedbert | finetune    | 0.8609 ± 0.0145 | 0.8671 ± 0.0034 |         3 |
| effect    |      1373 |      5.86 |      298 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | baseline   | majoritypos |      1.0000 ± - |      0.1071 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | baseline   | random      |      0.0369 ± - |      0.0356 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | llama3-8b  | fewshot5    |      0.7886 ± - |      0.3461 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | llama3-8b  | zeroshot    |      0.6980 ± - |      0.3621 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | pubmedbert | finetune    | 0.8758 ± 0.0146 | 0.8325 ± 0.0068 |         3 |
| advise    |       736 |      3.14 |      214 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       736 |      3.14 |      214 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       736 |      3.14 |      214 | baseline   | random      |      0.0327 ± - |      0.0374 ± - |         1 |
| advise    |       736 |      3.14 |      214 | llama3-8b  | fewshot5    |      0.7897 ± - |      0.4097 ± - |         1 |
| advise    |       736 |      3.14 |      214 | llama3-8b  | zeroshot    |      0.8411 ± - |      0.4147 ± - |         1 |
| advise    |       736 |      3.14 |      214 | pubmedbert | finetune    | 0.9143 ± 0.0392 | 0.9056 ± 0.0118 |         3 |
| int       |       161 |      0.69 |       94 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       161 |      0.69 |       94 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       161 |      0.69 |       94 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       161 |      0.69 |       94 | llama3-8b  | fewshot5    |      0.0213 ± - |      0.0396 ± - |         1 |
| int       |       161 |      0.69 |       94 | llama3-8b  | zeroshot    |      0.0319 ± - |      0.0426 ± - |         1 |
| int       |       161 |      0.69 |       94 | pubmedbert | finetune    | 0.4787 ± 0.0213 | 0.5999 ± 0.0199 |         3 |
| none      |     20017 |     85.49 |     4381 | baseline   | allnone     |      1.0000 ± - |      0.9084 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | baseline   | random      |      0.8505 ± - |      0.8396 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | llama3-8b  | fewshot5    |      0.5017 ± - |      0.6536 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | llama3-8b  | zeroshot    |      0.5175 ± - |      0.6666 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | pubmedbert | finetune    | 0.9844 ± 0.0021 | 0.9836 ± 0.0011 |         3 |

### Gold int pairs (n=94): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   94.0 |         1 |
| baseline   | majoritypos |         0.0 |     94.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         3.0 |      4.0 |      4.0 |   0.0 |   83.0 |         1 |
| llama3-8b  | fewshot5    |         3.0 |      4.0 |      5.0 |   2.0 |   80.0 |         1 |
| llama3-8b  | zeroshot    |         9.0 |      2.0 |     11.0 |   3.0 |   69.0 |         1 |
| pubmedbert | finetune    |         2.0 |     37.0 |      0.0 |  45.0 |   10.0 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         4.0 |      2.0 |      1.0 |   0.0 |   37.0 |    44.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      0.0 |      0.0 |   2.0 |    5.0 |     7.0 |         1 |
| llama3-8b  | zeroshot    |         3.0 |      8.0 |      0.0 |   3.0 |   33.0 |    47.0 |         1 |
| pubmedbert | finetune    |         5.7 |      0.0 |      2.0 |  45.0 |    3.3 |    56.0 |         3 |

## MedLine

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |        59 |      3.62 |       24 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | baseline   | random      |      0.0417 ± - |      0.0465 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | llama3-8b  | fewshot5    |      0.7500 ± - |      0.3913 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | llama3-8b  | zeroshot    |      0.5417 ± - |      0.3133 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | pubmedbert | finetune    | 0.5833 ± 0.0722 | 0.6401 ± 0.0615 |         3 |
| effect    |       145 |      8.90 |       62 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |       145 |      8.90 |       62 | baseline   | majoritypos |      1.0000 ± - |      0.2417 ± - |         1 |
| effect    |       145 |      8.90 |       62 | baseline   | random      |      0.0323 ± - |      0.0440 ± - |         1 |
| effect    |       145 |      8.90 |       62 | llama3-8b  | fewshot5    |      0.7097 ± - |      0.4231 ± - |         1 |
| effect    |       145 |      8.90 |       62 | llama3-8b  | zeroshot    |      0.5645 ± - |      0.3889 ± - |         1 |
| effect    |       145 |      8.90 |       62 | pubmedbert | finetune    | 0.7312 ± 0.0093 | 0.7775 ± 0.0254 |         3 |
| advise    |         7 |      0.43 |        7 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        7 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        7 | baseline   | random      |      0.1429 ± - |      0.1111 ± - |         1 |
| advise    |         7 |      0.43 |        7 | llama3-8b  | fewshot5    |      1.0000 ± - |      0.6667 ± - |         1 |
| advise    |         7 |      0.43 |        7 | llama3-8b  | zeroshot    |      1.0000 ± - |      0.6087 ± - |         1 |
| advise    |         7 |      0.43 |        7 | pubmedbert | finetune    | 0.4286 ± 0.0000 | 0.5818 ± 0.0315 |         3 |
| int       |        10 |      0.61 |        2 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | llama3-8b  | fewshot5    |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | llama3-8b  | zeroshot    |      0.5000 ± - |      0.0741 ± - |         1 |
| int       |        10 |      0.61 |        2 | pubmedbert | finetune    | 0.5000 ± 0.0000 | 0.2526 ± 0.0318 |         3 |
| none      |      1409 |     86.44 |      356 | baseline   | allnone     |      1.0000 ± - |      0.8823 ± - |         1 |
| none      |      1409 |     86.44 |      356 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      356 | baseline   | random      |      0.8511 ± - |      0.8134 ± - |         1 |
| none      |      1409 |     86.44 |      356 | llama3-8b  | fewshot5    |      0.5787 ± - |      0.7128 ± - |         1 |
| none      |      1409 |     86.44 |      356 | llama3-8b  | zeroshot    |      0.6011 ± - |      0.7267 ± - |         1 |
| none      |      1409 |     86.44 |      356 | pubmedbert | finetune    | 0.9616 ± 0.0081 | 0.9465 ± 0.0044 |         3 |

### Gold int pairs (n=2): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    2.0 |         1 |
| baseline   | majoritypos |         0.0 |      2.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         0.0 |      0.0 |      0.0 |   0.0 |    2.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      1.0 |      0.0 |   0.0 |    1.0 |         1 |
| llama3-8b  | zeroshot    |         0.0 |      0.0 |      0.0 |   1.0 |    1.0 |         1 |
| pubmedbert | finetune    |         0.0 |      1.0 |      0.0 |   1.0 |    0.0 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         0.0 |      0.0 |      0.0 |   0.0 |    3.0 |     3.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      0.0 |      0.0 |   0.0 |    1.0 |     1.0 |         1 |
| llama3-8b  | zeroshot    |         6.0 |      6.0 |      0.0 |   1.0 |   12.0 |    25.0 |         1 |
| pubmedbert | finetune    |         1.3 |      0.3 |      0.0 |   1.0 |    3.3 |     6.0 |         3 |
