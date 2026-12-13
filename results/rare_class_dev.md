# Rare-class analysis (dev)

Recall and F1 are the mean ± std over seeds (`-` for a single seed). Train counts come from the train split. In the int tables, the diagonal cell (`int`) is the number of correct int predictions.

## int at a glance

| source   | method     | setting     |   test int n |          recall |              f1 |   n_seeds |
|:---------|:-----------|:------------|-------------:|----------------:|----------------:|----------:|
| all      | baseline   | allnone     |           17 |      0.0000 ± - |      0.0000 ± - |         1 |
| all      | baseline   | majoritypos |           17 |      0.0000 ± - |      0.0000 ± - |         1 |
| all      | baseline   | random      |           17 |      0.0588 ± - |      0.0465 ± - |         1 |
| all      | llama3-8b  | fewshot5    |           17 |      0.2353 ± - |      0.2963 ± - |         1 |
| all      | llama3-8b  | zeroshot    |           17 |      0.2941 ± - |      0.1724 ± - |         1 |
| all      | llama3-8b  | zeroshot-v1 |           17 |      0.7647 ± - |      0.0498 ± - |         1 |
| all      | pubmedbert | finetune    |           17 | 0.9020 ± 0.0340 | 0.8367 ± 0.0236 |         3 |
| DrugBank | baseline   | allnone     |           17 |      0.0000 ± - |      0.0000 ± - |         1 |
| DrugBank | baseline   | majoritypos |           17 |      0.0000 ± - |      0.0000 ± - |         1 |
| DrugBank | baseline   | random      |           17 |      0.0588 ± - |      0.0488 ± - |         1 |
| DrugBank | llama3-8b  | fewshot5    |           17 |      0.2353 ± - |      0.2963 ± - |         1 |
| DrugBank | llama3-8b  | zeroshot    |           17 |      0.2941 ± - |      0.1852 ± - |         1 |
| DrugBank | llama3-8b  | zeroshot-v1 |           17 |      0.7647 ± - |      0.0579 ± - |         1 |
| DrugBank | pubmedbert | finetune    |           17 | 0.9020 ± 0.0340 | 0.8367 ± 0.0236 |         3 |
| MedLine  | baseline   | allnone     |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | baseline   | majoritypos |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | baseline   | random      |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | llama3-8b  | fewshot5    |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | llama3-8b  | zeroshot    |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | llama3-8b  | zeroshot-v1 |            0 |      0.0000 ± - |      0.0000 ± - |         1 |
| MedLine  | pubmedbert | finetune    |            0 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |         3 |

## All sources

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |      1187 |      4.74 |      132 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | baseline   | random      |      0.0379 ± - |      0.0391 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | llama3-8b  | fewshot5    |      0.9167 ± - |      0.2668 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | llama3-8b  | zeroshot    |      0.8485 ± - |      0.2875 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | llama3-8b  | zeroshot-v1 |      0.9924 ± - |      0.1411 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | pubmedbert | finetune    | 0.8232 ± 0.0766 | 0.8266 ± 0.0596 |         3 |
| effect    |      1518 |      6.06 |      169 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | baseline   | majoritypos |      1.0000 ± - |      0.1160 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | baseline   | random      |      0.0651 ± - |      0.0663 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | llama3-8b  | fewshot5    |      0.7041 ± - |      0.4499 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | llama3-8b  | zeroshot    |      0.6923 ± - |      0.4255 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | llama3-8b  | zeroshot-v1 |      0.3787 ± - |      0.4076 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | pubmedbert | finetune    | 0.8402 ± 0.0102 | 0.8606 ± 0.0060 |         3 |
| advise    |       743 |      2.97 |       83 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       743 |      2.97 |       83 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       743 |      2.97 |       83 | baseline   | random      |      0.0361 ± - |      0.0355 ± - |         1 |
| advise    |       743 |      2.97 |       83 | llama3-8b  | fewshot5    |      0.7470 ± - |      0.3863 ± - |         1 |
| advise    |       743 |      2.97 |       83 | llama3-8b  | zeroshot    |      0.8193 ± - |      0.3778 ± - |         1 |
| advise    |       743 |      2.97 |       83 | llama3-8b  | zeroshot-v1 |      0.6627 ± - |      0.4167 ± - |         1 |
| advise    |       743 |      2.97 |       83 | pubmedbert | finetune    | 0.8594 ± 0.0139 | 0.8152 ± 0.0095 |         3 |
| int       |       171 |      0.68 |       17 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       171 |      0.68 |       17 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       171 |      0.68 |       17 | baseline   | random      |      0.0588 ± - |      0.0465 ± - |         1 |
| int       |       171 |      0.68 |       17 | llama3-8b  | fewshot5    |      0.2353 ± - |      0.2963 ± - |         1 |
| int       |       171 |      0.68 |       17 | llama3-8b  | zeroshot    |      0.2941 ± - |      0.1724 ± - |         1 |
| int       |       171 |      0.68 |       17 | llama3-8b  | zeroshot-v1 |      0.7647 ± - |      0.0498 ± - |         1 |
| int       |       171 |      0.68 |       17 | pubmedbert | finetune    | 0.9020 ± 0.0340 | 0.8367 ± 0.0236 |         3 |
| none      |     21426 |     85.55 |     2345 | baseline   | allnone     |      1.0000 ± - |      0.9212 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | baseline   | random      |      0.8567 ± - |      0.8564 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | llama3-8b  | fewshot5    |      0.5603 ± - |      0.7087 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | llama3-8b  | zeroshot    |      0.5808 ± - |      0.7274 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | llama3-8b  | zeroshot-v1 |      0.0802 ± - |      0.1483 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | pubmedbert | finetune    | 0.9794 ± 0.0005 | 0.9799 ± 0.0021 |         3 |

### Gold int pairs (n=17): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   17.0 |         1 |
| baseline   | majoritypos |         0.0 |     17.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         2.0 |      2.0 |      1.0 |   1.0 |   11.0 |         1 |
| llama3-8b  | fewshot5    |         1.0 |      0.0 |      0.0 |   4.0 |   12.0 |         1 |
| llama3-8b  | zeroshot    |         2.0 |      0.0 |      0.0 |   5.0 |   10.0 |         1 |
| llama3-8b  | zeroshot-v1 |         4.0 |      0.0 |      0.0 |  13.0 |    0.0 |         1 |
| pubmedbert | finetune    |         0.0 |      0.0 |      0.0 |  15.3 |    1.7 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         2.0 |      4.0 |      0.0 |   1.0 |   19.0 |    26.0 |         1 |
| llama3-8b  | fewshot5    |         1.0 |      2.0 |      0.0 |   4.0 |    3.0 |    10.0 |         1 |
| llama3-8b  | zeroshot    |         2.0 |      9.0 |      0.0 |   5.0 |   25.0 |    41.0 |         1 |
| llama3-8b  | zeroshot-v1 |         0.0 |      9.0 |      2.0 |  13.0 |  481.0 |   505.0 |         1 |
| pubmedbert | finetune    |         0.7 |      1.7 |      0.0 |  15.3 |    2.0 |    19.7 |         3 |

## DrugBank

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |      1128 |      4.82 |      129 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | baseline   | random      |      0.0388 ± - |      0.0402 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | llama3-8b  | fewshot5    |      0.9225 ± - |      0.2729 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | llama3-8b  | zeroshot    |      0.8527 ± - |      0.2906 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | llama3-8b  | zeroshot-v1 |      0.9922 ± - |      0.1437 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | pubmedbert | finetune    | 0.8269 ± 0.0716 | 0.8348 ± 0.0583 |         3 |
| effect    |      1373 |      5.86 |      162 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | baseline   | majoritypos |      1.0000 ± - |      0.1178 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | baseline   | random      |      0.0679 ± - |      0.0688 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | llama3-8b  | fewshot5    |      0.7099 ± - |      0.4528 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | llama3-8b  | zeroshot    |      0.7160 ± - |      0.4296 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | llama3-8b  | zeroshot-v1 |      0.3951 ± - |      0.4169 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | pubmedbert | finetune    | 0.8436 ± 0.0071 | 0.8789 ± 0.0038 |         3 |
| advise    |       736 |      3.14 |       82 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       736 |      3.14 |       82 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |       736 |      3.14 |       82 | baseline   | random      |      0.0366 ± - |      0.0361 ± - |         1 |
| advise    |       736 |      3.14 |       82 | llama3-8b  | fewshot5    |      0.7561 ± - |      0.3875 ± - |         1 |
| advise    |       736 |      3.14 |       82 | llama3-8b  | zeroshot    |      0.8293 ± - |      0.3788 ± - |         1 |
| advise    |       736 |      3.14 |       82 | llama3-8b  | zeroshot-v1 |      0.6707 ± - |      0.4183 ± - |         1 |
| advise    |       736 |      3.14 |       82 | pubmedbert | finetune    | 0.8699 ± 0.0141 | 0.8215 ± 0.0069 |         3 |
| int       |       161 |      0.69 |       17 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       161 |      0.69 |       17 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |       161 |      0.69 |       17 | baseline   | random      |      0.0588 ± - |      0.0488 ± - |         1 |
| int       |       161 |      0.69 |       17 | llama3-8b  | fewshot5    |      0.2353 ± - |      0.2963 ± - |         1 |
| int       |       161 |      0.69 |       17 | llama3-8b  | zeroshot    |      0.2941 ± - |      0.1852 ± - |         1 |
| int       |       161 |      0.69 |       17 | llama3-8b  | zeroshot-v1 |      0.7647 ± - |      0.0579 ± - |         1 |
| int       |       161 |      0.69 |       17 | pubmedbert | finetune    | 0.9020 ± 0.0340 | 0.8367 ± 0.0236 |         3 |
| none      |     20017 |     85.49 |     2199 | baseline   | allnone     |      1.0000 ± - |      0.9185 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | baseline   | random      |      0.8522 ± - |      0.8514 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | llama3-8b  | fewshot5    |      0.5480 ± - |      0.6983 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | llama3-8b  | zeroshot    |      0.5612 ± - |      0.7116 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | llama3-8b  | zeroshot-v1 |      0.0809 ± - |      0.1497 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | pubmedbert | finetune    | 0.9820 ± 0.0005 | 0.9812 ± 0.0022 |         3 |

### Gold int pairs (n=17): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   17.0 |         1 |
| baseline   | majoritypos |         0.0 |     17.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         2.0 |      2.0 |      1.0 |   1.0 |   11.0 |         1 |
| llama3-8b  | fewshot5    |         1.0 |      0.0 |      0.0 |   4.0 |   12.0 |         1 |
| llama3-8b  | zeroshot    |         2.0 |      0.0 |      0.0 |   5.0 |   10.0 |         1 |
| llama3-8b  | zeroshot-v1 |         4.0 |      0.0 |      0.0 |  13.0 |    0.0 |         1 |
| pubmedbert | finetune    |         0.0 |      0.0 |      0.0 |  15.3 |    1.7 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         2.0 |      3.0 |      0.0 |   1.0 |   18.0 |    24.0 |         1 |
| llama3-8b  | fewshot5    |         1.0 |      2.0 |      0.0 |   4.0 |    3.0 |    10.0 |         1 |
| llama3-8b  | zeroshot    |         1.0 |      7.0 |      0.0 |   5.0 |   24.0 |    37.0 |         1 |
| llama3-8b  | zeroshot-v1 |         0.0 |      6.0 |      2.0 |  13.0 |  411.0 |   432.0 |         1 |
| pubmedbert | finetune    |         0.7 |      1.7 |      0.0 |  15.3 |    2.0 |    19.7 |         3 |

## MedLine

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method     | setting     |          recall |              f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:-----------|:------------|----------------:|----------------:|----------:|
| mechanism |        59 |      3.62 |        3 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | llama3-8b  | fewshot5    |      0.6667 ± - |      0.1143 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | llama3-8b  | zeroshot    |      0.6667 ± - |      0.1818 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | llama3-8b  | zeroshot-v1 |      1.0000 ± - |      0.0789 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | pubmedbert | finetune    | 0.6667 ± 0.3333 | 0.5278 ± 0.2097 |         3 |
| effect    |       145 |      8.90 |        7 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | baseline   | majoritypos |      1.0000 ± - |      0.0854 ± - |         1 |
| effect    |       145 |      8.90 |        7 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | llama3-8b  | fewshot5    |      0.5714 ± - |      0.3810 ± - |         1 |
| effect    |       145 |      8.90 |        7 | llama3-8b  | zeroshot    |      0.1429 ± - |      0.2000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | llama3-8b  | zeroshot-v1 |      0.0000 ± - |      0.0000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | pubmedbert | finetune    | 0.7619 ± 0.0825 | 0.5624 ± 0.0661 |         3 |
| advise    |         7 |      0.43 |        1 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | llama3-8b  | fewshot5    |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | llama3-8b  | zeroshot    |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | llama3-8b  | zeroshot-v1 |      0.0000 ± - |      0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | pubmedbert | finetune    | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |         3 |
| int       |        10 |      0.61 |        0 | baseline   | allnone     |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | baseline   | random      |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | llama3-8b  | fewshot5    |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | llama3-8b  | zeroshot    |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | llama3-8b  | zeroshot-v1 |      0.0000 ± - |      0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | pubmedbert | finetune    | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |         3 |
| none      |      1409 |     86.44 |      146 | baseline   | allnone     |      1.0000 ± - |      0.9637 ± - |         1 |
| none      |      1409 |     86.44 |      146 | baseline   | majoritypos |      0.0000 ± - |      0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      146 | baseline   | random      |      0.9247 ± - |      0.9310 ± - |         1 |
| none      |      1409 |     86.44 |      146 | llama3-8b  | fewshot5    |      0.7466 ± - |      0.8482 ± - |         1 |
| none      |      1409 |     86.44 |      146 | llama3-8b  | zeroshot    |      0.8767 ± - |      0.9242 ± - |         1 |
| none      |      1409 |     86.44 |      146 | llama3-8b  | zeroshot-v1 |      0.0685 ± - |      0.1274 ± - |         1 |
| none      |      1409 |     86.44 |      146 | pubmedbert | finetune    | 0.9406 ± 0.0079 | 0.9593 ± 0.0054 |         3 |

### Gold int pairs (n=0): predicted label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline   | random      |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| llama3-8b  | zeroshot    |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| llama3-8b  | zeroshot-v1 |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| pubmedbert | finetune    |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         3 |

### Pairs predicted as int: gold label, mean count over seeds

| method     | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:-----------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline   | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline   | random      |         0.0 |      1.0 |      0.0 |   0.0 |    1.0 |     2.0 |         1 |
| llama3-8b  | fewshot5    |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| llama3-8b  | zeroshot    |         1.0 |      2.0 |      0.0 |   0.0 |    1.0 |     4.0 |         1 |
| llama3-8b  | zeroshot-v1 |         0.0 |      3.0 |      0.0 |   0.0 |   70.0 |    73.0 |         1 |
| pubmedbert | finetune    |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         3 |
