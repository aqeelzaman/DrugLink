# Rare-class analysis (dev)

Recall and F1 are the mean ± std over seeds (`-` for a single seed). Train counts come from the train split. In the int tables, the diagonal cell (`int`) is the number of correct int predictions.

## int at a glance

| source   | method   | setting     |   test int n |     recall |         f1 |   n_seeds |
|:---------|:---------|:------------|-------------:|-----------:|-----------:|----------:|
| all      | baseline | allnone     |           17 | 0.0000 ± - | 0.0000 ± - |         1 |
| all      | baseline | majoritypos |           17 | 0.0000 ± - | 0.0000 ± - |         1 |
| all      | baseline | random      |           17 | 0.0588 ± - | 0.0465 ± - |         1 |
| DrugBank | baseline | allnone     |           17 | 0.0000 ± - | 0.0000 ± - |         1 |
| DrugBank | baseline | majoritypos |           17 | 0.0000 ± - | 0.0000 ± - |         1 |
| DrugBank | baseline | random      |           17 | 0.0588 ± - | 0.0488 ± - |         1 |
| MedLine  | baseline | allnone     |            0 | 0.0000 ± - | 0.0000 ± - |         1 |
| MedLine  | baseline | majoritypos |            0 | 0.0000 ± - | 0.0000 ± - |         1 |
| MedLine  | baseline | random      |            0 | 0.0000 ± - | 0.0000 ± - |         1 |

## All sources

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |      1187 |      4.74 |      132 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      132 | baseline | random      | 0.0379 ± - | 0.0391 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | baseline | majoritypos | 1.0000 ± - | 0.1160 ± - |         1 |
| effect    |      1518 |      6.06 |      169 | baseline | random      | 0.0651 ± - | 0.0663 ± - |         1 |
| advise    |       743 |      2.97 |       83 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       743 |      2.97 |       83 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       743 |      2.97 |       83 | baseline | random      | 0.0361 ± - | 0.0355 ± - |         1 |
| int       |       171 |      0.68 |       17 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       171 |      0.68 |       17 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       171 |      0.68 |       17 | baseline | random      | 0.0588 ± - | 0.0465 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | baseline | allnone     | 1.0000 ± - | 0.9212 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     21426 |     85.55 |     2345 | baseline | random      | 0.8567 ± - | 0.8564 ± - |         1 |

### Gold int pairs (n=17): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   17.0 |         1 |
| baseline | majoritypos |         0.0 |     17.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         2.0 |      2.0 |      1.0 |   1.0 |   11.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         2.0 |      4.0 |      0.0 |   1.0 |   19.0 |    26.0 |         1 |

## DrugBank

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |      1128 |      4.82 |      129 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      129 | baseline | random      | 0.0388 ± - | 0.0402 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | baseline | majoritypos | 1.0000 ± - | 0.1178 ± - |         1 |
| effect    |      1373 |      5.86 |      162 | baseline | random      | 0.0679 ± - | 0.0688 ± - |         1 |
| advise    |       736 |      3.14 |       82 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       736 |      3.14 |       82 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       736 |      3.14 |       82 | baseline | random      | 0.0366 ± - | 0.0361 ± - |         1 |
| int       |       161 |      0.69 |       17 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       161 |      0.69 |       17 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       161 |      0.69 |       17 | baseline | random      | 0.0588 ± - | 0.0488 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | baseline | allnone     | 1.0000 ± - | 0.9185 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     20017 |     85.49 |     2199 | baseline | random      | 0.8522 ± - | 0.8514 ± - |         1 |

### Gold int pairs (n=17): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   17.0 |         1 |
| baseline | majoritypos |         0.0 |     17.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         2.0 |      2.0 |      1.0 |   1.0 |   11.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         2.0 |      3.0 |      0.0 |   1.0 |   18.0 |    24.0 |         1 |

## MedLine

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |        59 |      3.62 |        3 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |        3 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |       145 |      8.90 |        7 | baseline | majoritypos | 1.0000 ± - | 0.0854 ± - |         1 |
| effect    |       145 |      8.90 |        7 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        1 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |        10 |      0.61 |        0 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      146 | baseline | allnone     | 1.0000 ± - | 0.9637 ± - |         1 |
| none      |      1409 |     86.44 |      146 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      146 | baseline | random      | 0.9247 ± - | 0.9310 ± - |         1 |

### Gold int pairs (n=0): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         0.0 |      1.0 |      0.0 |   0.0 |    1.0 |     2.0 |         1 |
