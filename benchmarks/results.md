# Cross-validation results

Each dataset has equal weight. AP is minority-class average precision. Each score averages 15 folds per task. See [protocol](README.md).

| dataset | n | p | positives | prevalence |
|---|---:|---:|---:|---:|
| ad_data | 333 | 129 | 91 | 27.3% |
| credit_data | 4454 | 9 | 1254 | 28.2% |
| digits | 1797 | 64 | 180 | 10.0% |
| ecoli | 336 | 7 | 35 | 10.4% |
| glass | 214 | 9 | 29 | 13.6% |
| haberman | 306 | 3 | 81 | 26.5% |
| hpc_data | 4331 | 5 | 259 | 6.0% |
| wdbc | 569 | 30 | 212 | 37.3% |
| winequality-red | 1599 | 11 | 217 | 13.6% |
| winequality-white | 4898 | 11 | 1060 | 21.6% |

## Random forest

### Average precision

| dataset | Original | SMOTE | Subset | LocalRandom | Adaptive |
|---|---:|---:|---:|---:|---:|
| ad_data | 0.6934 | 0.7363 | 0.7193 | 0.7154 | 0.7294 |
| credit_data | 0.5590 | 0.5380 | 0.5436 | 0.5514 | 0.5470 |
| digits | 0.9626 | 0.9718 | 0.9749 | 0.9728 | 0.9735 |
| ecoli | 0.6594 | 0.6434 | 0.6099 | 0.6113 | 0.6144 |
| glass | 0.9268 | 0.9318 | 0.9413 | 0.9421 | 0.9369 |
| haberman | 0.4324 | 0.4185 | 0.4004 | 0.4132 | 0.4150 |
| hpc_data | 0.8065 | 0.7760 | 0.7878 | 0.7897 | 0.7900 |
| wdbc | 0.9840 | 0.9872 | 0.9861 | 0.9860 | 0.9867 |
| winequality-red | 0.5436 | 0.5303 | 0.5340 | 0.5476 | 0.5303 |
| winequality-white | 0.6043 | 0.5961 | 0.6011 | 0.5978 | 0.6030 |
| Mean | 0.7172 | 0.7129 | 0.7098 | 0.7127 | 0.7126 |

### Adaptive minus each comparator in average precision

| Comparator | Mean difference | 95% interval | W/T/L |
|---|---:|---:|---:|
| Original | -0.0046 | [-0.0172, +0.0081] | 4/0/6 |
| SMOTE | -0.0003 | [-0.0078, +0.0058] | 5/0/5 |
| Subset | +0.0028 | [-0.0005, +0.0064] | 7/0/3 |
| LocalRandom | -0.0001 | [-0.0050, +0.0045] | 7/0/3 |

### ROC AUC

| dataset | Original | SMOTE | Subset | LocalRandom | Adaptive |
|---|---:|---:|---:|---:|---:|
| ad_data | 0.8466 | 0.8520 | 0.8563 | 0.8531 | 0.8549 |
| credit_data | 0.7674 | 0.7583 | 0.7611 | 0.7605 | 0.7635 |
| digits | 0.9911 | 0.9905 | 0.9931 | 0.9923 | 0.9928 |
| ecoli | 0.9295 | 0.9284 | 0.9205 | 0.9263 | 0.9285 |
| glass | 0.9645 | 0.9683 | 0.9767 | 0.9807 | 0.9691 |
| haberman | 0.6786 | 0.6793 | 0.6632 | 0.6754 | 0.6666 |
| hpc_data | 0.9507 | 0.9616 | 0.9546 | 0.9602 | 0.9617 |
| wdbc | 0.9871 | 0.9897 | 0.9887 | 0.9885 | 0.9894 |
| winequality-red | 0.8581 | 0.8651 | 0.8606 | 0.8646 | 0.8649 |
| winequality-white | 0.8400 | 0.8433 | 0.8450 | 0.8443 | 0.8455 |
| Mean | 0.8813 | 0.8837 | 0.8820 | 0.8846 | 0.8837 |

## Logistic regression

### Average precision

| dataset | Original | SMOTE | Subset | LocalRandom | Adaptive |
|---|---:|---:|---:|---:|---:|
| ad_data | 0.7935 | 0.7948 | 0.7947 | 0.7889 | 0.7780 |
| credit_data | 0.5646 | 0.5635 | 0.5606 | 0.5620 | 0.5631 |
| digits | 0.9710 | 0.9680 | 0.9661 | 0.9656 | 0.9657 |
| ecoli | 0.6738 | 0.6746 | 0.6581 | 0.6667 | 0.6817 |
| glass | 0.8006 | 0.7895 | 0.7870 | 0.7838 | 0.8089 |
| haberman | 0.4854 | 0.4835 | 0.4836 | 0.4836 | 0.4827 |
| hpc_data | 0.4957 | 0.4041 | 0.4099 | 0.4109 | 0.4064 |
| wdbc | 0.9938 | 0.9935 | 0.9939 | 0.9934 | 0.9932 |
| winequality-red | 0.5036 | 0.5067 | 0.5030 | 0.5053 | 0.5039 |
| winequality-white | 0.5181 | 0.4993 | 0.5011 | 0.5016 | 0.4994 |
| Mean | 0.6800 | 0.6677 | 0.6658 | 0.6662 | 0.6683 |

### Adaptive minus each comparator in average precision

| Comparator | Mean difference | 95% interval | W/T/L |
|---|---:|---:|---:|
| Original | -0.0117 | [-0.0308, +0.0008] | 3/0/7 |
| SMOTE | +0.0005 | [-0.0048, +0.0060] | 4/0/6 |
| Subset | +0.0025 | [-0.0042, +0.0097] | 4/0/6 |
| LocalRandom | +0.0021 | [-0.0033, +0.0088] | 4/0/6 |

### ROC AUC

| dataset | Original | SMOTE | Subset | LocalRandom | Adaptive |
|---|---:|---:|---:|---:|---:|
| ad_data | 0.8866 | 0.8883 | 0.8885 | 0.8836 | 0.8791 |
| credit_data | 0.7630 | 0.7623 | 0.7613 | 0.7614 | 0.7620 |
| digits | 0.9945 | 0.9934 | 0.9935 | 0.9929 | 0.9930 |
| ecoli | 0.9226 | 0.9212 | 0.9174 | 0.9172 | 0.9215 |
| glass | 0.9453 | 0.9505 | 0.9421 | 0.9529 | 0.9604 |
| haberman | 0.6800 | 0.6800 | 0.6812 | 0.6800 | 0.6798 |
| hpc_data | 0.8939 | 0.8858 | 0.8872 | 0.8880 | 0.8865 |
| wdbc | 0.9950 | 0.9946 | 0.9950 | 0.9947 | 0.9945 |
| winequality-red | 0.8685 | 0.8653 | 0.8677 | 0.8679 | 0.8669 |
| winequality-white | 0.7887 | 0.7867 | 0.7864 | 0.7870 | 0.7864 |
| Mean | 0.8738 | 0.8728 | 0.8720 | 0.8726 | 0.8730 |

