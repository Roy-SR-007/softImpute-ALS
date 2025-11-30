# softImpute-ALS

This repository contains the reproducible `R` code for evaluating the computational and statistical performance of the `softImpute` ([Mazumder et al. 2010](https://www.jmlr.org/papers/v11/mazumder10a.html)) and `softImpute-ALS` ([Hastie et al. 2015](https://www.jmlr.org/papers/v16/hastie15a.html)) algorithms on a representative subset of the [Netflix Prize Dataset](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data), as a part of the coursework for [STAT 616](https://catalog.tamu.edu/graduate/course-descriptions/stat/).

To reproduce the results, clone the repository and install the necessary `R` packages, then run the analysis using [code.R](code.R).


```{bash}
# clone the repository
git clone https://github.com/Roy-SR-007/softImpute-ALS.git
```

```{r}
# package dependencies

install.packages(c(
  "data.table",
  "Matrix",
  "softImpute",
  "ggplot2",
  "dplyr",
  "tibble",
  "ggplot2"
))
```
