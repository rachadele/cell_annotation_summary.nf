**Figure. Which classifier config gives the best annotation accuracy?**

What it is: for every config (method x reference x cutoff, subsample_ref 100), the mean subclass macro f1 across 9 studies that have a result in all 99 configs (0 of 9 studies dropped for missing configs). Each study counts once (mean over its query samples). Intervals are 2.5 to 97.5 percent bootstrap intervals over studies (2000 resamples; the same studies are used for every config so comparisons are paired). Panel B averages the study-centred score by method, reference and cutoff.

How to read it: configs are ordered best at the top; a black ring marks configs whose paired difference from the best config has an interval including zero, so they cannot be told apart from it.

What it shows: the best config is `seurat|WT-DSADAS|0` (mean 0.861, interval 0.766 to 0.938); 8 of 99 configs (including itself) cannot be distinguished from it. The spread between best and worst is 0.621.
