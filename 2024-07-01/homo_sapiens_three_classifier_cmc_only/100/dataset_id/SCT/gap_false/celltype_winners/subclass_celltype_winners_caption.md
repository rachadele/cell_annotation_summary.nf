**Figure. Which classifier is best for each subclass-level cell type?**

What it is: F1 per cell type for each classifier at cutoff 0 and 100 reference cells per type. Each study counts once (mean over references and query samples); only studies with every classifier are used. Types with no such study are omitted. Intervals are 2.5 to 97.5 percent bootstrap intervals over studies (5000 resamples) and need at least two studies; types with one study show the mean only (open symbols, gray labels), count towards wins and cannot be tested. With two studies the interval spans only the two study values.

How to read it: rows are cell types sorted by the best classifier's F1, with the number of studies in brackets. A star, in the winner's colour, means the best classifier beats the runner-up with a paired interval that excludes zero.

What it shows: of 25 cell types, scVI RF has the highest F1 in 9 (3 significant), scVI kNN has the highest F1 in 6 (2 significant), Seurat has the highest F1 in 10 (2 significant).
