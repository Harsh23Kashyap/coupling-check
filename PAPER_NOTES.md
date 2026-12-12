# DP-MERF reading notes

Frederik Harder, Kamil Adamczewski and Mijung Park. *DP-MERF: Differentially Private Mean Embeddings with Random Features for Practical Privacy-preserving Data Generation*. AISTATS2021, PMLR130:1819–1827.

Publisher: https://proceedings.mlr.press/v130/harder21a.html
Main PDF: https://proceedings.mlr.press/v130/harder21a/harder21a.pdf
Supplement: https://proceedings.mlr.press/v130/harder21a/harder21a-supp.pdf
Code: https://github.com/ParkLabML/DP-MERF at e4ae72dfba3941dec2ae3ffa7025afedeeb858cd (MIT, Park Lab ML2023).

## Reading coverage

Both PDFs have11 pages. Main extracted layout text lines1–796 and supplement1–708 were read to EOF, including references, proofs, experiments and detailed tables. Rendered main page6/Figure1, page8/Figure2 and supplement page10/Figure3 were inspected. No figure digitization or independent replication of the published tables was performed. Cited papers were not all read.

Code read in full: top-level README, LICENSE, code_tab/README.md, code_tab/feature.py129lines, code_tab/kernel.py107lines. Partial source reading: code_tab/single_generator_priv_all.py1–215,790–1140; code_tab/util.py1–170. The rest of the training script, dataset loaders, other comparison models and unused utilities are not claimed read. No upstream experiment has been executed yet.

## Mechanism and scope

The core objective releases a Gaussian-perturbed random-feature mean embedding once, then fits a generator without repeatedly accessing private data. The paired cosine/sine feature vector has norm1, allowing replacement sensitivity bounded by2/n. The imbalanced variant additionally releases class weights and composes the two mechanisms. The heterogeneous variant concatenates numeric random features and normalized categorical values, with a bound2sqrt(2)/n. Label conditioning is an outer product with a label feature map.

The paper distinguishes objective approximation error from a generator-quality bound. The stated random-feature/privacy tradeoff does not establish that arbitrary generators recover a joint distribution. Experiments use8 tabular datasets and2 image datasets, average five runs and twelve downstream classifiers. Some table entries are best runs while others are averages; these must not be conflated. Preprocessing, undersampling, model differences and incomplete comparison code limit exact comparisons. NLL on the illustrative Gaussian mixture does not establish mode coverage by itself.

## Question to investigate

The heterogeneous kernel is additive between numeric and categorical blocks. An additive mean embedding identifies the corresponding marginal embeddings (within label when conditioning is used). Its expectation alone cannot distinguish two different couplings with the same marginals. Supplement sectionI argues that the construction does not assume independence; that is distinct from uniquely identifying dependence. A generator architecture may still express or favor a coupling. The proposed diagnostic should test objective identifiability and observed synthesis, not claim that all reported generators necessarily fail.

A concrete construction uses a numeric grid, a binary categorical variable and optional labels. Permuting categorical assignments while preserving numeric and categorical marginals within each label leaves the additive target unchanged but changes joint events. A product kernel can distinguish such couplings under suitable constituent kernels; finite random features remain approximate. Product kernels and interaction features are established techniques, so using them is not a novelty claim.

## Proposed extension, not yet executed

Compare the original additive statistic, a dimension- and sensitivity-matched product statistic, and a mixed statistic with explicit interaction features. First verify the exact ambiguity on a finite domain. Then fit saved finite-support distributions and neural generators under fixed public simulated distributions, with registered matched noise, feature dimension and optimization budgets. Evaluate joint events and downstream tasks, not just marginal fit or the training objective. Include independent-coupling and non-private controls.

No outcome is established yet. A prospective protocol, input freeze, independent checker and first-output preservation are required before execution. Any nominal privacy comparison must state adjacency, dimensions, sensitivity, accounting and composition. Publishing raw values and deterministic experiment seeds is acceptable only because the data are public authored simulations; this portfolio must not claim those artifacts protect real confidential records or constitute a certified private release.
