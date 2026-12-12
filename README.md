# Coupling Check

**Does matching the columns preserve their relationship?** This project studies additive versus interaction mean embeddings through public authored simulations, motivated by DP-MERF.

- [Interactive query desk](https://harsh23kashyap.github.io/coupling-check/)
- [Prospective protocol](PROTOCOL.md), frozen before registered reconstructions or generator fits
- [First findings and limitations](FINDINGS.md)
- [Paper notes and reading coverage](PAPER_NOTES.md)

## What was done

A 32-state numeric/categorical family has identical marginals and different couplings. Three 128-coordinate, unit-norm representations are tested at matched conservative replacement sensitivity: additive, product and mixed. A strong 32-bin histogram control uses its tighter sensitivity. The experiment includes 648 RFF reconstructions, 216 histogram reconstructions and 24 adapted neural-generator fits.

The primary product-minus-additive TV difference is −0.11168 across eight paired simulation seeds, with registered 95% seed-bootstrap interval [−0.15910, −0.06923]. The histogram control has lower mean TV still: 0.16166 versus product 0.32830. This does not establish a general real-data gain, a novel product-kernel theorem, or superiority over a known-support histogram.

The application lets a reviewer compare all 216 conditions, inspect joint probability grids, ask joint or marginal queries, view all 32 numeric cells, and export a source-bound review. Neural outcomes are restricted to their actual registered condition. It does not extrapolate missing model runs.

## Reproduce the saved-output checks

```sh
python3 -m venv .venv
.venv/bin/pip install numpy==1.26.4
.venv/bin/python study/check.py
.venv/bin/python study/check_report.py
node study/check_site.mjs
python3 check_release.py
python3 -m http.server 4440 --directory website
```

The frozen checker writes its validation report. To preserve original tracked bytes in a review checkout, run it in a temporary copy of `study`, `inputs` and `results`, as CI does. It independently reconstructs feature maps, sampled cohorts, Gaussian scaling, metrics and convex optimality. It does not independently train neural models. The separate `study/check_neural_weights.py` uses the pinned Torch dependency to recreate latent draws and an independent NumPy forward implementation to check all 24 saved models against their saved outputs.

To inspect first results, see `FIRST_RESULTS_SEAL.json`. `FREEZE.json` preserves the prospective protocol, inputs and scripts. `study/run.py` refuses to overwrite first output files. Any new run should use a separate research checkout and remain labeled as a new run.

## Scope and privacy

The data are authored public simulations, not confidential records. Raw means and deterministic seeds are published for reproducibility. The nominal epsilon labels describe individual simulated Gaussian mechanisms using a conservative sufficient calibration, replacement adjacency and fixed public preprocessing. The combined collection is not one differentially private release and does not protect a real person's records.

The known public support, chosen distribution, finite-domain ridge reconstruction, feature normalization and adapted small neural network differ from the paper's original benchmark/training pipeline. Grid snapping is not a continuous-generation fidelity guarantee. Product kernels and interaction features are established methods. An additive statistic may not uniquely identify dependence even though a generator can express or favor a coupling.

## Sources and attribution

Frederik Harder, Kamil Adamczewski and Mijung Park. *DP-MERF: Differentially Private Mean Embeddings with Random Features for Practical Privacy-preserving Data Generation*. AISTATS 2021, PMLR 130:1819–1827. [Paper](https://proceedings.mlr.press/v130/harder21a.html), [supplement](https://proceedings.mlr.press/v130/harder21a/harder21a-supp.pdf).

Original implementation: [ParkLabML/DP-MERF](https://github.com/ParkLabML/DP-MERF), commit `e4ae72dfba3941dec2ae3ffa7025afedeeb858cd`, MIT (Park Lab ML 2023). The external source checkout is not bundled. `study/source_check.py` runs only the inspected `RFF_Gauss` function from a separately acquired checkout at `sources/upstream`; the source file hash is recorded in `inputs/upstream-source.json`. It does not execute the upstream CLI, train its generator, or reproduce its privacy accountant. Preflight max float32-source/float64-authored RFF difference: 6.998e−8.

Bodoni Moda and Chivo are self-hosted under SIL Open Font Licenses, with notices in `website/fonts/`. Research papers and external code retain their authors' rights. See `QA.md` for tested interface behavior and manual gaps. No outreach is sent by this repository.
