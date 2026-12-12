# Coupling Check — prospective protocol

State: frozen before any experiment output. This is an authored finite-domain and small-generator diagnostic motivated by DP-MERF, not a reproduction of its benchmark or a new product-kernel theorem.

## Question

Can a dimension- and sensitivity-matched interaction mean embedding preserve numeric/categorical dependence that an additive embedding cannot identify from its expectation alone? Distinguish representation identifiability, finite-sample/noisy reconstruction and optimization. A generator may express dependence even if its loss does not uniquely identify it.

## Public authored population and inputs

The public domain is32 states: two numeric coordinates on {0.125,0.375,0.625,0.875} and one binary categorical variable. Let h(x) = sign(x1−0.5)sign(x2−0.5). Population probability for state(x,c) is [1+rho*h(x)*(2c−1)]/32. Use rho in {−0.8,0,0.8}. Every population has uniform numeric-grid and balanced categorical marginals; its joint coupling changes. Category is an input-variable block, not an additional task label. This experiment does not reproduce the source's separate label-conditioning/class-count mechanism.

Training sample sizes n={128,512,2048}; seeds0..7. Sample original public support indices with NumPy default_rng(20261212+10000*seed+100*n+rhoIndex). Keep the same sample for all representations and budgets. No data-dependent bandwidth or preprocessing. Kernel length scale0.25 fixed publicly. Input generation and hashes must be saved before fitting.

## Three matched random-feature mechanisms

All release128 coordinates and have feature norm1 on the public domain, with a common conservative replacement sensitivity2/n.

- **Additive:** paired cosine/sine numeric RFF126 plus binary one-hot2, with weights sqrt(2/3),sqrt(1/3). This equals the paper/source concatenation (RFF,onehot/sqrt2) divided by sqrt(1.5) on this single one-hot categorical domain. It is a documented public-domain normalization, not the unchanged general heterogeneous sensitivity bound.
- **Product:** numeric RFF64 tensor binary one-hot2,128 coordinates. Existing product-kernel control, no novelty claim.
- **Mixed:** concatenate, with weight1/sqrt2 each, additive64(RFF62+onehot2) and product64(RFF32×onehot2),128 coordinates. This is a fixed equal mixture, not tuned on outcomes.

Numeric RFF uses paired cosine/sine and Gaussian frequencies. For seed s, use a fixed64×2 frequency array from default_rng(700000+s), divided by0.25. Each map uses its required leading frequencies. Mixed-product uses an independent16×2 array from default_rng(800000+s), divided by0.25. Features are evaluated in float64; any original source RFF float32 comparison is a separate diagnostic, not exact numerical reproduction.

For nominal epsilon={0.3,1,infinity}, delta=1e−6, use the classical Gaussian sufficient multiplier sigma=sqrt[2 log(1.25/delta)]/epsilon (zero at infinity). It is a conservative bound for epsilon≤1, not optimal RDP accounting. Each map receives the same128-dimensional standard-normal noise vector from default_rng(900000+10000*seed+100*n+rhoIndex), scaled by2*sigma/n. Reusing a noise draw across methods is paired simulation design; the joint publication of all methods is NOT one private mechanism.

**Strong public-domain control:** release the32-bin empirical histogram with its tighter replacement sensitivity sqrt2/n, the same nominal epsilon/delta, and a32-dimensional noise draw from default_rng(950000+10000*seed+100*n+rhoIndex). Project to the probability simplex. Its smaller output dimension and known finite support are real advantages, reported explicitly. Also retain the exact non-private empirical histogram, true population, independent uniform coupling, and the opposite-rho population.

All data are public authored simulations. Raw means, draws and seeds are published for reproducibility; these artifacts do not protect confidential real records. Nominal epsilon labels describe individual simulated mechanisms, not a certified private portfolio release. Do not release a real person's data or claim the entire collection has one epsilon budget.

## Exact representation diagnostic

Before noisy fitting, calculate mean embeddings of the32-state population for rho=−0.8,0,0.8. For each of8 feature seeds, save squared distances between all three population means for all3 representations. Algebraically, any additive map has the same expectation for these populations, because both marginal distributions are identical. Verify this with a separate kernel calculation and source-mapper check. Do not infer an empirical population benefit from this constructed ambiguity.

## Finite-support synthesis

For each of3n×3rho×8seeds×3budgets=216 groups, fit all3 RFF maps (648 optimizations). Minimize ||F^T q−released_mean||² +1e−6||q||² on q≥0, sumq=1. The public support is fixed, not selected from private observations. Use SciPy SLSQP, analytic gradient, maxiter2000, ftol1e−12, initial uniform32 bins. Retain every termination status, loss and residual; never drop a failed fit. The small shared ridge makes a unique finite solution and can favor an independent coupling in an unidentifiable representation; it is not part of the paper algorithm. Evaluate the histogram control separately by exact simplex projection.

Metrics against the known population: total variation (TV), numeric and categorical marginal TV, coupling statistic E[h(X)(2C−1)], its absolute error, and accuracy of the synthetic majority-category rule on the true population (ties choose category0). These are finite-domain, population-exact evaluations, not clinical or real-world data results.

## Neural-generator check

For only n512/rho0.8/epsilon1, all8seeds×3RFF maps=24 fits. Same released targets as the finite-support fits. Own documented network: latent8→64→64→4 with SiLU hidden units; numeric outputs sigmoid2 and categorical outputs softmax2. This is an adapted small network, not the source generator architecture or full source training script. Adam lr0.01,600 steps, batch256, no scheduler, early stopping or selected checkpoint. Each fit uses paired torch seeds: initialization1100000+s; training noise1200000+s; final evaluation latent1300000+s,8192 samples. Use CPU float64 for deterministic finite fits; neural run uses CPU float32 with one thread. Fixed training steps and width for all3 maps, same released dimension; feature evaluations differ and no latency equality claim.

Map generated numerics to the nearest public grid point and choose categorical argmax. Retain off-grid squared distance before snapping, soft category entropy and the snapped32-bin distribution. Report all24 runs, including numerical failures. Do not interpret snapping as unrestricted continuous-generation fidelity. No candidate model is selected after evaluation.

## Primary and secondary analysis

Primary: finite-support product minus additive TV at n512/rho0.8/epsilon1 across8 paired seeds; lower is better. Report all8 differences, mean, median, fixes/losses/ties. Paired seed bootstrap:10000 resamples default_rng(20261213), percentile95% interval. Two-sided sign-flip p uses all256 sign assignments. Seeds are repeated simulations of one authored distribution family, not eight independent real datasets; no broad external-validity claim.

Secondary: all216 groups/all4 methods plus real empirical and independent controls; marginal, joint, downstream and solver results. Mixed/product, independent-rho0, inverse-rho, other n/budgets and neural outcomes are descriptive. Do not promote a secondary result after primary inspection. Source RFF agreement, independent checker residuals and exact ambiguity are separate validation outputs.

## Integrity and failure policy

Freeze this protocol, input manifest, scripts, requirements and independent checker before model/reconstruction outputs. The run refuses to overwrite first files. Preserve raw released means, feature hashes, fitted probabilities, solver flags, neural states/curves, environment and terminal record. Checker independently reconstructs feature maps, Gaussian scaling, metrics and convex KKT residuals; it does not independently retrain neural models. Archive first validation failures before fixing any reporting-only code. No parameter changes, rerun or hidden filtering based on outcomes. Distinguish first-run completion, independent validation, website build, CI and hosted verification.
