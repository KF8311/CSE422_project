# Report Structure & Formatting Guidelines

## General Formatting Requirements
* **Target Length:** ~7–8 pages of body text (comfortable middle of the 5–10 page range, excluding references) so plots and qualitative visual grids have breathing room without padding.
* **Typography & Layout:** 11pt font, Single Column, 1" Margins.

---

## Section-by-Section Breakdown

### Title & Abstract (~0.4 page)
* **Header Details:** Title, team names, and email addresses.
* **Abstract (~150 words):** A concise summary covering:
  * The core problem (video background subtraction).
  * Methodology (IALM + SVD acceleration).
  * Datasets evaluated.
  * Key quantitative takeaways (e.g., speedup factor and foreground mask quality).

### 1. Introduction (~0.8 page)
* **Motivation:** Introduce and motivate the video background subtraction problem.
* **Limitations of Classical Methods:** Explain why temporal mean/median filtering and classical $L_2$ PCA fail when moving foreground objects are large or high-contrast.
* **Contributions:** Explicitly state your 3 concrete contributions:
  1. Robust PCA (RPCA) implementation.
  2. SVD speedup comparison (exact vs. truncated vs. randomized).
  3. Hyperparameter ($\lambda$) and cross-scene robustness study.

### 2. Mathematical Formulation & Algorithms (~1.5 pages)
* **Data Representation:** Explain frame-to-matrix stacking ($M \in \mathbb{R}^{d \times n}$, where $d = H \times W$ pixels and $n$ is the number of frames).
* **Optimization Objective:** Present the convex Principal Component Pursuit (PCP) objective:
  $$\min_{L, S} \|L\|_* + \lambda \|S\|_1 \quad \text{s.t.} \quad M = L + S$$
  Explain the intuition behind the nuclear norm $\|L\|_*$ (low-rank background) versus $L_1$ sparsity $\|S\|_1$ (sparse foreground).
* **Solver Algorithm:** Detail the Inexact Augmented Lagrange Multiplier (IALM) update rules—specifically singular value thresholding ($\mathcal{D}_\tau$) and soft-thresholding ($\mathcal{S}_\tau$)—following Lin et al. (2010).
* **Computational Bottleneck & SVD Variants:** Compare the complexity and mechanics of:
  * Exact full SVD ($\mathcal{O}(\min(dn^2, d^2n))$).
  * Truncated SVD.
  * Randomized SVD (include the intuition from Halko et al.: random projection followed by a small QR/SVD).

### 3. Experimental Setup (~1.0 page)
* **Datasets:** Describe resolution, frame count, FPS, and specific scene traits for:
  1. PETS surveillance benchmark.
  2. Self-recorded video clip.
  3. UW Panopto lecture clip (if used).
* **Preprocessing Pipeline:** Detail grayscale conversion, downsampling dimensions, and pixel intensity normalization.
* **Baselines & Evaluation Metrics:**
  * *Baselines:* Temporal mean and median use the per-pixel statistic across all input frames as a fixed background; their per-frame absolute residual is the foreground score. Classical ($L_2$) PCA centers pixels across time, reconstructs each frame using the top $k$ principal components, adds the temporal mean back, and uses the absolute reconstruction residual as the foreground score. Report the selected $k$. Also compare exact-SVD RPCA, truncated-SVD RPCA, and randomized-SVD RPCA.
  * *Metrics:* Wall-clock runtime, iterations to convergence, peak RAM usage, and visual mask quality (include IoU/F1 scores if ground-truth masks exist for PETS).
* **Hardware & Software Environment:** List CPU specifications along with Python, NumPy, SciPy, and OpenCV versions.

### 4. Results & Extension Analysis (~2.5 pages)
* **Qualitative Visual Grids:** Display side-by-side rows showing Original Frame ($M$), Low-Rank Background ($L$), Sparse Foreground ($S$), and Thresholded Mask across baselines (Mean vs. PCA vs. RPCA).
* **SVD Acceleration Benchmark:** Provide a summary table and bar/line plots comparing runtime per iteration, total runtime, memory footprint, and reconstruction error across full, truncated, and randomized SVD.
* **Hyperparameter Sensitivity ($\lambda$):** Sweep $\lambda = c / \sqrt{\max(d, n)}$ across multiple values of $c$. Visually and analytically contrast under-penalized regimes (background leakage into $S$) against over-penalized regimes (ghosting of slow-moving objects into $L$).
* **Cross-Scene Robustness:** Contrast model performance across varying challenges, such as gradual/sudden lighting shifts, stationary pauses (e.g., a lecturer pausing), and dense multi-object motion.

### 5. Limitations & Conclusion (~0.6 page)
* **Observed Failure Modes:** Discuss practical limitations encountered, such as camera jitter, foreground objects stopping for too long, shadow artifacts, and batch vs. online processing constraints.
* **Conclusion & Future Work:** Summarize key findings and propose concrete extensions (e.g., online/streaming RPCA or multi-channel RGB tensor coupling).

### 6. Contribution Statement & AI Usage Note (~0.3 page)
* **Team Contributions:** Provide an explicit breakdown of who implemented, analyzed, and wrote each part of the project.
* **AI Usage Disclosure:** Include a course-compliant AI usage statement detailing how AI tools were used (e.g., debugging, LaTeX formatting, drafting checks) and confirming that all mathematical derivations and code were manually verified.

### References (Uncounted)
* Include complete citations for Candès et al. (2009), Lin et al. (2010), Halko et al. (randomized SVD), the PETS dataset, and any additional software libraries or papers referenced.
