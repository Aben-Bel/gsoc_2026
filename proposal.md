# GSoC 2026 Proposal: Learning the Latent Structure with Diffusion Models

**Organization:** ML4SCI
**Project:** GENIE -- Learning the Latent Structure with Diffusion Models
**Mentors:** Sergei Gleyzer, Ali Hariri, Amal Saif
**Project size:** 350 hours

---

## 1. Synopsis

I propose to develop a latent diffusion pipeline for high-energy particle collision events for the GENIE project at ML4SCI. The evaluation test already establishes the core ingredients: a convolutional autoencoder that compresses 3-channel jet images into a 256-dimensional latent space, a graph-based jet classifier, and a latent diffusion model that reconstructs events by denoising in the compressed space.

The project I am proposing is the next concrete step: turn this reconstruction pipeline into a functional generative model, evaluate it carefully on held-out data, and benchmark it against alternative generative baselines. The main focus is to deliver a reliable latent diffusion model with clear quantitative analysis and reproducible code.

---

## 2. Evaluation Test Results

I completed all three tasks on the quark-gluon jet dataset (139,306 events, 125x125x3). Results are reported on a held-out test set (13,930 events) that was not used during training or model selection.

### Task 1: Autoencoder

Convolutional autoencoder with 256D bottleneck and per-channel decoder heads. Preprocessing pipeline: zero suppression, per-channel z-score, outlier clipping, per-sample min-max scaling. Sharded training to fit 8GB RAM.

| Metric | Value |
|--------|-------|
| Test MSE (125x125) | 0.000002 |
| Per-channel: ECAL | 0.000005 |
| Per-channel: HCAL | 0.000002 |
| Per-channel: Tracks | 0.000000 |

Side-by-side reconstruction on test events:

<img src="output/task1_reconstruction_ecal.png" width="85%">

<div style="page-break-after: always;"></div>

<img src="output/task1_reconstruction_hcal.png" width="85%">

<div style="page-break-after: always;"></div>

<img src="output/task1_reconstruction_tracks.png" width="85%">

<div style="page-break-after: always;"></div>

### Task 2: GNN Classifier

ParticleNet-Lite-inspired architecture on image-derived point clouds. Non-zero pixels become graph nodes with jet-relative coordinates (dx, dy) for kNN neighborhood construction and 8 features (radial distance, log-compressed channel energies, channel fractions) for message passing. 3 EdgeConv blocks with residual connections, fusion of all block outputs, LayerNorm.

| Metric | Value |
|--------|-------|
| Test AUC | 0.794 |
| Val AUC | 0.799 |

<img src="output/task2_roc_curve.png" width="60%">

<div style="page-break-after: always;"></div>

### Task 3: Latent Diffusion

Diffusion model operating on the autoencoder's 256D latent space. Residual MLP denoiser with per-block timestep conditioning. Cosine noise schedule (T=1000), Min-SNR weighted epsilon loss. Reconstruction is evaluated by noising a real latent to step t, denoising, decoding, and comparing to the original image.

During development, I observed that the denoiser architecture had a significant impact on reconstruction quality at high noise levels. Switching from a plain MLP to a residual architecture with per-block timestep injection reduced the t=500 reconstruction ratio from 1.30x to 1.22x (validation set). The choice of how timestep information flows through the network was the primary lever.

| Noise level | Method | Test MSE | Ratio vs AE |
|-------------|--------|----------|-------------|
| t=50 | ddim | 0.000002 | 1.015x |
| t=200 | ddim | 0.000003 | 1.136x |
| t=500 | direct_z0 | 0.000004 | 1.744x |

Side-by-side reconstruction on test events (t=200):

<img src="output/task3_reconstruction_ecal.png" width="85%">

<div style="page-break-after: always;"></div>

<img src="output/task3_reconstruction_hcal.png" width="85%">

<div style="page-break-after: always;"></div>

<img src="output/task3_reconstruction_tracks.png" width="85%">

For reference, the same Tracks channel on the validation set (where the model was selected):

<img src="output/validation_diffusion_reconstruction_tracks.png" width="85%">

Reconstruction quality on the held-out test set is lower than on the validation set, particularly in the Tracks channel. I have not attempted to address this by retuning on test data, as that would compromise the evaluation. The most likely cause is that the 256-dimensional latent bottleneck loses spatial precision for the discrete pixel-level track hits because the AE itself cannot faithfully reconstruct sharp track deposits, and the diffusion model operating in that compressed space inherits this limitation. A potential fix for the GSoC project period would be a channel-specific latent structure or a larger bottleneck dimension for the Tracks channel specifically.

<div style="page-break-after: always;"></div>

## 3. Project Goals

### Core Deliverables

**Deliverable 1: Functional unconditional latent diffusion model.**
The evaluation test currently demonstrates reconstruction by noising a real latent and denoising it back. The first project goal is to extend this into unconditional generation: sample from latent noise, denoise to a learned latent vector, decode to a jet image, and verify that the generated samples are physically and statistically plausible.

**Deliverable 2: Benchmarking against alternative generative methods.**
The ML4SCI project description explicitly asks for benchmarking. I will compare the latent diffusion model against at least one alternative generative baseline on the same dataset and evaluation protocol.

**Deliverable 3: Reproducible training and evaluation pipeline.**
The final submission will include cleaned training and evaluation scripts, deterministic data splits, saved checkpoints, and a documented procedure for reproducing the reported results.

### Stretch Goals (if time permits)

- Class-conditional generation (quark vs gluon)
- Ablation study over latent dimension and denoiser capacity

### Risk Summary

| Risk | Mitigation |
|------|------------|
| Unconditional generation quality is poor | Fall back to reconstruction-focused evaluation; analyze failure modes |
| Benchmark baseline takes longer than expected | Simplify to a single well-documented baseline rather than multiple |
| Schedule slips | Core deliverables scoped to ~10 weeks; 2 weeks buffer for polish and stretch |

---

## 4. Technical Approach

### Phase 1: Unconditional Latent Generation

The current model is strongest as a reconstruction model. The first technical step is to convert it into an unconditional generator that starts from latent noise rather than a noised real sample.

- analyze the learned latent distribution from the autoencoder
- train and validate unconditional latent diffusion sampling
- decode generated latents to jet images
- compare generated images to real jets using channel-wise image statistics and selected physics observables

### Phase 2: Benchmarking

The second step is to place the diffusion model in context by comparing it against alternative generative approaches.

- implement at least one baseline generative model on the same dataset
- evaluate all models on a shared test protocol
- compare sample quality, diversity, and physics-level summary distributions

---

## 5. Timeline

| Week | Milestone |
|------|-----------|
| 1-2 | Reproduce evaluation-test pipeline in clean training scripts, analyze latent distribution, establish unconditional sampling path |
| 3-4 | Train unconditional latent diffusion model, generate first samples, define generation metrics |
| 5-6 | Improve generation quality and sampling efficiency, complete midterm-ready unconditional model |
| 7-8 | Implement and train at least one alternative generative baseline |
| 9-10 | Benchmark diffusion against baseline on held-out data, run core ablations |
| 11 | Polish evaluation suite, prepare plots/tables, finalize reproducible code |
| 12 | Documentation, final report, optional class-conditional extension if core work is complete |

---

## 6. Availability

- **Timezone:** CET (Germany)
- **Hours:** 20 hours/week throughout the coding period
- **Status:** Master's student, finishing 2nd semester of a 2-year program. No exams or coursework conflicts during the summer coding period.
- **Communication:** Weekly video check-in with mentors + async updates via email or Slack between calls.

---

## 7. Background

Software engineer
- Currently doing my masters in Computer Science with data science focus
- Programming: Python, PyTorch, Full Stack (Web + Backend (Typescript, Python, Rust))
- I am a Master's student in Computer Science with a data science focus, currently deepening my work in generative models and scientific simulation. The GENIE project is a direct application of latent diffusion to a physically meaningful generation problem — the kind of work I want to build a research track on.



<div style="page-break-after: always;"></div>

## 8. References that helped

- Ho et al., "Denoising Diffusion Probabilistic Models," NeurIPS 2020. arXiv:2006.11239
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models," ICML 2021. arXiv:2102.09672
- Song et al., "Denoising Diffusion Implicit Models," ICLR 2021. arXiv:2010.02502
- Qu & Gouskos, "ParticleNet," Phys. Rev. D 2020. arXiv:1902.08570
- Kotelnikov et al., "TabDDPM," ICML 2023. arXiv:2209.15421
- Hang et al., "Efficient Diffusion Training via Min-SNR Weighting," CVPR 2023. arXiv:2204.00227
- Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR 2022. arXiv:2112.10752
