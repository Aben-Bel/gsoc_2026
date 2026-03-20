# GSoC 2026 Proposal: Learning the Latent Structure with Diffusion Models

**Applicant:** [YOUR NAME]
**Email:** [YOUR EMAIL]
**GitHub:** [YOUR GITHUB]
**Organization:** ML4SCI
**Project:** GENIE -- Learning the Latent Structure with Diffusion Models
**Mentors:** Sergei Gleyzer, Ali Hariri, Amal Saif
**Project size:** 350 hours

---

## 1. Synopsis

I propose to develop diffusion models that learn the latent structure of high-energy particle collision events for the GENIE project at ML4SCI. The goal is accurate generative modeling of jet detector data -- enabling fast simulation of collision events that would otherwise require expensive Monte Carlo methods.

My evaluation test demonstrates the core pipeline: a convolutional autoencoder compresses 3-channel jet images into a 256-dimensional latent space, a GNN classifies quark vs gluon jets from image-derived point clouds, and a latent diffusion model reconstructs events by denoising in the compressed space. This proposal extends that work into a full generative framework with benchmarks against VAEs and GANs.

---

## 2. Evaluation Test Results

I completed all three tasks on the quark-gluon jet dataset (139,306 events, 125x125x3).

**Task 1: Autoencoder.** Convolutional autoencoder with 256D bottleneck and per-channel decoder heads. Standard preprocessing pipeline (zero suppression, z-score, outlier clip, min-max). Sharded training to fit 8GB RAM. Val MSE approaching zero after 35 epochs.

**Task 2: GNN Classifier.** ParticleNet-Lite-inspired architecture on image-derived point clouds. Non-zero pixels become graph nodes with jet-relative coordinates for kNN and 8 channel features for message passing. 3 EdgeConv blocks with residual connections, fusion of all block outputs, LayerNorm. Val AUC = 0.799 (above the 0.78 random forest baseline, confirming graph structure contributes). 5 architecture experiments documented.

**Task 3: Latent Diffusion.** Diffusion model operating on the autoencoder's 256D latent space. Residual MLP denoiser with per-block timestep conditioning (14.3M params). Cosine noise schedule, Min-SNR weighted epsilon loss. Reconstruction quality at t=200: 1.041x AE baseline; at t=500: 1.216x AE baseline. 8 experiments progressing from plain MLP to residual architecture with Min-SNR weighting. Latent diagnostic confirmed the denoiser -- not the decoder -- is the reconstruction bottleneck.

Code: [YOUR GITHUB REPO LINK]

---

## 3. Project Goals

The GSoC project extends the evaluation test into a production-quality generative framework:

**Goal 1: Unconditional generation of jet events.**
The evaluation test focused on reconstruction (noise a real event, denoise it back). The next step is unconditional generation: sample from pure noise, denoise to a latent vector, decode to a jet image. This requires the diffusion model to learn the full latent distribution, not just local denoising.

**Goal 2: Conditional generation.**
Generate jets conditioned on physics properties (quark vs gluon, jet mass, transverse momentum). This requires conditioning the denoiser on class labels or continuous variables, using classifier-free guidance or cross-attention.

**Goal 3: Benchmark against VAEs and GANs.**
Train a VAE (replace the deterministic bottleneck with a variational one) and a GAN (train a generator/discriminator pair on latent vectors or images). Compare generation quality using:
- Frechet Inception Distance (FID) adapted for jet images
- Per-channel pixel distributions
- Physics observables (jet mass, multiplicity distributions)
- Coverage and density metrics

**Goal 4: Point cloud generation.**
Extend from image-space to point cloud generation using the GNN infrastructure from Task 2. This aligns with the project description's emphasis on "point cloud data of hits produced by particle interactions."

---

## 4. Technical Approach

### Phase 1: Unconditional Generation (Weeks 1-4)

The current diffusion model reconstructs well but has not been tested for generation (starting from pure noise). Key steps:

- Verify the latent distribution: does the autoencoder's latent space approximate a distribution the diffusion model can sample from?
- Train with full T=1000 reverse process
- Evaluate generated samples by decoding and comparing to real jet distributions
- Implement DDIM sampling for faster generation (50-100 steps instead of 1000)

### Phase 2: Conditional Generation (Weeks 5-7)

- Add class conditioning (quark/gluon label) via classifier-free guidance
- Add continuous conditioning (jet pT, mass) via cross-attention or concatenation
- Evaluate: do generated quark jets look different from generated gluon jets in the expected ways?

### Phase 3: Benchmarks (Weeks 8-10)

- VAE baseline: add KL divergence to the autoencoder, train a latent-space VAE
- GAN baseline: Wasserstein GAN on latent vectors
- Compare all three (diffusion, VAE, GAN) on the same metrics
- Ablation: how does generation quality scale with latent dimension, model size, training time?

### Phase 4: Point Cloud Extension + Documentation (Weeks 11-12)

- Apply diffusion to GNN-derived point cloud representations
- Write documentation, clean code, prepare final report
- Create visualization dashboard for generated vs real events

---

## 5. Timeline

| Week | Milestone |
|------|-----------|
| 1-2 | Unconditional generation working, DDIM sampling, initial quality metrics |
| 3-4 | Tune generation quality, latent space analysis, FID implementation |
| 5-6 | Classifier-free guidance for quark/gluon conditioning |
| 7 | Continuous conditioning (pT, mass), midterm evaluation |
| 8-9 | VAE and GAN baselines trained and evaluated |
| 10 | Comprehensive benchmark comparison, ablation studies |
| 11 | Point cloud diffusion experiments |
| 12 | Documentation, code cleanup, final report |

---

## 6. About Me

[YOUR BACKGROUND -- 2-3 paragraphs covering:]
- [Your education/degree, relevant coursework]
- [Programming experience: Python, PyTorch, ML projects]
- [Any physics or HEP background]
- [Why this project interests you]
- [Time commitment: X hours/week, timezone]

---

## 7. Relevant Experience

[LIST 2-3 relevant projects or experiences:]
- [Project 1: what you built, what you learned]
- [Project 2: what you built, what you learned]
- [Any publications, open source contributions, or competition results]

---

## 8. References

- Ho et al., "Denoising Diffusion Probabilistic Models," NeurIPS 2020. arXiv:2006.11239
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models," ICML 2021. arXiv:2102.09672
- Song et al., "Denoising Diffusion Implicit Models," ICLR 2021. arXiv:2010.02502
- Qu & Gouskos, "ParticleNet," Phys. Rev. D 2020. arXiv:1902.08570
- Kotelnikov et al., "TabDDPM," ICML 2023. arXiv:2209.15421
- Hang et al., "Efficient Diffusion Training via Min-SNR Weighting," CVPR 2023. arXiv:2204.00227
- Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR 2022. arXiv:2112.10752
