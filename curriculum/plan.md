# Curriculum: modern machine learning and language models

This is a mastery-based curriculum. Section order expresses dependencies, not a schedule. Core work is distinguished from optional investigations in each section guide. Readings and exercises are developed as each section approaches. Completion requires understanding, not exhaustive implementation. The plan is revisable through curriculum pull requests.

## I. Mathematical and deep learning foundations

**1. Probabilistic language modeling (complete).** Categorical distributions; bigram counts and logits; maximum likelihood and MAP; entropy, cross-entropy and KL; symmetric Dirichlet priors; gradients, Hessians, convexity, softmax gauge invariance; regularization and empirical loss floor. Implement count and logit models and compare analytical and automatic gradients.

**2. Low-rank embeddings and nonconvex optimization (complete).** Factorized logits, parameter sharing, representation capacity, factorwise convexity versus joint nonconvexity, stationary points, symmetry and regularization; matrix differentials and adjoints; analytical factor gradients; training versus validation loss. Implement factorized bigram models and compare capacity and generalization.

**3. Automatic differentiation and tensor abstractions.** Computational DAGs, local linear maps, JVPs and VJPs, reverse accumulation, numerical checks; tensor shape/stride/storage, views, broadcasting, contractions, reductions and stable primitives. Build a small reverse-mode engine and selected tensor operations, with native Rust as a systems extension. Section 3 builds on the matrix calculus already established in Sections 1–2.

**4. Neural networks and learned representations.** Affine layers, nonlinearities, MLPs, approximation, embedding lookup, context aggregation, shared parameters and backpropagation. Implement a context-window language model with a nonlinear hidden layer; compare manual differentiation, custom AD and PyTorch.

**5. Optimization and training dynamics.** SGD, gradient noise, conditioning, momentum, AdaGrad, RMSProp, Adam, AdamW, learning-rate schedules and clipping; curvature and first/second-order trade-offs. Implement representative optimizers and compare trajectories on controlled problems.

**6. Initialization, normalization and signal propagation.** Variance propagation, saturation, vanishing/exploding gradients, Xavier/Kaiming, residuals, BatchNorm, LayerNorm and RMSNorm; normalization placement. Measure layerwise activations and gradients; derive selected backward passes.

**7. Generalization and experimental methodology.** Empirical risk, bias/variance, overparameterization, implicit and explicit regularization, dropout, early stopping, held-out evaluation, uncertainty, seeds, ablations and distribution shift. Revisit the embedding experiments with validation checkpoint selection and a separate test set.

Milestone: implement and analyze small neural networks without treating their core computations as black boxes. Native tensor/AD project may grow across Sections 3–6.

## II. Autoregressive language models and transformers

**8. Tokenization and language representation.** Character, byte, word, BPE and unigram tokenization; Unicode, multilingual behavior, compression and vocabulary trade-offs. Train and test a byte-level BPE tokenizer.

**9. Sequence modeling before transformers.** Autoregressive factorization, n-grams, Markov assumptions, RNNs, BPTT, LSTM/GRU, long-range dependencies and sequential execution. Compare recurrent and context-window models.

**10. Attention.** Weighted aggregation, queries/keys/values, scaled dot products, self/cross attention, multiple heads, forward/backward derivations, complexity and interpretation. Implement attention using basic tensor operators.

**11. Position and causal modeling.** Permutation equivariance, absolute/sinusoidal/relative position, causal masks, teacher forcing, leakage and parallel training. Ablate masks and positional representations.

**12. Transformer architecture.** Residual stream, attention blocks, FFNs, normalization, embeddings, output heads, tied weights, parameter and FLOP accounting. Implement a decoder-only transformer; read Attention Is All You Need and early GPT work.

**13. Training a small GPT.** Sequence batches, context, perplexity, accumulation, schedules, checkpoints and validation. Train a small locally feasible model and compare architectural baselines.

**14. Autoregressive inference and sampling.** Greedy, temperature, top-k, nucleus, beam search, stopping, repetition, sequence likelihood versus quality. Build and evaluate generation.

Milestone: train and generate from a functioning transformer built from basic operations.

## III. Pretraining, optimization and scaling

**15. Training data and pipelines.** Corpus filtering, deduplication, mixtures, sampling, synthetic data, contamination, curriculum, train/evaluation distributions; reproducible ingestion, shuffling, tokenization and prefetching.

**16. Scaling laws.** Kaplan and Chinchilla, compute-optimal trade-offs, empirical fitting, extrapolation uncertainty, model/data/compute budgets. Run small controlled scaling experiments without claiming frontier-scale extrapolation.

**17. Training stability and optimization at scale.** Gradient noise scale, batch scaling, warmup, loss spikes, optimizer states, hyperparameter transfer, clipping and diagnostics. Compare schedules and stability across sizes.

**18. Memorization, generalization and emergence.** Double descent, grokking, in-context learning, induction heads, mechanistic interpretability, probes/interventions, measurement artifacts. Reproduce a selected synthetic phenomenon.

**19. Precision and training efficiency.** FP32/FP16/BF16, accumulation, rounding, loss scaling, mixed precision, activation memory and recomputation, parameter/gradient/optimizer-state accounting. Validate analytical memory estimates.

**20. Distributed training.** Collectives, all-reduce/all-gather/reduce-scatter, DDP, tensor/pipeline parallelism, ZeRO/FSDP, communication overlap, checkpointing, scaling efficiency. Simulate or run small distributed experiments.

Milestone: design credible training experiments and account for compute, data, memory and communication costs.

## IV. Modern architectures and ML systems

**21. Modern transformer architectures.** RoPE, RMSNorm, SwiGLU, GQA/MQA, sliding windows, long context, pre/post norm. Upgrade the baseline transformer and compare controlled variants.

**22. Mixture of experts.** Conditional computation, expert routing, load balancing, auxiliary losses, specialization, active versus total parameters and communication. Test a small MoE layer.

**23. GPU architecture and native kernels.** SIMD/SIMT, threads, warps/threadgroups, registers, shared/global memory, coalescing, synchronization, occupancy, arithmetic intensity and roofline. Implement elementwise and reduction kernels; Metal locally and CUDA selectively.

**24. GEMM and kernel optimization.** Tiling, register blocking, reuse, tensor cores, launch overhead, parallel reductions and profiling. Optimize GEMM and compare against vendor implementations; introduce Triton.

**25. Attention optimization and fusion.** Stable/online softmax, tiled attention, memory traffic, recomputation, FlashAttention, fused RMSNorm/activations. Implement selected kernels, test numerics and measure throughput.

**26. Computation graphs and ML compilers.** Eager/graph execution, IR, capture, shape inference, AD transformations, scheduling, CSE, fusion, code generation, dynamic shapes and graph breaks. Compare PyTorch compilation and JAX function transformations; build a small graph optimizer.

**27. Efficient inference.** Prefill/decode, KV caches, bandwidth, weight/activation quantization, continuous batching, paged/prefix caches, speculative decoding, latency/throughput. Implement representative techniques and benchmark.

**28. Native LLM inference engine.** Rust research implementation: tensor storage, checkpoint loading, transformer execution, selected GPU kernels, KV caching, quantization, streaming and scheduling. Compare selected components against llama.cpp, Candle or MLX; avoid recreating production infrastructure wholesale.

Milestone: reason about modern models at architecture, runtime and hardware levels.

## V. Retrieval, ranking and decision systems

Build a common search/recommendation platform and extend it with a simulated advertising marketplace. Retain classical baselines and measure where neural/LLM components improve results.

**29. Classical information retrieval.** Boolean search, inverted indexes, TF-IDF, BM25, probabilistic relevance, query expansion and judgments. Build a search engine and measure relevance/latency.

**30. Recommendation foundations.** Explicit/implicit feedback, popularity, neighborhood methods, matrix factorization, SVD, ALS, BPR, sparsity, cold start and negative sampling. Implement representative baselines on interaction data.

**31. Learning to rank and classical prediction.** Pointwise/pairwise/listwise losses, logistic regression, factorization machines, GBDTs, RankNet, LambdaRank/LambdaMART, metric surrogates, ranking versus calibration. Train feature-based rankers.

**32. Neural retrieval and representations.** Metric/contrastive learning, triplet losses, InfoNCE, hard negatives, bi-encoders, two towers, sparse learned retrieval and late interaction. Compare DPR, Sentence-BERT, ColBERT and SPLADE-style approaches.

**33. Approximate nearest-neighbor search.** Similarity, exact search, dimensionality, LSH, IVF, product quantization, HNSW, recall/latency/memory and index updates. Implement a simplified graph index in Rust and benchmark.

**34. Modern recommendation architectures.** Wide & Deep, DLRM, categorical embedding tables, feature interactions, sequential transformers, SASRec, multimodal representations, generative recommendation and foundation models. Compare with factorization and two-tower baselines.

**35. LLM-enhanced search and ranking.** Hybrid retrieval, reciprocal rank fusion, cross-encoder and LLM reranking, query rewriting/decomposition, RAG, grounded answers, distillation. Compare classical, specialized neural and general LLM components on quality, cost and latency.

**36. Advertising prediction and auctions.** Eligibility, targeting, retrieval, CTR/CVR, expected bid-weighted value, calibration, CPC/CPM, first/second-price and generalized second-price mechanisms, bidding and multi-objective ranking. Simulate allocations and compare prediction/calibration errors.

**37. Budget pacing and stochastic resource allocation.** Optimal/multiple stopping, finite-horizon DP, stochastic knapsack, online allocation, Lagrangian relaxation, duality/shadow prices, online primal-dual algorithms, control, pacing and bandits with knapsacks. Compare exact DP, greedy, threshold and feedback policies under unknown/nonstationary arrivals and heterogeneous costs.

**38. Causal inference, exploration and evaluation.** Recall, precision, MRR, MAP, NDCG, temporal splits, position/exposure bias, missing-not-at-random feedback, potential outcomes, confounding, randomized experiments, incrementality/uplift, propensity weighting, doubly robust estimators, contextual bandits, delayed feedback, attribution, diversity and counterfactual policy evaluation. Use simulation with known causal ground truth; distinguish simulation results from production evidence.

**39. End-to-end applied ML platform.** Ingestion, logging, features, training sets, retrieval, ranking, LLM-assisted search, auctions/pacing, serving, offline and simulated online evaluation, model/index refresh, consistency, freshness, training-serving skew and observability. Use native services where useful. Include privacy, fairness and user-experience constraints.

Milestone: build and evaluate a complete prediction–decision–feedback system, including classical alternatives and economic optimization.

## VI. Supervised post-training

**40. SFT and instruction tuning.** Conversation formatting, special tokens, loss masks, instruction datasets, distribution shift and forgetting. Fine-tune a small open-weight model.

**41. Parameter-efficient fine-tuning.** LoRA, rank, placement, initialization, adapter merging, QLoRA, quantized base models and memory. Implement LoRA and compare selected variants with full fine-tuning.

**42. Synthetic data and quality.** Self-instruction, filtering, diversity/difficulty, teacher bias, error amplification, recursive generation and contamination. Test controlled data interventions.

**43. Distillation and specialized models.** Soft targets, temperature, KL, sequence/representation distillation, teacher-student capacity, ranking/reasoning distillation. Train a small specialized model with classical supervised baselines.

**44. Post-training evaluation.** Capability versus alignment, task-specific metrics, judge bias, contamination, uncertainty, regressions, calibration, robustness and capability retention. Build reusable evaluation infrastructure.

Milestone: define, train and evaluate a targeted post-training objective.

## VII. Reinforcement learning, alignment and reasoning

**45. Sequential decision foundations.** MDPs/POMDPs, policies, value functions, Bellman equations, horizons, discounting, policy/value iteration, constrained MDPs. Revisit the advertising environment.

**46. Model-free RL.** Monte Carlo, TD, SARSA, Q-learning, function approximation, off-policy learning, exploration and stability. Implement representative algorithms in controlled environments.

**47. Policy gradients and actor-critic.** Likelihood-ratio estimators, policy gradient theorem, REINFORCE, baselines, variance reduction, advantages, GAE and credit assignment. Derive, implement and measure.

**48. Constrained policy optimization.** Importance sampling, trust regions, TRPO, PPO, clipping, KL, entropy, policy drift and surrogate limitations. Implement simplified PPO.

**49. Preference learning and reward models.** Bradley–Terry, latent utilities, inconsistency, identifiability, calibration, reward generalization and multi-objective preferences. Test synthetic preferences with known utilities.

**50. RLHF.** Token generation as sequential decisions, sequence rewards, KL regularization, reference models, PPO, RLAIF, Constitutional AI and reward overoptimization. Run a small RLHF-style experiment.

**51. DPO and offline preference optimization.** Derive DPO from KL-regularized optimal policies; implicit rewards, reference dependence, fixed-data limitations, rejection sampling and variants. Compare with SFT and online learning.

**52. RL with verifiable rewards.** RLVR, outcome/process supervision, mathematical/code verifiers, sparse rewards, GRPO, critic-free methods, group normalization, pass@k and exploration collapse. Compare supervised, rejection and RL training; distinguish new capabilities from changed sampling.

**53. RL without verifiable rewards.** Subjective quality, learned judges, uncertainty, Goodhart, reward hacking, distribution shift, interactive feedback and long horizons. Test a subjective task, potentially prose quality, with independent judgments.

**54. Reasoning and inference-time computation.** CoT, faithfulness, self-consistency, trajectory/tree search, verifiers, test-time scaling, adaptive and latent/recurrent computation, reasoning distillation. Compare strategies under matched budgets and examine causal role of intermediate reasoning.

**55. Post-training and rollout infrastructure.** SFT/preference/RL framework, batched generation, asynchronous workers, rewards, trajectories, policy staleness/versioning, storage, evaluation, throughput and training/inference coordination.

Milestone: derive and implement representative RL/post-training algorithms and evaluate their assumptions, failures and infrastructure.

## VIII. Agents, harnesses and decision models

**56. Tool use and structured actions.** Tool schemas, constrained decoding, selection/arguments, observation encoding, valid actions and errors. Build a measurable tool environment.

**57. Agent harness architecture.** Model/harness separation, context, state, memory, retrieval, planning, recovery, long horizons and stochasticity. Build a native harness with trajectory logging and replay.

**58. Training for harnesses.** Demonstrations, trajectory supervision, environment rewards, tool-call credit assignment, unseen-tool and cross-harness generalization, distribution shift. Compare prompting, SFT and RL.

**59. Specialized decision models.** Generative/discriminative models, encoders, classification, structured action selection, multimodal decisions, Jev-style approaches, calibration, abstention and selective prediction. Compare small specialized models against generative LLMs.

**60. Hierarchical models and coordination.** Routing, decomposition, small coordinators versus large executors and vice versa, selective computation and cost-aware policies. Train/evaluate coordinators under matched budgets.

**61. Memory and adaptive personalization.** Parametric/external memory, retrieval adaptation, online/continual learning, interactive preferences, project-specific behavior and forgetting. Compare memory, learned preference representations and adapters, potentially on a writing task.

**62. Agent evaluation and integration.** Task/step success, long-horizon reliability, contamination, harness/model attribution, cost-quality, replay, regression tests and failure analysis. Integrate harness and evaluation infrastructure.

Milestone: train and evaluate model-plus-harness systems independently of the underlying model.

## IX. Alternative architectures and world models

**63. State-space models.** Linear dynamics, discretization, recurrent/convolutional forms, S4, selective SSMs, Mamba, parallel scan. Implement a representative sequence model.

**64. Alternative sequence architectures.** Linear/recurrent attention, RWKV, recurrent transformers, hybrid SSM/attention, state versus growing context. Compare long-range recall and compute/memory.

**65. Latent-variable and energy-based models.** Variational inference, ELBO, VAEs, energy models, partition functions, contrastive divergence and score matching. Implement selected models and compare objectives.

**66. Diffusion and flow matching.** Forward/reverse diffusion, denoising, score-based models, SDEs, probability-flow ODEs, flow matching, continuous/discrete generation and diffusion language models. Implement small representative models.

**67. Self-supervised representations.** Contrastive/noncontrastive learning, masked/predictive objectives, collapse, invariance and information preservation. Compare reconstruction and predictive representations.

**68. JEPA and predictive world representations.** I-JEPA, V-JEPA, latent prediction, hierarchical abstraction, predictable information and LeCun's proposed architecture. Test a small predictive representation model against reconstruction.

**69. Model-based RL.** Learned transitions, latent dynamics, uncertainty and bias, planning, imagination, World Models, Dreamer, MuZero and MPC. Compare model-based and model-free approaches under matched interactions.

**70. Architectural synthesis and research questions.** Autoregressive versus non-autoregressive, generative versus predictive objectives, explicit/latent reasoning, learned versus external search, abstraction, memory, scaling and evaluation. Examine competing claims, negative results, abandoned approaches and discriminating experiments.

Milestone: critically compare alternatives and reproduce selected representative approaches.

## 71. Independent research

Select an open question, survey the literature (including competing and unsuccessful approaches), formulate a testable hypothesis, establish baselines, design controlled experiments, implement, ablate, analyze uncertainty and limitations, and write a reproducible report. Possible directions include specialized decision models, learned harnesses, adaptive personalization, resource-constrained decisions, latent reasoning, world models and efficient inference.

## Cross-cutting practice

Use Python/PyTorch for research interoperability; JAX for functional transformations and compiler comparison; Rust for selected tensor/inference/index systems; Rust or Go for services/harnesses; Metal/MLX/MPS locally and CUDA/Triton on rented hardware when necessary. Prefer reproducible scripts, tests, numerical checks, controlled baselines, profiling and measured trade-offs. Avoid unnecessary GPU expense and unnecessary infrastructure. The tutor supplies references and instructional detail at each section. The learner authors all experimental work and notes.
