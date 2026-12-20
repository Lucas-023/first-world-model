# World Model for CarRacing: VQ-VAE tokens + causal GPT

A learned simulator ("world model") for Gymnasium's `CarRacing-v3`. Each 64×64 frame is compressed into 64 discrete visual tokens by a VQ-VAE, and a causal GPT predicts the next frame's tokens, the reward and the episode end, given the past 19 frames and the action. The model can then "dream": roll the game forward without running the real environment.

Inspired by Ha & Schmidhuber, *World Models* (2018), with two changes: a discrete VQ-VAE instead of a VAE, and a Transformer instead of an MDN-RNN for the dynamics (similar in spirit to IRIS, Micheli et al. 2023).

Research project at Visgraf, IMPA (2026).

![Dream vs. real rollout](results/slides_assets/dream_vs_real_strip.png)
*Top: frames imagined by the world model. Bottom: what really happened.*

## Results

20-frame open-loop rollout on held-out test episodes:

| Model | PSNR, frame 0 | PSNR, frame 19 | Mean PSNR | Notes |
|---|---|---|---|---|
| GPT, visual tokens only (v1) | 40.0 dB | 24.9 dB | 30.9 dB | proof of concept |
| GPT + reward and done heads (v2) | 34.1 dB | 22.0 dB | 27.9 dB | −0.64 dB per frame |

v2 sanity checks on one test episode:
- **Token accuracy:** 33.1% of the 64 dreamed tokens exactly match the real ones (chance ≈ 0.2% with 512 codes).
- **Reward accuracy** (negative / neutral / positive): 72.5% (chance 33%).

Slides with full details (in Portuguese): [`results/apresentacao.pdf`](results/apresentacao.pdf).

## How it works

```
CarRacing-v3 ──► PPO agent collects episodes (.npz)
             ──► VQ-VAE: 64×64 RGB → 8×8 = 64 tokens (codebook 512×256, cosine, EMA 0.99)
             ──► Causal GPT (6 layers, 4 heads, d=256, 19-frame context)
                   predicts: next-frame tokens + reward (3 classes) + done
             ──► "Dream": autoregressive rollout, decoded back to frames
```

1. **Data collection** (`agente_coleta/`): a PPO agent (Stable-Baselines3) plays CarRacing with 5 discrete actions, with frame skip 4 and frame stacking; episodes are saved as `.npz` (frames, actions, rewards, dones).
2. **Perception** (`models/encoder/`): VQ-VAE trained with MSE + commitment loss (AdamW, lr 1e-4). `results/plot_codebook_usage.py` checks for codebook collapse.
3. **Dynamics** (`models/dynamics/`): GPT trained with cross-entropy on tokens, reward and done.
4. **Policy in the dream** (`models/policy/`, work in progress): train an actor-critic entirely inside the world model and evaluate it in the real game, as in Ha & Schmidhuber.

## Repository layout

```
agente_coleta/      PPO training and episode collection
models/encoder/     VQ-VAE (modules, training, tests)
models/dynamics/    GPT world model: training, inference, rollout evaluation
models/policy/      policy training inside the dream + real-env evaluation (WIP)
extract_tokens.py   encode collected frames into token datasets
results/            figures, slides, codebook analysis
*.sh                VM helper scripts (evaluation suite, experiment runs)
legacy/             early Atari/Pong experiments and one-off scripts (not maintained)
```

## Running it

```bash
# 1. Install PyTorch for your CUDA version first (see requirements.txt), then:
pip install -r requirements.txt

# 2. Train a PPO agent and collect episodes
python agente_coleta/train.py --timesteps 2_000_000 --n_envs 8
python agente_coleta/coleta.py --model_path agente_coleta/ppo_carracing_final.zip --n_episodes 200 --epsilon 0.05 --img_size 64

# 3. Train the VQ-VAE, then encode episodes into tokens
python -m models.encoder.train
python extract_tokens.py

# 4. Train and evaluate the world model
python -m models.dynamics.traingpt --dataset_path dataset_tokens
python -m models.dynamics.eval_rollout --dataset_path dataset_tokens --horizon 20

# 5. (WIP) Train a policy in the dream and test it in the real game
python -m models.policy.train_dream --dataset_path dataset_tokens
python -m models.policy.eval_real_env --n_episodes 10
```

Datasets and checkpoints are not stored in this repository.

## Limitations and next steps

- Open-loop rollouts drift: quality drops about 0.64 dB per frame and fine details blur.
- The policy-in-the-dream stage is still being developed.
- Next: closing the loop (train in the dream, evaluate in the real game) and comparing against a random-policy baseline.

## References

- Ha & Schmidhuber, *World Models*, 2018. https://arxiv.org/abs/1803.10122
- van den Oord et al., *Neural Discrete Representation Learning* (VQ-VAE), 2017. https://arxiv.org/abs/1711.00937
- Micheli et al., *Transformers are Sample-Efficient World Models* (IRIS), 2023. https://arxiv.org/abs/2209.00588