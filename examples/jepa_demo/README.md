# Tiny JEPA world model

This built-in example is an **action-conditioned Joint Embedding Predictive
Architecture** teaching model for ModelView Studio. It is not a trained
benchmark or a downloadable pretrained backbone.

## Forward path

1. `context_encoder` patchifies the current RGB observation into 4 latent
   tokens (`[2, 4, 16]`).
2. `predictor` adds an embedding for each of 4 actions to the context tokens
   and predicts the next latent tokens without reconstructing pixels.
3. `target_encoder` is an EMA copy whose parameters are frozen. It embeds the
   next observation and supplies the target representation.
4. The demo returns both `predicted_tokens` and `target_tokens`, so Tensor mode
   and Trace can compare their shapes and values. The training objective is the
   distance between these two latent representations; `update_target_encoder()`
   shows the EMA update.

Open the model in **分层架构** to compare the context encoder, target encoder and
predictor. In **动态演示**, run a forward trace, then explore the real shapes and
activations in **动态计算** / **计算分析**.

The inputs are deterministic synthetic observations and action ids, not real
world-model data. Weights are generated locally by `make_weights.py` with a
small perturbation between target and context encoders.
