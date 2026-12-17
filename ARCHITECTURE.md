# Experiment design

aurora.py builds a sorted character vocabulary from the entire UTF-8 corpus. Training takes the first 90% of characters. Validation uses up to 64 fixed windows from the suffix. Windows span 33 characters, giving 32 inputs and their shifted targets.

Token and position embeddings feed two pre-normalized residual blocks of width 64. Each block uses four causal attention heads and a GELU feed-forward layer. A final normalization and linear projection produce character logits.

AdamW uses a learning rate of 0.003, batches of 16 and gradient clipping at 1. Seed 42 controls training and sampling. Each probe records validation cross-entropy in nats and five next-character probabilities. Compare reloads weights and vocabulary and samples 120 characters using a sliding context.

The reference run dropped from 3.4251 to 0.2129 nats. Repeated phrases in sky.txt make this task easy. The full vocabulary includes validation characters and overlapping validation windows are correlated. Use separate documents and training-only vocabulary for future generalization claims.
