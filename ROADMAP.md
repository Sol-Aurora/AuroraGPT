# Maintenance scope

The CPU study covers next-character learning, restart equivalence, count baselines, seed sensitivity and replay. Keep the demo small enough for a laptop.

- Feature development is frozen for v0.2. Focus on bug fixes, compatibility and reproducibility. Run Linux CI on each change.
- On dependency changes, repeat the CPU study and investigate drift before replacing any reference data.
- Consider more independently authored documents only if stronger generalization claims become a goal. Keep a blind test set separate from probe data.

GPU support and model scaling are outside the current scope.
