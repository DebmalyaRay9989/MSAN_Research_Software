# Contributing

Use a branch and explain the scientific question in your pull request. Include the commands you ran, the affected stages and any changes in denominators, customer grouping or seed pairing. Follow the [verification steps](README.md#verify-the-snapshot).

Preserve historical stage directories. Put new experiments in a new stage and document the inputs, fallback rule and limitations. Use synthetic examples for tests. Review staged files with `git diff --cached --stat` before pushing. Keep customer identifiers, local credentials, private arrays and checkpoints outside Git.
