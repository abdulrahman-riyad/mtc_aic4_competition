"""Training package.

Avoid importing training-only utilities at package import time. Evaluation code
imports modules from ``lib.train.data`` for shared image helpers, and pulling in
``MultiGPU`` here forces tensorboard-related training dependencies during test.
"""
