# Optional CPU semantic similarity

The default workflow requires only Python 3.9+ and works without network access.
It uses exact/alias skill evidence and the transferability knowledge graph.

For an optional additional signal inspired by the original TalentMind
semantic matching engine, use the trusted local `all-MiniLM-L6-v2` Sentence
Transformer model. Setup is separate and may require internet access and
storage. The buyer must decide whether to install the dependencies and
obtain the model; the skill never performs this setup automatically.

In a user-managed Python environment, the optional dependencies are listed
in requirements-optional.txt. Obtain the model through the official
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 page, review
its model license and files, and use a trusted local model directory
containing modules.json and model.safetensors.

Example for an extracted local copy with that model already set up:

    python scripts/review.py --input examples/request.json --model-dir /path/to/all-MiniLM-L6-v2

This uses CPU, local-only model loading, disabled remote code, and
safetensors weights. Do not point it at a model directory supplied by
an unknown third party. No model weights are bundled. A model failure is
an explicit error; it never silently switches to a remote model. Use the
default mode if the optional model is not available.

Semantic similarity is an experimental skill-label text signal only; it
never alters the coverage percentage or produces a hiring decision.
This release has unit-tested the optional interface with a synthetic
similarity function, not validated actual model inference or model quality.
