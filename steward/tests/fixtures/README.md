# Assembly reference fixtures

English | [中文](README.zh.md)

The [Steward defaults after #73](https://github.com/hengliao1972/steward/pull/73) and the [Doro body controls](https://github.com/hengliao1972/steward/pull/71) define the reference in `upstream-defaults.json`. It records both robot models, runtime and fastening defaults, sideboard geometry, the screw-driving call trace, default-branch AST fingerprints and Harness tools and cameras. Visual files use paths relative to `steward/assets`. The comparison allows one machine epsilon of absolute error in Cobot capsule quaternions across CPU architectures.

Set `STEWARD_REFERENCE_REF` to the approved upstream Git ref. Run the following from the repository root with Python 3.11, NumPy, pytest and Node.js available.

```sh
mkdir -p steward/var/upstream-reference
git archive "${STEWARD_REFERENCE_REF:?choose an upstream Git ref}" steward/src \
  steward/dsh/packages/dsh-tool-ego/src steward/dsh/packages/dsh-ego-runtime-client/src \
  | tar -x -C steward/var/upstream-reference
PYTHONPATH=steward/src python steward/tests/fixtures/generate_upstream_defaults.py \
  steward/var/upstream-reference
```

Only this manual generation step needs upstream history. Tests never invoke it. Review regenerated expectations independently; do not update the reference to make an implementation regression pass. The generator reads reference implementations from the exported tree, executes their constructors and driving routine, and uses the same observation/AST projection as the test. AST fingerprints use Python's AST representation, omitting empty type-parameter lists introduced in Python 3.12. This reference was generated and verified with Python 3.11.
