# Capsule CBF research snapshot

Frozen low-score atlas selection, JAX FK, and QPAX QP for offline research.
The package does not command a robot. This is not a certified safety system.
The demonstration reproduces the five-capsule synthetic scene; the editor saves
capsule configurations compatible with the controller.

Install from this directory with `pip install -e .[ui]` (on PowerShell quote
`'.[ui]'`). Start with `python -m capsule_cbf.demo` or
`python -m capsule_cbf.editor`. Both accept `--urdf` and `--config`; the editor
also accepts `--mesh-root`. The editor is tailored to the provided OARBot Kinova
link naming and package://oarbot_description meshes, not arbitrary URDFs.

`Controller` takes the URDF, capsule config, point cloud in the specified fixed
reference frame, joint names, selected capsule names, atlas resolutions and
velocity limits. `step(q, nominal)` returns the filtered velocity and diagnostics.
Pass radians and radians/s; geometry uses metres. Call once before enabling a
control loop to compile JAX. Scene size, capsule topology and atlas resolution
affect JAX compilation. No ROS nodes are included.

From the repository directory, run `python -m unittest discover -s tests -p
test_frozen.py` to check 15 saved reference states. `versions-tested.txt` records
the local tested dependencies. This source-tree release expects `assets/` and
`configs/` beside the package; a standalone wheel with embedded assets has not
been produced.

The original demo uses five named capsules, a 3 cm score neighborhood, a 1 mm
score threshold, 5 cm safety distance, alpha 2 and 100 total CBF rows. Exceeding
row capacity or QP failure raises an exception. Whole-cloud residual checks are
enabled by default but are diagnostics, not constraints. No forward-invariance
guarantee is made for unselected points or for hardware. Joint position limits,
stale feedback, watchdog, emergency stop, obstacle motion and robot communications
must be handled and verified separately before any physical deployment.

The regression comparison `tests/compare_original.py` needs the original research
workspace and is only a development check; runtime and UI do not import it.
