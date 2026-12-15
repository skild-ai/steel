# Build a looped mechanism

> **Goal:** a looped mechanism on Steel whose closures are declared as intended, solved by the path that suits it, and shown to hold and still move over the whole task at the world count you run.
> **Use when:** building, importing or tuning a mechanism with loop closures (four-bar, gripper, closed-chain leg, walker, scissor, Hoberman), or when a looped scene's closures open, jam, go non-finite or run slowly.
> **Done when:** every declared closure is built, the closure-health criteria pass against a reference run, the example's check passes at the shipping settings with zero dropped rows, and the chosen solve is written down with its reason and cost.

**Inputs.** An example with loop closures (`uv run python -m shelf list` from `examples/`), or your scene made into
one ([add-an-example](../add-an-example/README.md)); the world count you will run; what the mechanism must do (its
driven motion and output); the closure-gap and hinge-axis bounds the task needs. Read the site's
[Looped linkages](../../../site/src/content/docs/guides/looped-linkages.mdx) guide first: how closures are declared,
the solve table, the rows worth pruning and the failure modes.

**Two tool paths.** `shelf` presets and `shelf trial --settings` take `SolverSteel` constructor arguments only, so
they cover the sweep and pre-elimination. The direct closure solve is selected through the private
`kernel_overrides` seam, which a preset cannot set: try it in your own script that builds the example's model, as
[choose-closure-solve](../../steps/choose-closure-solve/README.md) shows, and measure it with the same helpers.

## Steps

1. [run-trial](../../steps/run-trial/README.md) at the current preset with `--seconds 1 --no-check`, to see that the
   scene builds and how many closures Steel made (`facts.episode.structure.connect_rows_joints`).
   - Fewer closures than you declared, or a `build_error` about a loop-closing joint's type or about two
     articulations → fix the declaration (guide, "Declaring a closure"); no setting changes it.
   - A loop that is open at the start (`loop_gap_max_m` already large in this 1-second trial, or a kick on the
     first frames) → the closing joint's two frames do not coincide at the authored pose; fix the frames.
2. [choose-closure-solve](../../steps/choose-closure-solve/README.md): the path and its starting settings, and a short
   build check at the shipping world count.
3. [measure-closure-health](../../steps/measure-closure-health/README.md): the candidate against a reference with
   twice the substeps.
   - Gap too large on the sweep → [tune-one-knob](../../steps/tune-one-knob/README.md): double `iterations`, then
     substeps; try `enable_bilateral_preelimination` where it fits.
   - Gap too large on the direct solve → one change at a time: `closure_direct_eps` toward `1e-4` (not below), then
     `baumgarte` toward 1.0-1.3, then substeps. Keep `iterations` at 1 and `closure_direct_contact_refinements` at 1.
   - Travel short of the reference (a jam) → check that hinge axes meant to be parallel are exact copies; on the
     direct solve, compare with the sweep at the same substeps. A loop that jams in both is the model.
   - Non-finite frames at a flat or folded pose → the sweep (choose-closure-solve, scissor row).
   - Contact spikes under the direct solve's `"elim"` or `"sweep"` mode that grow with the world count → double
     `closure_direct_contact_sweeps`, up to 16 or 32.
   - None of these, or the cause is unclear → [debug-instability](../debug-instability/README.md) with the trial.
4. Make it cheaper while it stays healthy, one change at a time, re-running step 3 for each
   ([tune-one-knob](../../steps/tune-one-knob/README.md) for preset settings):
   - prune rows that never act (guide, "Rows that never act"): a finite `joint_limit_activation_gap`,
     `contact_gap_gate` or the pipeline's `speculative_contact_gap_max`, `contact_friction_gap_max=-inf` where every
     contact is frictionless, `closure_direct_contact_refinements=0` on the direct solve;
   - fewer substeps (with `velocity_terms_theta=0.5` on passive swinging loops, or `drive_stiffness_theta=0` with
     stiff PD drives and impacts);
   - point friction (`friction_anchor_beta=0`) where nothing is held and trajectory accuracy on the ground does not
     matter; `parallel_tree` on and off.
5. [size-capacities](../../steps/size-capacities/README.md) at the shipping world count: closure rows share the
   articulation family with limits, drives and contacts (and stay there on the direct solve). Then pass the measured
   peak plus a margin as `articulation_constraint_max`.
6. [check-example](../../steps/check-example/README.md) with the final `[steel]` table (sweep or pre-elimination).
7. [benchmark-throughput](../../steps/benchmark-throughput/README.md): the chosen path against the next-best one
   from choose-closure-solve (for example the direct solve against the sweep), both passing step 3, at the shipping
   world count; add `--solver mujoco` or `--solver kamino` for reference where the example has those presets.
8. [render-and-grade](../../steps/render-and-grade/README.md) for the scene, then
   [visual-review](../../steps/visual-review/README.md): a loop that tilts out of its plane, a link that lags its
   drive or a mechanism that stops can pass every number.

## Before shipping

- The shipped settings, not cheaper test settings, pass step 3 and the example's check at the shipping world count.
  On the direct solve the dense closure kernel is chosen by the world count, so a run at another count can take
  another kernel and part from it at float32 rounding.
- The settings reached the solver: `trial.json` `facts.solver_kwargs`; for a script, print the solver's resolved
  options, and remember that `kernel_overrides` ignores misspelled keys without an error.
- A floating mechanism compared with a reference or another solver runs with zero free-root angular damping, and
  the report says so.
- Physics the task relies on stays on: joint limits, friction that holds a grasp, collision between the
  mechanism's links. If a path needs one of them off, it is the wrong path for this scene.

## Deliverables

The `[steel]` table in `presets.toml` with a comment per setting saying why (the path and the facts that chose it),
or, for the direct solve, the script and its `kernel_overrides` dict; the closure-health rows of steps 3-4
(candidate and reference); the throughput comparison of step 7; the gallery for the scene; and a short report:
path, settings, health numbers, cost, what was rejected and why, and which missing measurements (momentum drift,
drive tracking) were skipped.
