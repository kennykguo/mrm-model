# Help me verify the model and run my own experiments

My first priority is model accuracy. My second is a high-level understanding of the entire codebase and how its parts fit together. I should be able to set up an experiment on my own, run it on one device or across many worlds, interpret the results, and trace a surprising number back to its source.

## Start from what I know

I've fully read `mrm/plant/optics.py`, `phase.py`, `thermal.py`, `selfheat.py`, and `electrical.py`. I've skimmed `laser.py`, `sensing.py`, `datapath.py`, and all of `mrm/waveform/`. I already know where those components enter the model. I also understand the interface in `examples/controllers/template_python_controller.py`. Treat everything else as new to me.

Keep controls behind that interface for now. I need to know how to select a controller or run open loop, what the plant and controller exchange, and how that choice affects the result I'm reading. Give me one map of the repository. For each major part, tell me what goes in, what comes out, who uses that output, and where I'd look if I wanted to change it. Show where offline work joins a live run and where recorded outputs reach validation and replay. Introduce deeper detail when it helps me answer a question about a real experiment.

## Verify the model and simplify its choices

This codebase was written by a coding agent. Treat its code, comments, docs, and earlier edits as potentially wrong until checked. Verify important claims against the implementation and reproducible runs. For physical accuracy, use independent calculations or measurements where available. Tell me which conclusions have been tested, where the model misses, and what those misses mean for an experiment. A golden trace establishes whether a previous simulation can be reproduced. A held-out measurement tells me something about agreement with hardware.

I want uncertain **device properties** to vary. I want normal experiments to use one best-supported calculation for each physical effect. For example, two worlds can have different resonance splitting and still use the same optical equations. Where the evidence is inconclusive, document the assumption and show how sensitive the result is to it.

## Write the experiment guide in LaTeX

Give me the editable LaTeX source and a compiled PDF. Organize the guide around one physical question and carry it through one worked example. I should be able to follow it from the repository root with the files and commands on the page.

1. **Choose the device.** Start from a shipped preset. Show which file I edit to make my own setup, how units and overrides work, and where I can check the resolved parameter values used by the run.
2. **Define the scenario.** Show what changes over time. Walk me through creating a disturbance of my own, including its signal, magnitude, units, start time, and duration.
3. **Write and run the experiment.** Show how I connect the preset and scenario, choose the initial state, set the duration and scoring window, and select the signals to record. Give the exact command, expected output files, and a simple check that my disturbance actually occurred.
4. **Run multiple worlds.** Start with one nominal device, then run the same question as a deliberate parameter sweep and as a Monte Carlo experiment. Explain the difference between a ring and a world, which quantities are shared or independently drawn, what the seeds reproduce, and how worlds are batched and distributed across threads. Show where I find one world's result and a summary across worlds.
5. **Read the result and replay it.** Follow one quantity from the experiment input through the saved trace, the reported metric, and the web replay viewer. Identify the world, ring, units, time interval, and any averaging or sampling. Explain why a final frame can look fine after a large excursion. Show exactly how I get *my own run* into the viewer, including any export or registration step and any limits on which runs it can display.

Run the worked example yourself. Use actual results in the guide and check that the values on the page agree with the saved files and replay. Make the web replay viewer the highest priority among the interfaces for reading a run.

## Organize the docs and update the README

Make the README my entry point. Give me a short route to a first run, a custom setup, a Monte Carlo run, the replay viewer, and the guides. Review all of `docs/` from my perspective. I should be able to find an answer by the question I have, even when I don't know the subsystem's name.

Be strict about human readability. Use plain language, define unfamiliar terms when they first matter, and carry a concrete example through the explanation. For example, when a plot says “lock error,” tell me what the reference is, what a plotted point represents in time, and what the units mean. Keep a single clear explanation of each idea and link to it. Retain any assumption or caveat that could change how I interpret the result.

Keep the current reading path short. If I don't need to read a document to understand, run, or assess the current model, move it into `archive/`. When a long research note contains one finding that still matters, bring the finding, its limits, and its source into the current guide, then link to the full archived note. Keep references and instructions actively needed to verify or reproduce a result easy to reach.

Much of the provenance research already exists. Aggregate it into a concise companion LaTeX document and PDF, with links to the detailed sources. Cover calibration, held-out validation, optical mode and coupling extraction, thermal finite-element analysis (FEM/FEA), and finite-difference time-domain (FDTD) studies. For each, tell me where it happens, what it produces, which results the running model actually consumes, and which results were cross-checks. Make measured, fitted, simulated, and assumed quantities easy to distinguish.

## Finish the source cleanup and all three lint stages

The strict lint migration is scoped to `mrm/`. Apply all three stages throughout that package. Fix the Ruff and structural documentation findings. Read each function in isolation as required by `AGENTS.md`, complete the package-wide semantic review, and use judgment on its advisory findings. I want explanations that help me understand why a calculation or branch is there.

Add enforceable rules for splitting oversized modules and removing function aliases. Split large files by responsibility so I can predict where a calculation lives. Give each function one canonical name, remove the alternate names at the bottoms of files, and update callers, tests, examples, and docs together. Verify behavior through the public run paths after moving or renaming code.

## Make tests, tools, and other folders easy to navigate

Outside `mrm/`, my priority is organization. Group tests by the question they answer and tools by the job they do. Make it clear where each belongs in the workflow.

For a test, I want to find why it was created, what behavior or measurement it checks, which implementation or experiment it covers, and how to rerun it. For a test run, I want a searchable record of what actually ran, when, and which checks passed, failed, or were skipped. Use stable test names to connect that record to the test and its rationale. Keep outcomes in the generated run report so I can find the evidence without maintaining a second list of results by hand.

## Move retired material into the archive

I want the main codebase to contain what I need to run, understand, verify, and reproduce the current model. Move material that has outlived that role into `archive/`. Examples include superseded implementations, retired experiments, and old guides whose instructions no longer match the code.

Before moving anything, check who still uses it, including experiment files, command-line tools, tests, and documentation. An offline solver that produced a current parameter or an independent calculation that checks the physics still has an active role. For each move, update affected paths and the archive index, explain why the material was retired and where its replacement lives if there is one, and verify that the affected workflows still work.

## Commit at meaningful milestones

Commit periodically, but keep the commits sparse. Group related, verified changes into a few coherent commits. Use short messages with simple verbs and concrete words, such as `Add the experiment guide` or `Split the thermal solver`.

Check the worktree and staging area at the start so you can distinguish my existing edits from yours. Commit the finished work for this goal. Preserve unrelated edits. At the end I want **no staged changes**. Verify the final Git status and confirm that `git diff --cached --exit-code` succeeds.

## What completion means to me

I can explain in my own words how the major parts of this repository fit together. I can take a physical question, choose a device, write a new scenario and experiment, run it reproducibly on one or many worlds, and explain a result from the trace or replay. If I doubt that result, I know where to find the equation, the input value and its evidence, the relevant test and its last recorded result, and the model's known limitations.
