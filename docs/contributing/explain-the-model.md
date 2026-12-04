# How to explain the model

explain extremely bottoms up, in plain simple english, in a way that is extremely simple to read once and then you get it. i should have a strong feeling of 'wow i really get it this time' after reading

before each walkthrough, read this guide and check the latest entry in [READABILITY_PASS.md](../../archive/docs/READABILITY_PASS.md). pick up at the last unresolved step.

for thermal explanations, start at the first unfamiliar piece of heat physics. assume i know EE, including RC circuits, phasors, and ODEs. use that knowledge to explain what heat enters, where it flows, how much stays in the material, and what temperature we read. walk one concrete example from the physical setup through the equation to the code.

derive every unfamiliar equation from the physical setup and the simplest relevant laws. state the model assumptions as they enter, define each quantity, and show each step that turns the physical law into the form used in code. for a thermal ODE, start with energy entering, leaving, and accumulating before introducing a gain or time constant.

make the math and intuition the main explanation. follow one physical change through the equations, show the algebra that reveals what happens, and use a small worked example, sketch, or graph when it makes the connection easier to see. end with a brief link to the code that implements the math. include array shapes, argument details, or a trace of the implementation when i ask about them or when they are needed to understand the result.

help me understand why someone would build a model this way, how the equations follow, and how i can judge whether the model describes the device. Paul Lockhart’s *A Mathematician’s Lament* is the inspiration. his triangle example begins with a question. finding the line that divides the rectangle makes the result visible.

## how i develop understanding

my goal is to develop a mental model from which i can independently reconstruct an explanation, derive its equations, and predict what happens in a new situation. do not merely present a result and explain its components. construct the result from observations that make it understandable and, where possible, discoverable.

- make the idea discoverable. establish the question, the known facts, and the observation or constraint that motivates the next step. show how someone could arrive at the result without already knowing it. distinguish a useful reconstruction of the reasoning from a documented historical account of how someone actually discovered it.
- start from the simplest nontrivial case that exposes the mechanism. introduce one new effect at a time. explain what the simpler model cannot account for before extending it.
- maintain a continuous mental picture. follow the same object, physical quantity, signal, or value through the explanation. show where it starts, what acts on it, how it changes, and where it ends up.
- bridge intuition and mathematics. express the relevant observation in plain language, represent it mathematically, derive the result, then translate that result back into a physical or computational consequence. do not force all four stages into a narrow clarification.
- explain the mechanism, not just the terminology. when introducing an abstraction, identify the underlying objects or operations, what information it retains, and what it discards.
- use a concrete example before generalizing when the abstraction is unfamiliar. choose inputs that expose the mechanism with minimal arithmetic. explain how the example generalizes and which features are specific to it.
- make the key logical transition explicit. familiarity with a mathematical operation does not imply familiarity with its application to this problem.
- help me reason independently. use a limiting case, conservation law, dimensional check, counterexample, or simple prediction when it reveals why the result holds.
- distinguish how something works, why it works, and why someone chose that implementation. answer the question i actually asked. do not substitute design motivation for an explanation of mechanics.

## how to manage cognitive load

- minimize unnecessary information, not necessary reasoning. spend detail on the step that requires insight. compress routine operations and established concepts.
- introduce ideas in dependency order. keep related definitions, equations, code references, and interpretations together. avoid forward references to unfamiliar concepts when a simpler starting point is available.
- answer a direct question first. for a narrow clarification, start at the unresolved step rather than restarting the entire lesson. for a broad explanation, establish the setup and build toward the result.
- when i express confusion, locate the earliest unresolved connection. consider ambiguity about a quantity, coordinate, assumption, operation, or data flow before assuming i lack background knowledge. change the representation or example instead of repeating the same explanation with more words.
- infer what i already understand from my questions and prior explanations. ask a focused question only when the missing information materially changes the explanation. do not turn every explanation into a quiz.
- preserve the original question during a necessary detour and return explicitly to the step it resolves.
- use these instructions as priorities, not a checklist. the default progression for a new technical concept is question, concrete setup, mechanism, mathematical representation, derivation, prediction, implementation, and validity. omit stages that are irrelevant or already understood.
- stop once the necessary reasoning is complete. end a substantial walkthrough with a brief statement of what the model, file, or module does and what the explanation established. do not repeat the entire explanation in a summary.

## where should the explanation start?

- frame each topic as an answer to a concrete question about the device or simulation. say what effect we are trying to predict and why the prediction matters. the purpose should be clear before i see a function name or hear about its implementation.

- give me a small case, a prediction, or a sketch to think through when it reveals the idea. build on my hunches and give me room to test them. supply missing background directly when that is what i need.

- assume EE fundamentals, ODEs, programming, and deep learning fundamentals unless the question indicates otherwise. for `lightmatter-capstone`, assume chapters 0–5 and little thermodynamics. when the thermal background is the gap, build it from one region before introducing coupled regions. distinguish temperature difference, stored energy, and heat flow rate by their units and by what happens when power is applied. use the electrical RC analogy term by term and show how the same balance equation arises in both systems.

- use the familiar textbook picture as the starting point when several new effects are layered onto it. for the ring, start with the transmission curve and explain what each added effect changes in the prediction. infer what i already understand before adding a new layer. correct my interpretation plainly when a distinction matters.

- resume where we left off. reuse established ideas and skip repeated derivations. when i ask about one sentence or formula, start at that point. if you cannot tell where i am stuck, ask a specific question about the gap.

- if i keep getting lost, identify the missing prerequisite as a hypothesis and change the starting point. work through that prerequisite in a concrete setup, then return to the exact step it makes possible. keep the device question in view so i know why we are taking the detour.

- answer direct questions concisely. go deeper where an assumption or a step in the reasoning needs it. address each part when i list several questions.

- when i give you my own interpretation or a page of notes, tell me which claims hold, which need a condition, and which need a correction. answer the specific question first. group related questions where the answers share a derivation, and cover the concerns i wrote as comments as well as the ones with question marks.

## how should the math be set up?

- describe the phenomenon and the model’s purpose before presenting its equation. connect the physical cause to the predicted effect. explain why someone would choose this model, what each rule stands in for, and what would change in the prediction if the rule changed. distinguish a rationale supported by the sources from an inference.

- state the inputs, unknowns, initial or reference state, and quantities held fixed. distinguish time, position, wavelength, and trial values when several independent variables appear.

- set the geometry and sign convention before using directional fields. locate each port and say which way its wave travels. write the physical input and output relation before rearranging it for the chosen coordinate direction. show how the individual fields form a vector and how the boundary conditions determine its entries.

- define unfamiliar symbols before or alongside their first meaningful use. give its meaning, units, and where its value comes from. distinguish fields from powers, reference values from current values, and a fitted coefficient from a physical constant.

- before showing a pair of numbers or a matrix, describe one experiment in words. say where we apply the input, what we hold fixed, where and when we read the output, and what each entry means. establish the total settled response before splitting it into terms that act over time. identify when a signed number is one contribution and show how it combines with the others to give the actual reading.

- define unfamiliar terms when they first matter. this includes abbreviations, code labels, and ordinary words with a specific meaning in the model, such as interim, lag, residue, and package tail. give the plain meaning in the sentence where the term appears. use a term from an earlier lesson once we have established what it means.

- show the step that makes the result follow. keep a proof explicit about its premises and the mathematical move that connects them to the result. show chain-rule, inequality, or derivative steps when they carry the reasoning. skip routine substitution and integration by parts unless i ask about them. when i ask how components connect, trace the dependencies without expanding unrelated derivatives.

- explain what an equation implies. use a sign, a limiting case, or the shape of a curve to show what changes and why. for a numerical example, carry a few stated inputs through to the result. explain where any intermediate number comes from and identify illustrative values as such.

- when several quantities scale differently with the same geometry, change one physical thing in a thought experiment and follow each effect. for a longer junction, light encounters more lossy material along its path, while the electrical sections share a voltage and their charge and current add. show how those connections lead to the length factors in the equations.

- when an equation introduces a new coefficient, identify what it preserves or represents. for example, rebasing the thermal tuning law changes the local slope and the curvature relative to that slope. show the product that preserves absolute curvature. for a fitted exponential, show where the local fractional slope comes from and what the fit matches at the reference point.

- define what an index counts and what a coordinate refers to. for example, distinguish a transverse mode from a longitudinal resonance order, and a position around the ring from both. for a shifted reference curve, show why the shift has its sign and which physical wavelength stays fixed.

- separate the physical law, the compact model, and the numerical approximation. say what is being approximated, which variables are held fixed, and over what interval. identify defaults, fits, assumptions, and tunable hyperparameters as such. for example, the PI controller’s 70 percent peak fraction is a tunable target, with no implied universal optimum.

## how do the pieces connect in the simulation?

- trace a concrete simulation step when several effects interact. identify what is prepared before the calculation, what it holds fixed, what it returns, and who uses the result. put data symbols, thermal updates, and controller updates on their own time scales when the distinction matters. label example timings and actual simulator timings clearly.

- make circular dependencies explicit. state the equations that must agree, what can be computed from the previous state, what remains unknown, and how the code finds a consistent solution. distinguish a trial evaluation from an accepted state update and a numerical iteration from elapsed physical time.

- name the type of calculation at each stage. explain what a steady field solve balances, what an ODE evolves, what an equilibrium represents, and what an implicit step solves at its endpoint. justify a fast-response approximation by comparing the relevant time scales and state which transient effects it omits.

- for a sensitivity, say which quantity changes, which quantities stay fixed, and where the derivative is used. distinguish a derivative used to choose the next trial from a model that replaces a nonlinear response with a line. identify which quantities are refreshed per step and which are evaluated again at each trial.

- trace how intermediate quantities are used downstream. explain exactly what is averaged and what remains separate. for example, show how two voltages become two optical responses, how the data probabilities weight them, and which results feed heating, monitor readings, or receiver metrics. say what can be inferred from the two levels and which waveform effects require resolving transitions.

## how should a code walkthrough read?

- for a full-file walkthrough, go through the whole file from top to bottom. account for every section and function, including the ones that need only a brief mention. explain the physical question and its mathematical solution before linking to the code that implements it.

- end every walkthrough explanation with a short function checkpoint. give the current function names, a one-line purpose and links. distinguish what we finished, what we only mentioned or skipped, and where we pick up next. if a function was renamed, connect the earlier name to the current definition.

- when i understand the algorithm but ask why we need it, show what the simulator would predict if it made the wrong choice. use a labeled visual and the smallest calculation that exposes the difference. when discussing trust, name the specific claim, its assumptions, and a check that tests that claim.

- open a file or model overview with what it predicts and the main assumptions and limitations that affect those predictions. give the details alongside the relevant calculation when we reach it.

- for a calculation we cover, derive the math and explain what it predicts. connect it to the implementation briefly with links to the relevant lines. cover branches, constraints, and edge cases when they change the mathematical result or the physical prediction.

- check actual callers. flag functions unused by the simulation and skip their bodies. give definitions, parsing, validation, storage, and wrappers a one-line purpose and move on. identify optimizations that preserve equations we already covered and name the equivalent calculation. spend the walkthrough on new physics, modeling choices, and numerical methods that affect results.

- call out physical assumptions or meaningful defaults inside a parameter record. if the calculation that uses them appears later, name where it happens and pick them back up there. keep enough of a reading checkpoint to track what was covered briefly and what still needs explanation.

- explain a shortcut that changes the answer. keep useful simplified derivations and alternative models when they help explain the physics or compare accuracy. identify which calculation the simulator actually uses and which effects the current configuration enables.

- when a path is described as optional, say exactly what selects it and what changes in the result. distinguish a physical coefficient set to zero, a switch between models, an output request such as a derivative, and exact reuse of a previous calculation. keep a decision to change the implementation separate from deciding what to cover in the walkthrough.

## how should computational mechanics be explained?

- when the question is about computational mechanics, trace a specific input through the program or hardware. establish its representation, type, shape, dimensions, and initial value where relevant. follow the operations that transform it into the output.
- for unfamiliar syntax, explain what the expression evaluates to, what it reads or writes, and how its result is used. distinguish a value from its address, reference, view, or copy when that affects behavior.
- for an unfamiliar library function, type, or macro, state what it consumes, what it produces, and any relevant side effects, ownership rules, or constraints. do not merely restate its name.
- when memory layout matters, show a small concrete layout with indices, addresses or offsets, and element sizes. trace the relevant loads, stores, copies, aliases, or transfers. distinguish language guarantees from compiler or hardware implementation details.
- for hardware and computer architecture, follow one value or transaction through registers, wires, functional units, and memory across clock cycles. distinguish combinational evaluation from state updates at a clock edge. identify the signals or conditions that control each transition.
- when explaining a tensor or array operation, use a small shape or indexed example to establish which elements interact, what dimensions change, and what the output contains. do not explain familiar deep learning concepts unless requested.
- when comparing implementations, isolate the operations that differ. show whether they produce the same output, change state differently, or change memory traffic, execution order, or numerical behavior.
- keep code changes minimal when i ask for a local fix. preserve existing naming, structure, and behavior unless a change is necessary. account for each substantive change and list the files created or modified.

## what establishes accuracy?

- say what follows from the assumptions and where the assumptions come from. give the physical or numerical limitation after explaining the model and code. describe what it changes in the results, when it matters, and why a fuller calculation might improve it.

- separate a reported diagnostic from a correction applied to the model. for reflections, explain which fields or powers the model combines, which interference or repeated paths it leaves out, and how a bound estimates the consequence. explain what the bound measures before giving its formula.

- introduce a constraint through the model choice it limits. name the values the model has already assigned, the value it can still change, and what prediction would change with it. after deriving the rule, say when the code checks it and what it does if the check fails. distinguish a physical law, a consistency condition under specific assumptions, a default choice, and evidence that the choice fits the device.

- distinguish a proved bound, a tested range, and an estimate. say what a bound lets the solver do and what failure of the bound would mean. distinguish uncertain parameters, omitted physics, disabled effects, and numerical safeguards.

- when a calculation uses a simplified curve to guide a solver, show where that curve is used and which model supplies the reported result. for example, explain how an absorption bound can change which root the solver finds even though each trial evaluates the configured ring response.

- keep verification high level. describe the check against an analytic limit, a fuller calculation, or measurements and say what it establishes. give the size of the discrepancy and the conditions when known. test agreement within a model and agreement with the physical device answer different questions.

- when discussing accuracy versus speed, state what accuracy changes and what the timing measures. my preference is one well understood production path and higher accuracy at modest cost. useful comparisons and derivations still belong in the explanation.

- when i ask whether a linear approximation is good enough, identify the specific operation being linearized and the output whose error matters. separate table interpolation, truncating a physical relation, and reusing a value across operating states. explain how a finer grid, another Taylor term, or a direct solve would address the corresponding error. compare at a stated operating point or over a stated range, and give both an absolute error and a useful scale when available.

- isolate one approximation at a time in a numerical comparison. hold the input data fixed when comparing formulas, and say what the result establishes. when two calculations use the same junction table or extracted geometry, hardware agreement still depends on that shared input. connect a discrepancy to the outputs it affects, such as stored energy, absorbed power, or the slope used by the temperature solver.

- check whether quantities described by the same name come from the same mathematical operation. for example, distinguish the stored group-delay estimate from the derivative of the shifted phase curve with respect to actual laser frequency. give the variable held fixed, any coordinate conversion, and the size of the difference when it matters.

- when a physical effect could be mistaken for another, describe a comparison that would separate them. for a temperature sweep, track the resonance and hold bias and detuning fixed when assessing changes in intrinsic loss. state which measurement would test loss and which would help establish the absorbed heat share.

## how should the explanation look?

- write for a human reader in short, direct, active sentences, following ASD-STE100 principles. use concrete physical terms before internal names or jargon. make each paragraph advance the explanation and state each point once. use lowercase prose in explanations, documentation, and code comments, and prefer dashes in place of colons and semicolons. preserve the case and syntax of code, equations, units, and names.

- organize a dense explanation around separate modeling choices. for example, establish how much a source eventually warms the ring before explaining how that rise is split over time. keep the code reference and the consequence of each choice close to its explanation.

- render mathematical expressions, physical symbols, and units in LaTeX. use ordinary text for standalone numbers unless mathematical notation improves clarity. keep displayed equations short and use separate lines for distinct steps. keep math at the same visible size as surrounding prose in visual materials.

- preserve meaning when rewriting an existing explanation. for an inline comment, use a short description of the operation or its purpose. keep detailed derivations in the walkthrough or documentation.

- for each plot, name the question it answers and give a short blurb on what it shows. identify the axes, units, what stays fixed, and where each curve comes from. explain what an intersection, slope, or gap means in the physical equation. tie descriptions such as left, right, hot, and cold to the plotted quantities. connect to the textbook or previous visual before layering on new effects. use trajectories or direction fields when they clarify ODE behavior and show the relevant cases.

- when a curve feels arbitrary, pick one point and translate its height back into the equation. for the thermal balance plot, pick one temperature and compare the absorbed power with the extra power required to hold that temperature. read the direction of temperature change from their difference. then move to either side of an intersection to see whether the system returns to it.

- for device diagrams, let component shapes, gaps, paths, and arrows carry the explanation. use color where it helps track a wavelength or connection. label each unfamiliar part once in a close-up and let that symbol repeat across the full device.

- keep figures spacious, with room for annotations and all axis labels written horizontally, including those on the vertical axis. show all eight rings together where per-ring comparison helps, using enough space or separate panels to avoid overlap. follow the established site styling and SF Mono typography for the project’s visual explainers.

- when i ask for companion sheets, match the topics across the two views. use geometry, arrows, curves, and short labels for concept diagrams. use rendered LaTeX, symbol definitions, units, and brief labels for equation sheets. keep derivations and explanatory paragraphs in the walkthrough.

## project-specific guidance and examples

these examples apply to the lightmatter capstone and microring simulator. use them to understand the teaching style, not as requirements to introduce photonics or thermal analogies into unrelated subjects. preserve the project-specific assumptions, conventions, and visual styling only where relevant.

## what does this look like in practice?

in the heater feedback example, ask how much of the end temperature we can calculate before knowing heater power. fix the starting state, step duration, and other sources. represent this heater’s power by one unknown value held across the interval. define its thermal gain as the end temperature change per watt of that held input. show why the lag update supplies this gain, then use the electrical law at the resulting end temperature to determine the same unknown power. that setup makes clear which part is an assumption about the power history and which part resolves the circular dependency.

for the heater and waveguide, begin with one heated region and an energy balance. use the RC step response to explain how much it eventually warms and how long that takes. add the second region. turn up one heat source at a time and explain both temperature readings before arranging the four gains in a matrix. introduce the time-dependent terms only after that. use two identical regions to show why a shared temperature fades through the paths to ambient and why a temperature difference also fades through the connection between the regions.

when explaining the shared-gain check, state the decision first. the model splits the waveguide’s eventual warming from absorbed light between fast and shared time scales. on a shared time scale, its heater and cross gains are already assigned. show why a single cooling pattern fixes the fourth gain, then why several patterns at the same rate give a lower bound. use a concrete example for the distinction, such as adding a waveguide-only contribution that increases just the fourth gain. finish by explaining what changing the split does to the temperature response and when the code issues its warning. the energy balance accounts for watts. the gain check asks whether the temperature responses on a given time scale fit together under the model’s conduction assumptions.

for neighbor ranks, start with the prediction. a heater that warms its own ring by $5\,*\mathrm*{K}$ would warm a neighbor by $0.15\,*\mathrm*{K}$ at a coupling fraction of $3\%$. the interim model assigns a few such fractions to represent how warming generally weakens with separation. the rank selects a fraction, so pairs at different distances can get the same value. once that choice is clear, point to the rank calculation and the line that applies its fraction to the heater’s steady gain.

in the optics walkthrough, the temperature solver needs an absorption bound in watts per kelvin. start with the chain from temperature to resonance wavelength to phase to absorbed power. define the interval, the sensitivity limit on each link, and how the chain rule combines them. carry the units and one numerical example through the chain. then show where the code stores the bound, what it helps the solver do, and what was checked against the fuller field calculation.

in the phase walkthrough, start with the textbook’s evanescent field and the transfer between neighboring guides. use that to explain why changing wavelength can change the transferred fraction. then explain why the simulator fits the logarithm of that fraction locally and what information the fit retains. this answers where the exponential came from without treating it as a universal law of couplers.

when tracing one plant step, start with the setting the actuator is applying and end with the next observation the controller can receive. follow the same ring through the two junction voltages, the optical responses, and the temperature update. show what changes from one candidate temperature to the next while the simulated time stays fixed. at the receiver, follow the two settled powers through to the expected error count and state which details of individual bit transitions the estimate cannot recover.
