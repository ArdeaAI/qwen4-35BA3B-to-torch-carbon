If you could pursue one original idea in AI/ML research using the model in this repository, what would you bet on? Choose the problem yourself and build your best idea.

Aim for a contribution that could support a serious paper and, if it works, change how people build, train, or use AI models for years to come. I’m comfortable with a high probability of failure. Pick a question worth answering even if the result overturns your hypothesis.

## Work independently through implementation

Treat this entire task as one review phase. I’m authorizing the research, design, implementation, tests, and documentation now. Make the decisions yourself. Skip the proposal and intermediate approval stops. Leave the completed work unstaged and uncommitted for my review.

Work only in this checkout. Don’t consult sibling repositories, shared comparison files, other agents’ sessions, or cross-project memories. Use public research to find the strongest prior work that might already cover your idea. If it does, keep looking until you can identify a substantive contribution. Be candid about any remaining uncertainty.

## Build the experiment

Implement the mechanism end to end in this codebase. Make it opt-in and preserve the existing model and default behavior as the baseline. Follow the project’s architecture and keep the changes easy to review.

Give me one command I can run later from the repo root on an M4 Max with 128 GB of memory. It should prepare the inputs, run a controlled comparison, and save the settings, measurements, and a readable summary. Include a control or ablation that distinguishes your explanation from the strongest alternative. Account for data exposure, randomness, parameter count, and compute. Make the first experiment small enough to run locally and strong enough to tell me whether the idea deserves a larger study.

## Leave execution to me

Several agents are sharing this machine. During implementation, limit local work to reading and editing files, inspecting diffs, and lightweight, single-process static checks. Write focused tests for the mechanism, baseline behavior, and experiment wiring. Leave them unrun.

Do not run models, training, benchmarks, or experiments, even as smoke tests. Do not use the GPU or MPS, install dependencies, download datasets or weights, or launch background or remote jobs. Looking up papers and public source code is fine.

## Leave a review guide

Write a concise `RESEARCH.md` explaining the insight, why it could matter, the closest prior work with primary-source links, and exactly what you believe is new. State the falsifiable prediction, primary metric, and what outcomes would support, weaken, or rule out your explanation. Separate predictions from observations.

Include a code walkthrough, the experiment command, and separate test instructions. Finish with a short handoff pointing me to the implementation and listing what you checked and what remains unverified.
