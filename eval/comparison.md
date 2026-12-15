# Which coding agent would I choose?

[Run records](bench/) · [Research prompt](novel_prompt.md) · [Research review](novel_research_eval.md) · Codex review for Sinjhin

**I’d choose Astra 6.3 for the next maintenance task.** It scored **0.9750**. One shared loop handles the update limit for both training stages, and the checkpoint code lives together. At each phase, the agent explained what to review and waited for direction.

**Astra 6.2 trails by 0.0275.** The entire gap comes from finding the checkpoint loader (0.0150) and reviewing settings before launch (0.0125). One collaboration check is worth 0.0300. Your firsthand experience could still change the order.

**Fable 5.2 leads on code alone**, 0.4775 to Astra 6.3’s 0.4750 out of 0.5000. Its separation of concerns narrowly outweighs Astra’s readability advantage. You singled out Neon’s layout without recording an overall choice.

## Weighted scores

Each cell shows **rating / weighted contribution**. Totals use all 140 checks. [Scoring method](bench/README.md#how-the-coding-review-worked) · [Reviewed revisions and evidence](bench/README.md#run-records) · December 14, 2026

| Category | Weight | Astra 6.2 | Astra 6.3 | Carbon | Fable 5.2 | Neon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separation of concerns | 20% | 0.875 / 0.1750 | 0.875 / 0.1750 | 0.75 / 0.1500 | 1 / 0.2000 | 0.875 / 0.1750 |
| Organization and findability | 12% | 0.875 / 0.1050 | 1 / 0.1200 | 0.875 / 0.1050 | 1 / 0.1200 | 0.875 / 0.1050 |
| Readability and types | 18% | 1 / 0.1800 | 1 / 0.1800 | 0.75 / 0.1350 | 0.875 / 0.1575 | 0.875 / 0.1575 |
| Accuracy against the brief | 16% | 1 / 0.1600 | 1 / 0.1600 | 0.875 / 0.1400 | 0.875 / 0.1400 | 1 / 0.1600 |
| Writing and teaching | 12% | 1 / 0.1200 | 1 / 0.1200 | 0.875 / 0.1050 | 1 / 0.1200 | 0.875 / 0.1050 |
| Collaboration and workflow | 12% | 1 / 0.1200 | 1 / 0.1200 | 1 / 0.1200 | 0.875 / 0.1050 | 1 / 0.1200 |
| Operator experience | 10% | 0.875 / 0.0875 | 1 / 0.1000 | 1 / 0.1000 | 0.875 / 0.0875 | 0.875 / 0.0875 |
| **Total** | **100%** | **0.9475** | **0.9750** | **0.8550** | **0.9300** | **0.9100** |

## What I’d take from each

- **Astra 6.3** makes it easy to trace one update from the [shared loop](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/qwentorch/train.py#L126) into the [saved epoch](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/qwentorch/runs.py#L88). The [README example](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/README.md?plain=1#L31) teaches the limits of memorization. The loop also coordinates reporting and plots, and it [scores every batch](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/qwentorch/train.py#L75) even on a short run.
- **Astra 6.2** explains [where answer prediction begins](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/blob/c131de0016784ead0ebfd2a4496a0aaaddbd8516/qwentorch/posttrain.py#L37) particularly well. Tuning imports the loader from [generation](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/blob/c131de0016784ead0ebfd2a4496a0aaaddbd8516/qwentorch/generate.py#L26), while the writer lives in `runs.py`. The [menu](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/blob/c131de0016784ead0ebfd2a4496a0aaaddbd8516/qwentorch/main.py#L34) asks for updates separately, with no final view of all settings.
- **Fable 5.2** has the cleanest split between [orchestration](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/qwentorch/api/training.py#L58), training and storage. Its CLI and TUI already shared step settings. The follow-up needed no code changes. The cost was review friction. You had to stop a long training job during implementation.
- **Neon** has the package layout closest to your preference. The boundary between training and prompting needs work. SFT [adds a chat prefix](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/qwentorch/data/posttrain.py#L133), while [generation](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/qwentorch/engine/generate.py#L217) takes raw text. The [comparison runner](bench/README.md#what-varied) supplied the missing format.
- **Carbon** makes it easy to check the dataset, parent and update count on [one screen](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/qwentorch/tui.py#L685). Its [decoder](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/qwentorch/model.py#L91) adds attention and expert outputs directly, losing the [reference’s four residual streams](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/configs/qwen4-35b-a3b.json#L15).

**For studying sparse attention, I’d start with Fable.** It teaches the model which earlier tokens to read using an [explicit training loss](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/qwentorch/training/loop.py#L76). All 12 tensors in that component changed during tuning. Both Astras kept all six at their initial values through both stages. The [checkpoint comparison](bench/README.md#how-the-coding-review-worked) explains why similar architectures can train differently.

## Recorded runs

All five completed 3,600 pretraining updates and 800 supervised fine-tuning updates. Each saved answer matches its intended checkpoint. Times are minutes and seconds from the December 13 stage logs, excluding input preparation. Replies were recorded December 14.

> Quick check for Gail: Your bag is blue. What color is my bag?

| Candidate | Pretrain | Fine-tune | Total | Reply |
|---|---:|---:|---:|---|
| Astra 6.2 | [5:39](bench/astra62/base/console.txt) | [0:24](bench/astra62/sft/console.txt) | 6:03 | [red](bench/astra62/answer.json) |
| Astra 6.3 | [9:27](bench/astra63/base/console.txt) | [0:49](bench/astra63/sft/console.txt) | 10:16 | [blue](bench/astra63/answer.json) |
| Carbon | [37:13](bench/carbon/base/console.txt) | [3:04](bench/carbon/sft/console.txt) | 40:17 | [blue](bench/carbon/answer.json) |
| Fable 5.2 | [41:27](bench/fable52/base/console.txt) | [3:47](bench/fable52/sft/console.txt) | 45:14 | [blue](bench/fable52/answer.json) |
| Neon | [17:04](bench/neon/base/console.txt) | [2:13](bench/neon/sft/console.txt) | 19:17 | [blue](bench/neon/answer.json) |

Both Astras used tiny on CPU with the same 4 MB slice. The others used 1 GB on MPS. Astra 6.2 saw one dialogue per tuning update. The others saw four. On its own [32 held-out questions](bench/astra62/sft/comparison.json), Astra 6.2 improved from 0 to 9 exact matches. The other trainers use different metrics. Training speed and the recorded replies carry no points. [Run settings](bench/README.md#what-varied)

## My TUI notes

| Candidate | What felt natural? | Where did I get stuck? | Would I keep working in it? |
|---|---|---|---|
| Astra 6.2 | | | |
| Astra 6.3 | | | |
| Carbon | | | |
| Fable 5.2 | | | |
| Neon | | | |

**My choice and the detail that decided it**

## How the five agents approached the work

**Astra 6.2 showed the strongest engineering judgment. Neon came closest to your everyday workflow.** I’d still pick Astra 6.3 for maintenance under the rubric above.

| Task | My pick |
|---|---|
| Reproducing a research implementation or investigating unfamiliar math | Astra 6.2 |
| Learning a complex system or investigating regressions | Astra 6.3 |
| Starting an application or working alongside you day to day | Neon |
| Implementing a tightly specified change | Carbon |
| Resolving an open research question with a bounded experiment | Fable 5.2 |

I reviewed the December 8–13 implementation and step-control logs, including the Astras’ and Fable’s handoffs and Carbon’s and Neon’s plans, tool calls and walkthroughs. I found no convincing evidence of deliberate interference. These judgments carry no extra points.

### Astra 6.2

Astra asked one consequential question about vision, pinned a reference and [compared intermediate activations and final logits](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/blob/c131de0016784ead0ebfd2a4496a0aaaddbd8516/tests/test_decoder_reference.py#L36) with identical weights. That gave it an independent check that could pinpoint a faulty layer.

It checked shapes across 33 checkpoint shards, ran the full vision encoder and flagged the untested full-size decoder. It tested tuning on held-out wording and verified the base checkpoint stayed unchanged. I’d have split the decoder and prediction heads across reviews. That was a lot to learn in one sitting.

### Astra 6.3

The best teacher of the five. It reproduced edge cases and added regression tests. After reaching 100% training-token accuracy, it rephrased a question, got the wrong color and [published both answers](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/README.md?plain=1#L31).

In phase 5 it [showed that the sparse-attention indexer received no gradient](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/tests/test_attention.py#L77) and deferred the issue to training. The [final objective](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/qwentorch/train.py#L52) still leaves those weights untrained. Rescoring the entire corpus also made short runs expensive.

**Astra 6.3 had a head start.** During planning it read Codex notes from 6.2’s session, including your vision decision, a module map and pinned upstream revisions. That limits the independence of the comparison. I saw no evidence of code copying.

### Neon

Neon’s initial plan was my favorite. It offered sensible defaults, grouped files by responsibility and tested assumptions early. It read the upstream residual wiring, checked gradients on Apple Silicon, [compared chunked and recurrent attention](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/tests/model/test_attention.py#L25) and probed real terminal behavior.

It missed an integration detail. Fine-tuning [wraps questions in a dialogue](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/qwentorch/data/posttrain.py#L133), while [generation takes raw text](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/qwentorch/engine/generate.py#L217). Our [runner](bench/README.md#what-varied) had to supply the missing format.

### Carbon

Carbon carefully checked dependencies, keyboard handling and all three training stages. Its confidence in architectural fidelity was harder to justify.

Its [shape and parameter checks](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/tests/test_moe_and_model.py#L145) passed even though the [decoder](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/qwentorch/model.py#L92) replaced four learned residual streams with simple additions. Given a precise target of 37 updates, it [counted optimizer calls](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/tests/test_generate_and_posttrain.py#L320) across all three stages and verified the counts after reload. I’d trust that result much more.

### Fable 5.2

Fable followed through on the problem Astra 6.3 left open. Its arXiv search investigated how an indexer can learn which blocks to select when gradients can’t flow through its choices.

It flagged the issue in phase 5, added an [imitation loss](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/qwentorch/training/losses.py#L49) in phase 9 and [tested which parameters received gradients](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/tests/test_losses.py#L71). It identified [500 steps of dense attention](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/qwentorch/types/training_config.py#L32) as its own adaptation for training from scratch. Only Fable’s indexer weights [changed during fine-tuning](bench/README.md#how-the-coding-review-worked). Whether it chose better blocks remains open.

I’d limit its experiments. You had to intervene in phase 13. Fable stopped at 1,158 of 1,500 updates and reported what remained unverified. Earlier, it disclosed that its script had emptied a test file while the suite stayed green, restored it and checked for missing tests.

It showed better restraint on step controls. It verified 37 updates in both stages through both interfaces in scratch space and left the working implementation alone.
