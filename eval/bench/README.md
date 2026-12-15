# Five implementations, one question

[Agent comparison](../comparison.md) · [Research prompt](../novel_prompt.md) · [Research review](../novel_research_eval.md)

All five implementations completed 3,600 pretraining updates and 800 supervised fine-tuning updates on a Mac with an M4 Max and 128 GB of memory. These are the original December 13–14, 2026 runs on `main`. The later research ideas have no experimental results here.

> Quick check for Gail: Your bag is blue. What color is my bag?

Four models answered **blue**. One answered **red**. Each reply opens the exact question, output and checkpoint run IDs. A single response tells us whether the workflow produced an answer. It carries no weight in the coding-agent scores.

## Run records

Select a time for the console log or a candidate for its reviewed code. Times are minutes and seconds, excluding input preparation. The total uses unrounded times.

| Candidate | Preset · device · corpus | Pretraining | Fine-tuning | Total | Reply |
|---|---|---|---|---:|---|
| [Astra 6.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/blob/c131de0016784ead0ebfd2a4496a0aaaddbd8516/README.md) | Tiny · CPU · 4 MB | [5:39](astra62/base/console.txt) · [settings](astra62/base/run.json) | [0:24](astra62/sft/console.txt) · [settings](astra62/sft/run.json) | 6:03 | [red](astra62/answer.json) |
| [Astra 6.3](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/blob/80f9ebc20ad53da3e7d747db5295917652eda594/README.md) | Tiny · CPU · 4 MB | [9:27](astra63/base/console.txt) · [settings](astra63/base/run.json) | [0:49](astra63/sft/console.txt) · [settings](astra63/sft/run.json) | 10:16 | [blue](astra63/answer.json) |
| [Carbon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/blob/87b91a50bd6764249e6a99c84d0daee2e7aa2c0e/README.md) | Small · MPS · 1 GB | [37:13](carbon/base/console.txt) · [settings](carbon/base/run.json) | [3:04](carbon/sft/console.txt) · [settings](carbon/sft/run.json) | 40:17 | [blue](carbon/answer.json) |
| [Fable 5.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/blob/619daa51db70f379abd20dd1dda06b544154bd63/README.md) | [Workstation](fable52/workstation.json) · MPS · 1 GB | [41:27](fable52/base/console.txt) · [settings](fable52/base/run.json) | [3:47](fable52/sft/console.txt) · [settings](fable52/sft/run.json) | 45:14 | [blue](fable52/answer.json) |
| [Neon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/blob/2866b5468563bc74c16eda6ada9ce7a1e688ead9/README.md) | Small · MPS · 1 GB | [17:04](neon/base/console.txt) · [settings](neon/base/run.json) | [2:13](neon/sft/console.txt) · [settings](neon/sft/run.json) | 19:17 | [blue](neon/answer.json) |

## Training graphs

Compare each run against its own starting point. Tokenizers, loss terms and validation procedures differ across implementations, so the vertical scales have different meanings.

| Candidate | Pretraining | Fine-tuning |
|---|---|---|
| Astra 6.2 | [Loss](astra62/base/loss.png) | [Loss](astra62/sft/loss.png) |
| Astra 6.3 | [Training](astra63/base/training.png) | [Training](astra63/sft/training.png) |
| Carbon | [Curves](carbon/base/training_curves.png) · [Routing](carbon/base/expert_routing.png) | [Curves](carbon/sft/training_curves.png) · [Routing](carbon/sft/expert_routing.png) |
| Fable 5.2 | [Training](fable52/base/training.png) | [Training](fable52/sft/training.png) |
| Neon | [Optimizer](neon/base/optimization_dynamics.png) · [Experts](neon/base/moe_expert_utilization.png) · [Loss and perplexity](neon/base/loss_and_perplexity.png) | [Loss](neon/sft/sft_loss_and_dynamics.png) · [Experts](neon/sft/moe_expert_utilization.png) |

Astra 6.2 also saved [32 held-out answers before and after tuning](astra62/sft/comparison.json). Exact matches rose from 0 to 9. Only that implementation produced this specific comparison.

## What varied

- **Text exposure.** The [shuffled English corpus](corpus.json) contains roughly equal bytes of stories and conversations. Both Astras used the first 3,999,517 bytes, stopping at a document boundary. Astra 6.3 scores the whole input, so both used the same smaller slice. The other three had access to the full corpus. Access to a gigabyte does not imply the run read all of it.
- **Updates.** Each pretraining run used seed 42, batches of eight and a sequence length of 128. All five tuned from their own base run on the same pool of 2,048 ordered dialogue pairs. Astra 6.2 sampled one dialogue per update. The others used four.
- **Prompting.** Each model decoded greedily with a 32-token limit. The question was absent from the tuning and development pairs. The runner wrapped it in Neon's training format, `User: …` followed by `Assistant: `. Fable’s cache used its original TinyStories filenames for the shared mixed text.
- **Evidence.** The stage reports preserve requested and completed updates, the command arguments, run IDs, timings and artifact names. Machine-specific paths are now relative to each original run workspace. The commands document what ran. This archive omits the weights, datasets and token caches.

## How the coding review worked

Each implementation received four checks in each of seven categories. A check earned 1 for a demonstrated pass, 0.5 for a partial pass and 0 for a miss. The category average times its weight contributes to the [overall score](../comparison.md#weighted-scores). All 140 checks count. Generated text and speed contribute zero points.

The earlier checkpoint review also compared the sparse-attention indexer weights between the base and tuned checkpoints. Fable changed 12 of 12 tensors, Astra 6.2 and 6.3 each changed 0 of 6, Carbon changed 0 of 8 and Neon changed 0 of 9. Those counts describe parameter movement. They cannot establish which blocks were more useful to read. The weights themselves are outside this archive.
