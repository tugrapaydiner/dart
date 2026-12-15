# DART v0.4

DART implements **greedy speculative decoding** with a single target model.
It drafts candidate tokens from the current request, verifies them in a
single forward pass and keeps the longest path that matches the model’s
greedy predictions. Adaptive lookup needs no separately trained drafter.

[Quick start](docs/reproduce.md#quick-start) · [Method](#how-it-works) · [Results](docs/reproduce.md#cpu-measurements) · [Cite](CITATION.cff) · [License](LICENSE)

![Mean warm request times on one and two CPU threads. DART v0.4 took 539 and 411 ms, down from 627 and 470 ms for v0.3.](docs/figures/v0.4/latency.svg)

**DART v0.4 reduced warm latency by 14.05% and 12.51% versus v0.3.**

The benchmark uses Supra-50M-Instruct in FP32 at batch size one. Each
[development run](docs/reproduce.md#cpu-measurements) measures eight prompts
twice in reversed method order after warm-up. We average the per-prompt
median times, including prefill, drafting and verification. Setup is excluded.
The runs used different builds, so the gap between columns cannot isolate
the effect of thread count.

<br>

![DART v0.4 beat v0.3 on 8 and 7 of 8 prompts, fixed eight on 5 and 4, and the neural control on 0 and 1.](docs/figures/v0.4/wins.svg)

**DART v0.4 beat v0.3 on 15 of 16 prompt comparisons.**

Fixed 4 and Fixed 8 use a fixed draft width. DART v0.4 picks a width or a
tree at each step. A win means lower median latency on the same prompt,
even for a 0.02 ms difference. On two threads, v0.4 split the prompts 4–4 with
Fixed 8 but took 5.54% longer on average. The experimental neural drafter
was fastest overall in both runs.

## How it works

![A greedy step takes one input row. The example linear draft uses four rows and the branching draft uses five.](docs/figures/v0.4/plan.svg)

**Adaptive lookup ranks drafts by estimated cost per token.**

The [lookup planner](dart/drafters/adaptive_lookup.py) searches the committed
token history for an earlier match to the current suffix, up to four tokens
long. It can copy one continuation or branch when two earlier matches lead
to different tokens. If the last token is new, it can propose frequent tokens
as alternative roots. A greedy step is always the baseline.

For a draft $a$ of depth $d(a)$, $L_a$ is the accepted path length.
The planner uses a calibrated verification cost $\hat{C}(a)$ for the
candidate’s row count or tree layout. It skips unpriced shapes and
breaks ties in favor of fewer rows.

$$
\hat{r}(a) = \frac{\hat{C}(a)}{1 + \sum_{j=1}^{d(a)} \Pr(L_a \geq j)}
$$

The sum estimates the accepted length. The extra token is a correction
or a bonus unless generation stops early. For example, if a two-token
draft reaches depths one and two with probabilities 0.8 and 0.5, it advances
2.3 tokens in expectation. It beats greedy on this estimate only if it
costs less than 2.3 greedy steps.

<br>

![The draft proposes red fox sleeps here. The target accepts red fox and replaces sleeps with jumps.](docs/figures/v0.4/correction.svg)

**The first mismatch ends the draft.**

The [block verifier](dart/verification/block_verify.py) runs the pending
token and draft through one causal forward pass. Each row’s highest-scoring
token predicts the next position. Here the first two predictions match
“red fox.” The third predicts “jumps” instead of “sleeps,” so DART commits
“red fox jumps.” It discards the remaining draft because the row that
would verify “here” was conditioned on “sleeps.”

<br>

![The attention mask lets fox read The, red and itself. The verifier keeps The red fox and predicts jumps.](docs/figures/v0.4/path.svg)

**Each branch sees only its own history.**

For the packed order “The, red, blue, fox, sky,” the
[target model](dart/models/target.py) assigns relative positions
`[0, 1, 1, 2, 2]` by depth. The [attention mask](dart/attention/verifier_mask.py)
lets “fox” attend to “The,” “red” and itself. It cannot read “blue” even
though “blue” comes earlier in memory.

The [tree verifier](dart/verification/tree_verify.py) follows the target’s
greedy predictions and gathers only the accepted key and value rows.
The cache now ends at “fox.” DART has already emitted “jumps,” but it
feeds that token into the next call to compute its cache entry.

<br>

![DART v0.4 used 145 trees, 160 linear drafts and five greedy steps across 16 development cases.](docs/figures/v0.4/mix.svg)

**DART chose a tree for just over half of the timed calls.**

On the eight timed prompts, DART chose 96 trees, 88 linear drafts and two
greedy steps. On the four overlap prompts it chose 19 trees and 40 linear
drafts in 60 calls. These choices change within a request. As tokens become
final, the planner updates how often earlier proposals matched at each depth.
Only the first group contributed to the latency comparison.

## Where the time goes

![The neural control emitted 7.06 tokens per call, DART v0.4 1.90, fixed eight 1.89 and DART v0.3 1.79.](docs/figures/v0.4/progress.svg)

**DART v0.4 saved 11 verification calls versus v0.3.**

Prefill produced the first token of each response, leaving 353 of 361 tokens
for the decode loop. Dividing those 353 tokens by 186 verifier calls gives
1.90 tokens per call, up from 1.79 in v0.3. Fixed 8 needed just one more
call than v0.4. Their latency difference also reflects the work inside each
call and the cost of drafting.

<br>

![The neural control emitted nine tokens on 52% of calls. DART v0.4 emitted at least two on 39% of calls.](docs/figures/v0.4/tail.svg)

**Most DART calls emitted a single token.**

Let $K$ be the output length of a call drawn uniformly from a method’s
recorded calls. Each point shows the fraction that reached a given length.
DART v0.4 emitted at least two tokens on 72 of 186 calls. The other 114
calls advanced by one token each.

$$
\mathbb{E}[K] = \sum_{k=1}^{9} \Pr(K \geq k)
$$

No measured call exceeded nine tokens. Summing the nine plotted fractions
therefore recovers the mean tokens per call. The neural drafter reached
nine tokens on 52% of calls by matching eight draft tokens and adding the
target’s bonus token.

<br>

![DART v0.4 emitted 114 tokens in single-token calls, 139 in calls of two to four and 100 in calls of five to nine.](docs/figures/v0.4/yield.svg)

**Calls emitting two to four tokens contributed nearly twice as much output.**

A four-token call counts once in the preceding plot and contributes four
tokens here. For DART v0.4, 41 calls emitted two tokens, seven emitted
three and nine emitted four. Together they produced 139 tokens, up from
73 in v0.3. The neural drafter produced 319 of its 353 tokens in calls
that emitted at least five.

## What trees save

![Enabling trees reduced calls from 203 to 186, increased rows from 514 to 766 and reduced warm latency from 531.82 to 528.67 ms.](docs/figures/v0.4/branches.svg)

**Trees saved 17 calls but added 252 input rows.**

In a separate one-thread comparison, we removed tree prices while keeping
the linear choices and verifier unchanged. Each call processes one pending
token plus its draft nodes, including rejected branches. Enabling trees
raised the average from 2.53 to 4.12 input rows per call. Calls fell 8.37%,
but mean latency fell just 0.59%, from 531.82 to 528.67 ms.

## Verification and reproducibility

**Cache invariant.** After each greedy verification step, the key/value
cache contains the committed sequence up to, but excluding, the last
emitted token. That token becomes the next input. A verifier can return
the right tokens for one step and still corrupt the next prediction by
retaining a rejected branch.

**Numerical agreement.** Under strict CPU arithmetic, all 668 token IDs
and all 16 stopping decisions matched greedy decoding in each configuration.
The [reference checks](dart/verification/forward_checks.py) compare full
and incremental scores and the final cache. Other CPU settings exceeded
the score tolerances of $10^{-5}$ absolute and $10^{-4}$ relative even
when the winning tokens agreed.

**Scope of the results.** The [latency study](docs/reproduce.md#cpu-measurements)
covers eight previously seen prompts on Supra-50M-Instruct. The experimental
neural drafter was faster in both runs and is unavailable in the package.
Performance on held-out prompts and independent reproduction remain open.

[Run the synthetic checks](docs/reproduce.md#quick-start) or
[validate a local model](docs/reproduce.md#check-a-local-model). For a
timing comparison, use the same model, execution backend and calibration
table for validation and benchmarking.
