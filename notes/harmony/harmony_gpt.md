# harmony-gpt: a from-scratch gpt in c++
*Preface: everything in this page is self-taught. Take what I say with a grain of salt, things could be wrong / misinformed, everything's a learning experience*

::: @ "summary"

[`harmony-gpt`](https://www.github.com/satvikprasad/harmony-gpt) is a GPT written from scratch in C++23. The model is described as a graph of single-kernel ops and resolved at compile time, so names, shapes and dtypes can be checked before anything runs.

## goal
At a high-level, the goal is to build a small GPT from scratch in C++, pretrain it on generatic music that has structure but no harmony, and then use RL to let it discover which note combinations sound smooth on a synthetic instrument.

I find this interesting for a few reasons:
- how smooth two notes sound together depends on an instrument's overtones, and it can be calculated wiht a formula (easily verifiable),
- an invented, synthetic instrument has its own 'harmony' that no human music contains, so the model can't copy it,
- hopefully a control run on a normal instrument should rediscover familiar [Western intervals](https://sethares.engr.wisc.edu/consemi.html).

:::

## where it's at
*Overwritten on every update. Last updated 2026-12-31, at commit `d2bf2d3`.*

- the model spec, the maker functions and `build_model` exist and are tested at compile time
- a memory planner assigns every tensor a region and an offset, and the regions are mapped at startup with gradient twins
- tensors carry their element type, layout and location in the type, and views index them at run time
- every kernel of the model has a forward and a backward implementation on the CPU; the Metal kernels are stubs
- the forward and backward passes are each expanded at compile time into one kernel call per node, and the backward pass matches finite differences for every parameter
- a one-block model trains on a synthetic task in about a minute on the CPU, with AdamW
- the training engine is its own CMake project, and an audio engine beside it turns tokens into notes, a roughness score and a wav file
- pitches are placed on a grid of 120 steps per octave, so that every instrument's smooth intervals can be played
- pretraining data comes from Bach's chorales with their harmony removed
- a model of 499,560 parameters (4 blocks, a context of 192) is pretrained on them: 100,000 steps at about 0.2 s a step reached a held-out loss of 0.836
- there is no reward and no RL yet, each block still has one attention head, and the Metal kernels are stubs

![](model_graph.png)

## design
### model spec
A model is written as a list of layers that refer to each other by name:

{{github.com/satvikprasad/harmony-gpt/src/model/model.h @ "d83bfd4:68-74"}}

{{github.com/satvikprasad/harmony-gpt/src/model/model.h @ "d83bfd4:89-92"}}

Each row of a spec is one op, built with a small maker function:

{{github.com/satvikprasad/harmony-gpt/src/model/model.h @ "d83bfd4:232-236"}}

`build_model` turns the names into indices at compile time, and a name that does not belong to an earlier layer is a compile error:

{{github.com/satvikprasad/harmony-gpt/src/model/model.h @ "d83bfd4:117-146"}}

### planner
Every tensor gets a memory region and an offset into it:

{{github.com/satvikprasad/harmony-gpt/src/planner.h @ "0000008:9-13"}}

`plan` walks the nodes in order, keeping a running total per region:

{{github.com/satvikprasad/harmony-gpt/src/planner.h @ "0000008:46-87"}}

### memory
Each region is mapped once at startup, with the size the planner computed for it. Since tensors that need gradients are confined to the weight and activation regions, those two regions each get a twin of the same size:

{{github.com/satvikprasad/harmony-gpt/src/memory.h @ "0000008:11-18"}}

A tensor's gradient is stored at the tensor's own offset in the twin region, so the planner's offsets serve for both and no second plan is needed.

### tensors and layouts
A tensor is an empty type. Its element type, its layout (a shape and a stride per axis) and its location (a region and an offset) are all template arguments, so a kernel can check shapes with `static_assert` and the compiler sees every loop bound as a constant:

{{github.com/satvikprasad/harmony-gpt/src/tensor.h @ "0000008:20-33"}}

Layouts are row-major: the last axis is the innermost one, with stride 1. A view pairs a layout with a pointer and turns one index per axis into an element:

{{github.com/satvikprasad/harmony-gpt/src/views.h @ "0000008:13-26"}}

Transforming a view only means computing a new layout over the same pointer. Broadcasting, for example, gives every repeated axis a stride of 0, so all the indices along that axis resolve to the same element. `rows` folds the leading axes of a view into one, which lets a kernel such as `Softmax` treat a tensor of any rank as a list of rows.

Kernels walk a layout with `for_each_index`, which recurses once per axis at compile time and therefore compiles to an ordinary nest of loops:

{{github.com/satvikprasad/harmony-gpt/src/views.h @ "0000008:157-166"}}

`for_each_element` applies the same index to several views of one shape and passes the callback a reference to each view's element:

{{github.com/satvikprasad/harmony-gpt/src/views.h @ "0000008:175-183"}}

### kernels
A backend specialises `Kernel` once per op. The free functions `forward` and `backward` only accept a call that the op's kernel accepts, so passing the wrong number of inputs is a compile error:

{{github.com/satvikprasad/harmony-gpt/src/backend.h @ "0000008:18-27"}}

The executor builds each node's tensor type from the model and the plan, and a fold expression over the node indices turns the whole forward pass into one kernel call per node:

{{github.com/satvikprasad/harmony-gpt/src/execute.h @ "0000008:53-59"}}

On the CPU, `Add`, `Sub` and `Mul` share one helper and differ only in the function they pass to it:

{{github.com/satvikprasad/harmony-gpt/src/backend_cpu.h @ "0000008:17-27"}}

`MatMul` multiplies over the last two axes and treats every axis before them as a batch. Each operand is first broadcast to the output's batch axes and then folded by `matrices`, the counterpart of `rows` that keeps two axes, so the kernel always sees three views of shape (batch, row, column). A weight matrix shared by the whole batch becomes a view with a batch stride of 0. The loops themselves are written once:

{{github.com/satvikprasad/harmony-gpt/src/backend_cpu.h @ "b052411:169-179"}}

`Softmax`, `Mean` and `CrossEntropy` work on the rows of a tensor and share a `reduce` helper that folds a function along the last axis. `Gather` and `CrossEntropy` walk an integer tensor with `for_each_index` and count rows as they go, since the index order matches the order in which `rows` numbers them.

The layout functions are plain compile-time arithmetic, so a Metal kernel can reuse them and pass the resulting strides to a shader. Views and the two walking functions are CPU loops, and Metal will replace them with a dispatch over the same shape.

The matmul work in [[../inference/matmul_e2e.md]] is the starting point for this section.

### autograd
A backward kernel reads the gradient of its output and adds each input's share into that input's gradient. For an elementwise op, the share is the output's gradient times a local derivative, so the three binary ops again share one helper:

{{github.com/satvikprasad/harmony-gpt/src/backend_cpu.h @ "0000008:43-67"}}

For $C = AB$ with $G = \frac{\partial L}{\partial C}$, the chain rule gives $\frac{\partial L}{\partial A} = G B^\top$ and $\frac{\partial L}{\partial B} = A^\top G$, which are matrix products again. A transposed view swaps the last two shapes and strides without copying, so the backward kernel is two more calls to the forward loop:

{{github.com/satvikprasad/harmony-gpt/src/backend_cpu.h @ "b052411:394-419"}}

The gradient of a broadcast input is written through the same broadcast view as its value. Every index along a repeated axis then adds into the same element, which is exactly the sum that the chain rule requires. An input in a region without a gradient twin, such as a constant, is skipped at compile time because the region is part of the tensor's type.

The backward pass over the whole model mirrors the forward pass: it sets the gradient of the loss to 1 and calls each node's backward kernel from last to first. Since the spec lists every node after its inputs, each node's gradient is complete by the time its kernel reads it.

{{github.com/satvikprasad/harmony-gpt/src/execute.h @ "20e141c:110-125"}}

The reverse order comes from the same fold expression as the forward pass, with the node index counted down from the last:

{{github.com/satvikprasad/harmony-gpt/src/execute.h @ "20e141c:93-100"}}

To check the kernels together, a test fills the model with random weights and compares the backward pass with `(loss(w + h) - loss(w - h)) / 2h` for three elements of each of the 16 parameters. All 48 agree to within 5%, and flipping the sign of one kernel's derivative makes the test fail.

### training
The first optimiser was plain gradient descent, `w -= lr * gradient` for every parameter, with the gradient's length clipped to at most 1 before each step. A parameter's gradient has the same layout as its value, so the update walks the two views together:

{{github.com/satvikprasad/harmony-gpt/src/optimizer.h @ "20e141c:63-74"}}

One training step writes a batch into the input tensors, runs the forward pass, clears the gradients, runs the backward pass, and updates the parameters:

{{github.com/satvikprasad/harmony-gpt/src/main.cpp @ "20e141c:166-178"}}

#### preliminary results
The first task is synthetic. Every sequence is one random motif of 8 tokens repeated across 32 positions, so the first pass through the motif cannot be predicted and every later token is a copy of the token 8 positions back. This task has a known answer: a model that has learned it guesses the first 7 targets and predicts the other 25, which puts its loss at $\frac{7}{32} \ln 32 = 0.758$.

A node is found by name at compile time, which gives a view with the node's own shape, so a batch is written by indexing `tokens` and `targets` directly:

{{github.com/satvikprasad/harmony-gpt/src/main.cpp @ "20e141c:65-81"}}

The model has one block, one attention head, a width of 32 and 15,680 parameters. One step on a batch of 32 sequences takes about 20 ms on one core of an M4, so 3,000 steps take about a minute.

![](loss_curve.png)

The loss stays at the guessing level of 3.466 for roughly 300 steps, falls steeply over the next 500 as the model finds the pattern, and settles at 0.759. On a fresh batch after training, the model predicts 100% of the repeated tokens. Every batch is drawn at random, so the training loss is also a held-out loss.

Plain gradient descent did not train this model without clipping:

- with a learning rate of 0.3 or more and no clipping, the loss became `nan` as soon as the model started to learn
- with a learning rate of 0.2 and no clipping, training got stuck at 92% of repeats
- with learning rates of 0.1 and 0.05 and no clipping, it got stuck at 76%
- with the gradient clipped to a length of 1, learning rates of 0.5, 1 and 2 all reached 100%

The gradients are correct, as the finite-difference test shows, so the failures are in the optimisation. The loss surface becomes very steep when the model finds the pattern, and an unclipped step overshoots. In the runs that got stuck, the same two or three positions were wrong in every sequence. I suspect that their attention weights saturated on the wrong position during the overshoot and left almost no gradient to correct them, but I have not confirmed this.

#### clipped gradient descent and adamw
The optimiser is now AdamW. It keeps a running mean of each gradient and of its square in two more regions beside the weights, and moves a weight by the first divided by the square root of the second.

![](optimizers.png)

Because of that division, every weight moves by about the learning rate however small its gradient is. AdamW therefore skips the plateau, reaching a loss of 1.0 at step 66 where clipped gradient descent needed 499, and it trained without clipping at every learning rate I tried, from 0.001 to 0.03. It is less steady once it has converged, with the loss briefly rising to 1.0 around step 1,200. Both end at the same loss. The two learning rates differ because they scale different things: the gradient itself in gradient descent, and a gradient normalised to about 1 in AdamW.

These results come from one seed per setting. The task can also be solved from positions alone, because the motif length is fixed, so it tests the training loop and not much of the model's capacity. A motif of varying length would require the model to find the previous occurrence of a token, which takes two layers.

We'll try AdamW later.

### audio engine
The audio engine turns the model's tokens into the two things the experiment needs: a roughness score, which will be the RL reward, and a sound file to listen to. Both are computed from one description of an instrument, a timbre, which is a list of partials. It is plain C++ and does not depend on the training engine. This part of the code was written with AI assistance.

A piece is three voices on a 16th-note grid. Each step has one token per voice: a pitch, `HOLD` to extend the voice's note, or `REST`. The decoder turns a token sequence into note events and counts any token that breaks the format without failing, since a model in training will produce invalid sequences.

Roughness is computed from the partials directly and never from audio. Two partials that are close in frequency without matching beat against each other, and the roughness of two notes is the sum of that beating over every pair of their partials. For one timbre and tuning this gives a table of every pitch against every pitch, so scoring a piece is only lookups.

### the pitch grid
A timbre's smooth intervals are the dips of its roughness curve, and they are narrow, only 20 to 30 cents wide. The ordinary 12 steps per octave land on the fourth, fifth and octave of a harmonic timbre within 2 cents, but for a timbre whose partials are stretched by a factor of 1.1 they miss almost every dip, so the experiment would have nothing to find.

I measured, for six timbres, how much of each dip's depth survives at the nearest step of a grid. The worst case is 0% for 12 steps per octave, 57% for 72, and 75% for 120, which is the first size to keep every dip above 70%. The project therefore uses 120 steps per octave, 10 cents each. This grid favours no instrument, and since ten steps make a semitone, ordinary music can still be written on it. The cost is a vocabulary of 485 tokens for four octaves.

### pretraining data
The pretraining data should teach the model everything about writing three-voice music except which pitches sound good together. If the data contained harmony, the model could copy it, and the experiment could no longer claim that it discovered anything.

The data is Bach's chorales, 363 of them, with their harmony removed. Rhythm, contour and bar lines are kept exactly, and the pitches are changed in two ways. Each voice is moved by its own random amount within an octave, which makes every interval between two voices as likely as any other. Every melodic interval is also scaled by one random factor per excerpt, because a single voice in ordinary tuning still moves in tones and semitones, and a scale is harmony in disguise.

Over 7,260 excerpts, the intervals between voices as Bach wrote them are heavily concentrated: thirds, fifths, sixths and octaves each take about 16% of a 100-cent band and minor seconds under 1%. After the change every band holds between 8.2% and 8.4%. The mean roughness on a harmonic instrument rises from 0.139 to 0.202 per sounding pair, and that difference is the room RL has to work with.

The pitch changes are drawn fresh for every excerpt, so the model never sees the same pitches twice. The rhythm is not augmented, and it is repetitive: 20 one-bar patterns cover 70% of all bars. To see whether the model memorises it, every tenth chorale is held out and never trained on.

### pretraining
The model for pretraining has 4 blocks, a width of 90 and a context of 192 tokens, which is 64 steps of music, for 496,980 parameters. The spec builder stacks blocks at compile time and gives each block's nodes their own names, so the whole model is still one graph of 210 single-kernel nodes.

One step on 8 excerpts takes about 0.82 s on one core of an M4. I estimate that step at 5.3 billion floating-point operations, which makes the achieved rate about 6 billion a second. One core's vector units measure at 63 billion a second on this machine, Apple's CPU matrix multiply at about 1,000 billion, and the GPU at 1,250 to 2,660 billion. At those ceilings a step would take about 16 ms, and at that point the model is limited by moving data through its many small kernels and no longer by arithmetic.

#### the lookup problem
The first full run, 2,000 steps, ended at a held-out loss of 1.478, with the held-out loss below the training loss throughout, so the model was not memorising. I estimate the best possible loss at about 0.8 per token: 0.135 from the random pitch changes, which no model can predict, 0.22 from rhythm and 0.44 from melody, the last two measured with a simple predictor on the chorales.

Splitting the loss by the kind of token being predicted shows where the gap is. Holds, which are 69% of the targets, cost 0.15 each, and bar lines and rests are a few percent of the total. Pitches are 27% of the targets and 92% of the loss, at 5.40 each against 6.18 for an even guess.

The model has learned each voice's register and nothing finer. It puts 53% of its probability within 400 cents of the voice's previous note, and 52% within 400 cents of the voice's average pitch so far, so it is no more accurate about the note it should be stepping from than about the voice in general. Its pitch loss also does not improve as an excerpt goes on, which it would if the model were inferring the excerpt's step size from earlier notes. To predict a voice's next pitch, the model has to look up that voice's most recent pitch, and it has not learned to.

The token layout makes this lookup awkward. A voice is not a fixed position, because every bar line inserts a token and shifts what follows, and the previous note is a varying distance back, because holds carry no pitch. With a separately learned vector for each position, "three tokens back" has to be learned once per position.

I added two things to make the lookup easier: a learned vector for the voice each token belongs to, and rotary positions, which rotate queries and keys inside attention so that their match depends on how far apart two tokens are and not on where they are. At 1,200 steps the second run's held-out loss is 1.476 against 1.493 for the first, and its pitch loss is 5.47, unchanged. So either the lookup is not the bottleneck, or these changes do not make it easy enough at this amount of training. The other candidates are that the model has to learn from nothing that 481 pitch tokens are ordered, and that it has seen few excerpts.

#### run 3
The same model trained for 100,000 steps ended at a held-out loss of 0.836, against 1.447 after 2,000, with the training loss within 0.004 of it.

![](run3_loss.png)

For its first 6,700 steps the held-out loss followed a power law with an exponent of -0.06, which predicts 1.11 at step 100,000. It then left the line.

![](run3_power_law.png)

The pitch loss fell from 5.47 to 3.05 a note, and the model names the exact pitch, out of 481, 32% of the time. A voice's first note still costs 5.44, and its later notes 2.91.

#### sweep
Ten runs of 100,000 steps, from the same start and on the same batches, over the peak learning rate and the weight decay. Best held-out loss:

$$
\begin{array}{c|ccc}
\text{rate} \,\backslash\, \text{decay} & 0.01 & 0.1 & 0.3 \\ \hline
0.0003 & 0.939 & 0.905 & \\
0.001 & 0.832 & \mathbf{0.809} & 0.899 \\
0.0015 & & 0.843 & 0.880 \\
0.002 & & 0.818 & \\
0.003 & 0.896 & 0.849 &
\end{array}
$$

![](sweep.png)

- Decay: 0.1 beats 0.01 at every rate, by 0.02 to 0.05, and 0.3 underfits, with training and held-out loss both near 0.91.
- Rate: 0.0003 has not finished learning, and 0.003 memorises, with a training loss of 0.756 under a held-out loss of 0.861.
- One seed each. At a decay of 0.1 the losses do not vary smoothly with the rate, so runs differ by 0.02 to 0.03 on their own, and rates from 0.001 to 0.002 cannot be told apart.

### the order of a matrix product
A matrix product is usually written as three nested loops, and the order of those loops is usually fixed. That fixed order is what made a naive backward pass slow, so this section builds a better abstraction to permute orderings optimally.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "1f1bf6e:169-179"}}

The product $C = AB$, with $A \in \mathbb{R}^{n \times k}$, $B \in \mathbb{R}^{k \times m}$ and $C \in \mathbb{R}^{n \times m}$, computes

$$
C_{ij} = \sum_{p} A_{ip} B_{pj}.
$$

Written without the sum, it is one statement, $C_{ij} \mathrel{+}= A_{ip} B_{pj}$, carried out at every point $(i, p, j)$. Addition does not care about order, so the points can be visited in any order and the sums come out the same. There are six orders of three loops, and all six are correct.

For each tensor and each index, let us write down how far in memory the tensor moves when that index goes up by one. A tensor that does not have an index does not move at all, which is a stride of 0. With one row per tensor and one column per index:

$$
\begin{array}{c|ccc}
 & i & p & j \\ \hline
A_{ip} & k & 1 & 0 \\
B_{pj} & 0 & m & 1 \\
C_{ij} & m & 0 & 1
\end{array}
$$

Generally speaking, the innermost loop is good when every stride along its index is 0 or 1. A stride of 1 is memory read in order. A stride of 0 is a value that does not change, which stays in a register. The $j$ column is $0, 1, 1$, so $j$ belongs innermost: one number from $A$ multiplies a row of $B$ into a row of $C$. In the $p$ column $B$ has stride $m$, and in the $i$ column both $A$ and $C$ jump.

With $G = \frac{\partial L}{\partial C}$, the two gradients are the same statement with the tensors in different places:

$$
\left(\frac{\partial L}{\partial A}\right)_{ip} = \sum_{j} G_{ij} B_{pj}, \qquad \left(\frac{\partial L}{\partial B}\right)_{pj} = \sum_{i} A_{ip} G_{ij}.
$$

Matrix notation writes these as $G B^\top$ and $A^\top G$, and my first backward kernel followed the notation: it handed the forward loop a transposed view, which read $B$ down its columns. Each product has its own table, and in all three the good column is $j$:

$$
\begin{array}{c|ccc}
 & i & p & j \\ \hline
(\partial L / \partial A)_{ip} & k & 1 & 0 \\
G_{ij} & m & 0 & 1 \\
B_{pj} & 0 & m & 1
\end{array}
\qquad
\begin{array}{c|ccc}
 & i & p & j \\ \hline
(\partial L / \partial B)_{pj} & 0 & m & 1 \\
A_{ip} & k & 1 & 0 \\
G_{ij} & m & 0 & 1
\end{array}
$$

**Putting it in the layout:** A view already carries its strides in its type, and broadcasting already gives a missing axis a stride of 0. So each of the three tensors can be made a view over the whole space $(i, p, j)$, and the table above is then just their three layouts. Reordering the loops is [reordering the axes of all three views](https://github.com/satvikprasad/harmony-gpt/blob/master/engine/views.h) the same way, which copies nothing. [The kernel](https://github.com/satvikprasad/harmony-gpt/blob/master/engine/backend_cpu.h) picks the order at compile time, and the forward product and both gradients are the same call.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "3504c95:374-384"}}

**Three cases:** Along the innermost index, what the loop is depends on which tensor has a stride of 0.

- Output stationary: a dot product, $c \mathrel{+}= \sum_z a_z b_z$. This is $\frac{\partial L}{\partial A}$. Each step needs the running total, so the sum has to be split by hand. It is the cheapest line per operation: two loads and no store.
- Input stationary: a scaled add, $c_z \mathrel{+}= s \, b_z$. This is the forward product and $\frac{\partial L}{\partial B}$. No step depends on another, so the compiler vectorises it as written. It loads and stores the output for every multiply-add, so memory limits it.
- Nothing stationary: an elementwise product, $c_z \mathrel{+}= a_z b_z$. A matrix product never needs it.

**Why the dot product keeps sixteen sums:** A multiply-add takes 4 cycles and needs the total from the one before, so one running total does one every 4 cycles. The core has four units that each start one every cycle on four numbers at once, 64 times as much. One total measures 1.2 billion multiply-adds a second, a quarter of the 4.4 GHz clock, and sixteen four-wide totals measure 17.3 billion, all four units busy every cycle. The compiler will not split a total itself, because reordering a floating-point sum can change its last digits. Sixteen totals in the source fill four registers, a quarter of the core.

**What the order does not fix:** A stride of 1 means neighbours in memory are used together: one load fills a register, and a whole cache line is used per fetch. It does nothing for using the same memory again soon. In the forward product every output row walks all of $B$, so each element of $B$ is fetched once per row. Holding a small block of the output in registers while a run of inputs passes through it fixes that for both cases, and is the hand-written inner kernel that comes next.

**Before and after:** The forward products are unchanged, and the backward ones are 2 to 4 times faster.

![](matmul_before_after.png)

A training step's kernels take 191 ms where they took 401 ms.

![](step_before_after.png)

### register tiles
With the order chosen, the matrix products ran at 25 to 57 GFLOP/s forward and 30 to 37 backward. One core's ceiling measures 122.

One core has four units that can each start a multiply-add every cycle, on four numbers at once, and a multiply-add takes 4 cycles to finish. So $4 \times 4 = 16$ registers of multiply-adds can be under way at a time. At 4.4 GHz that is $4.4 \times 10^9 \times 4 \times 4 \times 2 \approx 141$ GFLOP/s, if the arithmetic never has to wait for anything.

Both inner lines keep too little in registers.

- The dot product keeps sixteen sums, which is four registers, i.e., a quarter of the units are busy.
- The scaled add, $c_z \mathrel{+}= s \, b_z$, loads $c_z$, adds to it and stores it back, for every multiply-add. The next pass over the same row loads what this one stored, so each pass waits on the last one's stores.
- Either way a number of $B$ is loaded, used once and dropped, and every output row fetches all of $B$ again.

The solution is to hold a block of $C$ in registers, 4 rows by 16 columns, which is sixteen registers, and walk the summed index once for the whole block:

$$
C_{ij} \mathrel{+}= A_{ip} B_{pj} \qquad \text{for } 4 \text{ values of } i, \; 16 \text{ of } j, \text{ and every } p.
$$

Each step of $p$ loads four registers from row $p$ of $B$ and four numbers of $A$, and does sixteen multiply-adds. Nothing is stored until the end.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "3504c95:155-182"}}

$$
\begin{array}{l|ccc}
\text{per 16 multiply-adds} & \text{scaled add} & \text{dot product} & \text{tile} \\ \hline
\text{loads} & 8 & 8 & 8 \\
\text{stores} & 4 & 0 & 0 \\
\text{registers of results under way} & 4 & 4 & 16 \\
\text{uses of each number of } B & 1 & 1 & 4
\end{array}
$$

**Why the output and not an input?** Every number is reused, $C_{ij}$ $k$ times, $A_{ip}$ $m$ times and $B_{pj}$ $n$ times, so any of the three could be held. The output is the one that is written, so leaving it in memory costs a load and a store where an input costs a load. Within one tile it is also used $k$ times, against 16 for a number of $A$ and 4 for a number of $B$. A register is worth most to whatever stays through the longest loop, and that is the tensor with a stride of 0 along $p$.

When the output stays put along the summed index, the tile is a 4 by 4 block of dot products instead: four rows of $A$ and four of $B$ are loaded once per step, and each feeds four of the sixteen sums.

**In the layout:** A block is one more axis. An axis of length $n$ and stride $s$, divided into blocks of $r$, has shape $(n/r, \, r)$ and strides $(rs, \, s)$. So the space $(b, i, p, j)$ becomes $(b, i_\text{block}, i, p, j_\text{block}, j)$, the blocks are [permuted to the outside](https://github.com/satvikprasad/harmony-gpt/blob/master/engine/views.h), and the walk stops three axes short and hands [a kernel](https://github.com/satvikprasad/harmony-gpt/blob/master/engine/backend_cpu.h) one tile: $(p, i, j)$.

**A small example:** Take $C$ of 8 rows by 32 columns, with 92 values of $p$. It is 2 by 2 tiles, and the layout becomes the loop nest in three steps, none of which moves any data:

$$
\begin{array}{l|l|l}
\text{step} & \text{axes} & \text{shape} \\ \hline
\text{the space} & (i, \, p, \, j) & (8, \, 92, \, 32) \\
\text{split } i \text{ and } j & (i_\text{block}, \, i, \, p, \, j_\text{block}, \, j) & (2, \, 4, \, 92, \, 2, \, 16) \\
\text{permute} & (i_\text{block}, \, j_\text{block}, \, p, \, i, \, j) & (2, \, 2, \, 92, \, 4, \, 16)
\end{array}
$$

Splitting says which block and where in the block. Permuting chooses the order of the loops. The walk then runs the first two axes and stops, and what is left at each stop, $(92, 4, 16)$, is one tile: all of $p$ passing through a block of $C$ that is loaded once and stored once.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "3504c95:273-303"}}

**Edges:** A row of 92 is five blocks of 16 and 12 over. Walking those 12 line by line held the 92-wide products near 75 GFLOP/s, because 13% of the work ran ten times slower than the rest. The strips along the right and bottom edges now get narrower tiles of their own.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "3504c95:397-408"}}

**Before and after:**

$$
\begin{array}{l|cc|cc}
 & \text{forward} & & \text{backward} & \\
\text{GFLOP/s} & \text{lines} & \text{tiles} & \text{lines} & \text{tiles} \\ \hline
\text{attention weights} & 57 & 110 & 36 & 93 \\
\text{mlp in} & 40 & 114 & 37 & 110 \\
\text{mlp out} & 53 & 107 & 30 & 93 \\
\text{logits} & 25 & 110 & 30 & 106 \\
\text{attention scores} & 29 & 113 & 32 & 103 \\
\text{attention mix} & 57 & 109 & 34 & 94
\end{array}
$$

A training step's kernels take 91 ms where they took 191 ms.

![](roofline_tiles.png)

The matrix multiply is now at 77% to 94% of what one core's vector units can do. Apple's library reaches 1,800 GFLOP/s because it uses the chip's matrix extension, which is the next ceiling. The kernels that call the maths library for every element, `Gelu`, `Softmax` and the rotary positions, are at 2% to 5% of the memory ceiling and are now a third of a step.

### elementwise kernels
With the matrix products tiled and shared between four cores, `Gelu`, `CrossEntropy` and `Softmax` were 45% of a step. Each called the maths library once per element, as the rotary positions had, and a call handles one number at a time.

**A table:** The rotary angles depend only on the shape, so their cosines and sines are a constant leaf of the graph, written once with the other leaves. The kernel is left with a rotation by values it looks up.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:993-1005"}}

**An exponential without a call:** $x = n \ln 2 + r$ with $|r| \le \tfrac{1}{2} \ln 2$, so

$$
e^x = 2^n \, e^r .
$$

$e^r$ is a short polynomial and $2^n$ is written into the exponent's bits. There is no branch, so the compiler works on four elements at once.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:93-124"}}

**One exponential for `Gelu`:** `Gelu` needs the normal distribution $\Phi$ going forward and $\Phi(x) + x \, \varphi(x)$ going back. The chance of landing beyond $|x|$ is a polynomial in $t$ times the same exponential the density needs:

$$
1 - \Phi(|x|) \approx \tfrac{1}{2} \, t \, (a_1 + a_2 t + a_3 t^2 + a_4 t^3 + a_5 t^4) \, e^{-x^2/2}, \qquad t = \frac{1}{1 + p \, |x| / \sqrt{2}} .
$$

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:906-930"}}

**Sums in lanes:** A sum of floats is a chain, and the compiler may not reorder it. `Softmax` and `CrossEntropy` take their maximum and their sum in sixteen interleaved lanes, joined at the end.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:54-82"}}

**Threads:** These kernels are limited by arithmetic and not by memory, so they share a large tensor between the cores by rows. `Add` and `Mul` do not: memory limits them, and their gradients add into a broadcast operand that threads would collide on.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:132-158"}}

The loss is a sum over rows. Each row's loss is kept and the rows are added in order afterwards, so the loss does not depend on how many threads there were.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "c032bad:1209-1234"}}

**Before and after:**

$$
\begin{array}{l|ccc}
\text{ms a step} & \text{library} & \text{vectorised} & \text{and threaded} \\ \hline
\texttt{Gelu} & 12.5 & 4.3 & 1.3 \\
\texttt{CrossEntropy} & 6.0 & 1.3 & 0.4 \\
\texttt{Softmax} & 2.8 & 1.4 & 0.5 \\ \hline
\text{every kernel} & 46.6 & 32.3 & 27.2
\end{array}
$$

The rotary table took `Rope` from 2.0 ms to 0.4 ms. In a bare loop the exponential takes 0.40 ns an element against the library's 1.10 ns. The gain is 2.5 times and not 10, because the library's scalar exponential is already fast. The matrix multiply is 70% of a step again.

### the matrix unit
Four cores reach 250 to 400 GFLOP/s. Apple's library reaches 1,800 on one, using the chip's matrix unit.

**What the unit is:** A matrix register of four tiles, each 16 by 16 floats. One instruction adds the outer product of two vectors of 16 into a tile:

$$
T_{rc} \mathrel{+}= a_r \, b_c \qquad \text{for all } 16 \times 16 .
$$

That is 256 multiply-adds.

**Why that is the right instruction:** A matrix product is a sum of outer products, one per $p$:

$$
C = \sum_p A_{:,p} \, B_{p,:}
\qquad \text{since} \qquad
C_{ij} = \sum_p A_{ip} B_{pj} .
$$

So a 32 by 32 block of $C$ stays in the unit, and each step of $p$ adds four outer products into it.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "30c11c1:521-534"}}

$$
\begin{array}{l|cc}
\text{per step of } p & \text{register tile} & \text{matrix unit} \\ \hline
\text{block of } C & 4 \times 16 & 32 \times 32 \\
\text{multiply-adds} & 64 & 1{,}024 \\
\text{instructions that multiply} & 16 & 4 \\
\text{uses of each number of } A & 16 & 32 \\
\text{uses of each number of } B & 4 & 32
\end{array}
$$

**What it asks for:** Per step, 32 numbers down a column of $A$ and 32 along a row of $B$, each loaded as consecutive memory. Storage is row by row, so a row is consecutive and a column is not.

$$
\begin{array}{l|cc}
 & \text{down a column of the first} & \text{along a row of the second} \\ \hline
\partial L / \partial W = x^\top G & \text{a row of } x \text{: in order} & \text{a row of } G \text{: in order} \\
Y = x W & \text{a column of } x \text{: apart} & \text{a row of } W \text{: in order} \\
\partial L / \partial x = G W^\top & \text{a column of } G \text{: apart} & \text{a column of } W \text{: apart}
\end{array}
$$

**The weight gradient needs nothing:** Both vectors are rows. $\partial L / \partial W$ has a stride of 0 along the batch, so the tile is $(b, p, i, j)$ and one block gathers the sum over $b$ and $p$.

**Packing:** Otherwise a block of 32 rows is transposed into scratch first, once per row of tiles:

$$
\underbrace{x_{i,0} \; x_{i,1} \; \cdots \; x_{i,k-1}}_{\text{row } i, \text{ as stored}}
\qquad \longrightarrow \qquad
\underbrace{x_{i,p} \; x_{i+1,p} \; \cdots \; x_{i+31,p}}_{\text{step } p, \text{ as needed}}
$$

A row of tiles does $32 \, k \, m$ multiply-adds at 256 per instruction, and the copy moves $32 \, k$ numbers. They cost the same when the copy spends $m / 256$ instructions per number, 0.4 to 1.9 here. A scalar loop spends more: forward took 9.7 ms a step, against 5.9 on four cores. The unit spends $1/8$.

**Turning rows into columns:** The unit does the transpose itself, with no arithmetic. It has one instruction that loads consecutive memory into a row of a tile, and one that stores a column of a tile to consecutive memory. One of the four tiles is the buffer. With a tile of 4 by 4:

$$
\begin{array}{c}
\text{memory, row by row} \\ \hline
x_{00} \; x_{01} \; x_{02} \; x_{03} \; \cdots \\
x_{10} \; x_{11} \; x_{12} \; x_{13} \; \cdots \\
x_{20} \; x_{21} \; x_{22} \; x_{23} \; \cdots \\
x_{30} \; x_{31} \; x_{32} \; x_{33} \; \cdots
\end{array}
\;\; \xrightarrow{\text{4 loads across}} \;\;
\begin{array}{|cccc|}
\hline
x_{00} & x_{01} & x_{02} & x_{03} \\
x_{10} & x_{11} & x_{12} & x_{13} \\
x_{20} & x_{21} & x_{22} & x_{23} \\
x_{30} & x_{31} & x_{32} & x_{33} \\ \hline
\end{array}
\;\; \xrightarrow{\text{4 stores down}} \;\;
\begin{array}{c}
\text{scratch, step by step} \\ \hline
x_{00} \; x_{10} \; x_{20} \; x_{30} \\
x_{01} \; x_{11} \; x_{21} \; x_{31} \\
x_{02} \; x_{12} \; x_{22} \; x_{32} \\
x_{03} \; x_{13} \; x_{23} \; x_{33}
\end{array}
$$

That is 32 instructions for 256 numbers. Every load and store is consecutive, and at an edge a mask limits each to the block. Packing finishes before the block of $C$ is loaded, so the borrowed tile is free again, and the mode is entered once for both.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "30c11c1:396-427"}}

**A row of tiles:** Entering the unit's mode has a fixed cost, so the kernel takes $(j_\text{block}, p, i, j)$, and the strides along its first axis decide what it does:

$$
\begin{array}{c|cc}
\text{stride along the first axis} & \text{row of tiles} & \text{weight gradient} \\ \hline
C & 32 & 0 \\
A & 0 & n k \\
B & 32 & n m
\end{array}
$$

A stride of 0 on $C$: one block gathers the axis. Otherwise: one block per index. A stride of 0 on $A$: one packed block serves the row.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "30c11c1:502-519"}}

**The input gradient packs both:** $G$ is packed as $x$ was. $W$ is transposed whole, once per product.

{{github.com/satvikprasad/harmony-gpt/engine/backend_cpu.h @ "30c11c1:855-878"}}

**Scratch:** A fifth region, holding no tensor. A product of $(n, k)$ by $(k, m)$ needs $32 \, k$ floats forward and $32 \, m + m \, k$ back. The planner takes the largest over all nodes: 241 KB.

{{github.com/satvikprasad/harmony-gpt/engine/planner.h @ "30c11c1:62-79"}}

**No threads:** The cores share one unit: 1,450 GFLOP/s on four threads, 1,750 on one.

**Before and after:**

$$
\begin{array}{l|cc|cc}
 & \text{forward} & & \text{backward} & \\
\text{GFLOP/s} & \text{four cores} & \text{unit} & \text{four cores} & \text{unit} \\ \hline
\text{attention weights} & 309 & 696 & 245 & 1{,}127 \\
\text{mlp in} & 401 & 1{,}150 & 372 & 1{,}331 \\
\text{mlp out} & 363 & 1{,}015 & 298 & 1{,}513 \\
\text{logits} & 355 & 823 & 342 & 1{,}306 \\
\text{attention scores} & 342 & 1{,}141 & 355 & 1{,}073 \\
\text{attention mix} & 304 & 898 & 275 & 1{,}342
\end{array}
$$

![](matmul_sme.png)

Per step, matrix products go from 19.1 ms to 8.0 ms and all kernels from 27.2 ms to 16.2 ms. At 512 by 512 forward reaches 1,681 GFLOP/s against the library's 1,758. Smaller products pay the mode entry once per row of tiles.

### kernels from an algebra
Not built yet. This is the design for generating every kernel from the graph.

**Why:** `Add`, `Mul` and `Sub` each run at the memory ceiling and are still 28% of a step. Each reads its inputs from memory and writes its output back, so nine nodes in a row move nine times the bytes of one loop. The cost is at the boundaries between kernels, so a roofline belongs to a group of them and not to one.

**Notation:**

- $\text{out} \mathrel{\oplus}= f(\ldots)$: combine $f$'s result into the output, as $\mathrel{+}=$ does. $f$ is a function of single numbers, and $\oplus$ is assignment, $+$ or $\max$.
- An iteration space is a list of named axes, such as $(b, i, p, j)$. A statement runs at every combination of their values.
- A stride is how far an operand's address moves when an axis advances by one. A stride of 0 means it does not move.
- $X_{ij}$ is the element of $X$ at indices $i, j$. $\mu_r$ has one index, so it is one number per row.
- $\bigoplus_p e$ combines the term $e$ over every value of $p$. With $+$ it is $\sum_p$. The result no longer depends on $p$.
- A term's free indices are those left after its folds: $\sum_c x_{rc}$ has $r$, and $\sum_p A_{bip} B_{pj}$ has $b, i, j$.
- $e ::= a \mid b \mid c$ reads "a term is $a$, or $b$, or $c$". The definition refers to itself, so terms nest.
- $Y_I = e$ defines $Y$ at indices $I$ as $e$.
- $g$ is the gradient arriving at an output, and $\partial f / \partial a$ the derivative of $f$ in its input $a$.

**One statement:** Every kernel is one statement at every point of an iteration space, as the matrix product already is over $(b, i, p, j)$:

$$
\text{out} \mathrel{\oplus}= f(\text{in}_1, \text{in}_2, \ldots)
$$

Each operand is a view over the whole space. CuTe makes a layout a map from coordinates to offsets and gets every view by composing layouts. Here the same layouts say what an operand does along each axis:

$$
\begin{array}{c|cc}
\text{stride along an axis} & \text{on an input} & \text{on the output} \\ \hline
\ne 0 & \text{read along it} & \text{written along it} \\
0 & \text{broadcast along it} & \text{reduced along it, by } \oplus
\end{array}
$$

So the kinds of kernel are settings of $f$, $\oplus$ and the output's strides:

$$
\begin{array}{l|ccc}
 & f & \oplus & \text{output stride } 0 \text{ on} \\ \hline
\text{map} & \text{any} & \text{assign} & \text{nothing} \\
\text{reduce} & \text{identity} & + \text{ or } \max & \text{the reduced axis} \\
\text{contract} & \times & + & \text{the summed index} \\
\text{gradient of a broadcast} & \times \, g & + & \text{the broadcast axes}
\end{array}
$$

**The adjoint:** For $\text{out} \mathrel{\oplus}= f(a, b)$, over the same space,

$$
\frac{\partial L}{\partial a} \mathrel{+}= \frac{\partial L}{\partial \text{out}} \cdot \frac{\partial f}{\partial a} .
$$

Input and output swap roles, so broadcast and sum swap with them. No kernel needs a backward written for it.

**Terms:** A value in a group is a term over named indices:

$$
e \; ::= \; X_{i j \ldots} \;\; \big| \;\; f(e, e, \ldots) \;\; \big| \;\; \textstyle\bigoplus_p e
$$

**Laws:**

$$
\begin{array}{l|l}
\text{substitution} & Y_I = e \text{ and } Y \text{ is read only here: replace } Y_I \text{ by } e \\
\text{hoisting} & \text{a subterm without } p \text{ moves outside } \bigoplus_p \\
\text{folds commute} & \bigoplus_p \bigoplus_q = \bigoplus_q \bigoplus_p \\
\text{sharing} & \text{identical subterms are one value} \\
\text{adjoint} & \text{of } f(a, b) \text{ in } a \text{: } g \cdot \partial f / \partial a \text{; through } \sum_p \text{: broadcast along } p
\end{array}
$$

**Normal form:** A term is in normal form, for a given loop order, when no law applies any more. It is a nest: at each depth of the loop order, a list of passes over the axes inside, each folding into a register or writing an output around one scalar expression. A subterm's own indices decide where it sits:

$$
\begin{array}{l|l}
\text{a subterm's indices are} & \text{it is} \\ \hline
\text{its consumer's} & \text{inline, in a register} \\
\text{a prefix of the loop order} & \text{computed once in an outer loop, held in a register} \\
\text{read by a later pass over the same axis} & \text{a pass of its own inside the shared outer loop} \\
\text{not a prefix of the loop order} & \text{materialised in memory}
\end{array}
$$

The last row is packing: in a forward product $A_{bip}$ is needed in the order $(i_\text{block}, j_\text{block}, p, i, j)$, where its indices are not a prefix.

**A layer norm:** Nine nodes,

$$
\begin{aligned}
\mu_r &= \tfrac{1}{n} \textstyle\sum_c x_{rc} \\
d_{rc} &= x_{rc} - \mu_r \\
v_r &= \tfrac{1}{n} \textstyle\sum_c d_{rc}^2 \\
y_{rc} &= d_{rc} \cdot (v_r + \epsilon)^{-1/2} \cdot \gamma_c + \beta_c
\end{aligned}
$$

and its normal form in the order $(r, c)$:

$$
\begin{array}{l}
\text{for } r: \\
\quad \mu = \tfrac{1}{n} \sum_c x_{rc} \\
\quad v = \tfrac{1}{n} \sum_c (x_{rc} - \mu)^2 \\
\quad s = (v + \epsilon)^{-1/2} \\
\quad \text{for } c: \;\; y_{rc} = (x_{rc} - \mu) \cdot s \cdot \gamma_c + \beta_c
\end{array}
$$

Only $x$, $\gamma$, $\beta$ and $y$ touch memory, and $d$ never exists.

**The pipeline:** All at compile time, except the solver.

$$
\text{nodes} \xrightarrow{\text{lower}} \text{statements} \xrightarrow{\text{group}} \text{terms} \xrightarrow{\text{normalise}} \text{nests} \xrightarrow{\text{schedule}} \text{kernels} \xrightarrow{\text{measure}} \text{share of each group's roofline}
$$

- Grouping is chosen offline by a solver, forward and backward together, since backward decides which tensors must exist.
- A schedule is the layout algebra already here: permute, split into tiles, stop short, thread an axis.
- A group's roofline is its arithmetic against its external bytes. Tensors inside a group move none.

**Does generating cost anything:** The tail of a layer norm, written as a compile-time list of six steps and unrolled per element, at 1,536 rows of 92:

$$
\begin{array}{l|cc}
 & \text{time} & \text{rate} \\ \hline
\text{hand-written loop} & 12.6 \; \mu\text{s} & 90 \text{ GB/s} \\
\text{generated from the steps} & 12.0 \; \mu\text{s} & 94 \text{ GB/s} \\
\text{four separate passes, as now} & 43.9 \; \mu\text{s} & 26 \text{ GB/s}
\end{array}
$$

The same bits come out of all three.

**Not exact:** Float sums are not associative, so hoisting and reordering change rounding. `Gather` is outside the algebra, since its index comes from data.

### profiling
A [timer around every kernel call](https://github.com/satvikprasad/harmony-gpt/blob/master/engine/execute.h), compiled in by a build option, reports where a training step goes. Matrix multiplies take 92.8% of it.

![](kernel_times.png)

A [separate benchmark](https://github.com/satvikprasad/harmony-gpt/blob/master/bench/kernels.cpp) times kernels on their own against two ceilings it measures first, and a [script](https://github.com/satvikprasad/harmony-gpt/blob/master/scripts/plot_roofline.py) draws them against the roofline. One core measures at about 62 GFLOP/s and 48 GB/s. Both plots in this section were measured in low power mode, at about half the clock speed, and before the change to the matrix multiply above.

![](roofline.png)

A training step after each optimisation, from 430 ms to 18 ms:

![](step_time.png)

## log
### 2026-12-31
- a 100,000-step run learned melody: held-out loss 0.836, pitch loss 3.05 a note
- the matrix multiply now picks its loop order from its operands' strides, which halved a training step
- register tiles took the matrix multiply to about 90% of one core's ceiling and halved a step again
- matrix products are shared between the four performance cores
- the elementwise kernels no longer call the maths library and are shared between cores, so a step is about 0.03 s
- matrix products run on the chip's matrix unit, packing into scratch that the planner allocates; a step is about 0.02 s
- a sweep over learning rate and weight decay took held-out loss from 0.829 to 0.809

### 2026-12-30
- moved the training engine into its own CMake project and added an audio engine beside it: token decoder, roughness scorer, renderer and wav writer
- chose a pitch grid of 120 steps per octave after measuring that coarser grids miss smooth intervals of some timbres
- wrote a rule-based generator, then switched the pretraining data to Bach's chorales with their harmony removed
- generalised the model spec to several blocks, added checkpoints, and set up pretraining for a model of about 500,000 parameters
- the first pretraining run learned rhythm and not melody; added rotary positions and a voice vector, which have not changed that so far
- added kernel timers to the executor and a benchmark that draws each kernel against its roofline
- wrote the rest of the CPU kernels in both directions: `Gather`, `MatMul`, `Transpose`, `Rsqrt`, `Gelu`, `Mean`, `Softmax` and `CrossEntropy`
- added the backward pass, leaf fills, an optimiser and a training loop, and trained a one-block model on repeated motifs to 100% accuracy in about a minute
- plain gradient descent needed gradient clipping to get there
- switched the optimiser to AdamW, which skips the plateau and needs no clipping
- gradients can't be stored in the model, which is `constexpr`, so they are stored in twin regions at the same offsets as the values
- tensors became CuTe-style static types with a layout and a location, and the backend became a compile-time choice between `cpu` and `metal`
- added views, `rows`, broadcasting and the index-walking helpers, then the first real kernels: `Softmax` forward, and `Add`, `Sub` and `Mul` in both directions
- flattened `src/` and put everything in `namespace harmony`
- aiming for zero-cost compile-time abstractions to make writing (at least CPU kernels) very easy

### 2026-12-29
- ops are now single kernels (`MatMul`, `Add`, `Gather`, ...) in place of whole layers (`Linear`, `Attention`), so parameters and constants became nodes of their own
- started the memory planner: four regions (weights, constants, inputs, activations), 64-byte tensor alignment
- the overall infra idea has shifted to evaluating the model graph and memory planning at compile time, so we can enforce strict type / shape / layout checks. Very inspired by [CuTe](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html) right now.

### 2026-12-28
- threw away the first attempt (runtime tensors, a backend table, a tape autograd) and restarted with the model graph built at compile time, because dynamic type checking became annoying

## open questions
- Is roughness a good enough reward? Silence, unisons and voices far apart all score well, so the reward may be satisfied without finding any harmony.
- Are 363 chorales enough? The held-out loss will show whether the model memorises their rhythm.
- The scale factor changes between excerpts, so the model has to infer each excerpt's step sizes from its first notes. A small model may learn melody less sharply as a result.
- At the machine's ceiling the model is limited by memory traffic. Fusing small kernels at compile time should matter more than a faster matrix multiply.
