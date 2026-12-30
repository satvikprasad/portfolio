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
*Overwritten on every update. Last updated 2026-12-30, at commit `74149e2`.*

- the model spec, the maker functions and `build_model` exist and are tested at compile time
- a memory planner assigns every tensor a region and an offset, and the regions are mapped at startup with gradient twins
- tensors carry their element type, layout and location in the type, and views index them at run time
- every kernel of the model has a forward and a backward implementation on the CPU; the Metal kernels are stubs
- the forward and backward passes are each expanded at compile time into one kernel call per node, and the backward pass matches finite differences for every parameter
- a one-block model trains on a synthetic task in about a minute on the CPU, with AdamW
- there is no real data, no multi-layer or multi-head model, and no generation yet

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

For `out = a · b`, the chain rule gives `a`'s gradient as `g · bᵀ` and `b`'s as `aᵀ · g`, which are matrix products again. A transposed view swaps the last two shapes and strides without copying, so the backward kernel is two more calls to the forward loop:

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
The first task is synthetic. Every sequence is one random motif of 8 tokens repeated across 32 positions, so the first pass through the motif cannot be predicted and every later token is a copy of the token 8 positions back. This task has a known answer: a model that has learned it guesses the first 7 targets and predicts the other 25, which puts its loss at `7/32 · log(32) = 0.758`.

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

## log
### 2026-12-30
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
