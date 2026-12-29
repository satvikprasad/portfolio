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
*Overwritten on every update. Last updated 2026-12-29, at commit `d83bfd4`.*

- the model spec, the maker functions and `build_model` exist and are tested at compile time
- a memory planner assigns every tensor a region and an offset
- tensors and the arena are stubs; there are no kernels, no autograd and no training yet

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

{{github.com/satvikprasad/harmony-gpt/src/model/planner.h @ "d83bfd4:6-14"}}

`plan` walks the nodes in order, keeping a running total per region:

{{github.com/satvikprasad/harmony-gpt/src/model/planner.h @ "d83bfd4:47-84"}}

### tensors and layouts

### kernels
The matmul work in [[../inference/matmul_e2e.md]] is the starting point for this section.

### autograd

### training

## log
### 2026-12-29
- ops are now single kernels (`MatMul`, `Add`, `Gather`, ...) in place of whole layers (`Linear`, `Attention`), so parameters and constants became nodes of their own
- started the memory planner: four regions (weights, constants, inputs, activations), 64-byte tensor alignment
- the overall infra idea has shifted to evaluating the model graph and memory planning at compile time, so we can enforce strict type / shape / layout checks. Very inspired by [CuTe](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html) right now.

### 2026-12-28
- threw away the first attempt (runtime tensors, a backend table, a tape autograd) and restarted with the model graph built at compile time, because dynamic type checking became annoying

## open questions
