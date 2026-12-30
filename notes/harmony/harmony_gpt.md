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
*Overwritten on every update. Last updated 2026-12-30, at commit `0000008`.*

- the model spec, the maker functions and `build_model` exist and are tested at compile time
- a memory planner assigns every tensor a region and an offset, and the regions are mapped at startup with gradient twins
- tensors carry their element type, layout and location in the type, and views index them at run time
- the forward pass is expanded at compile time into one kernel call per node, for a backend chosen when configuring CMake (`cpu` or `metal`)
- on the CPU, `Softmax` has a forward kernel and `Add`, `Sub` and `Mul` have forward and backward kernels; the other kernels, and every Metal kernel, are stubs
- nothing runs a backward pass over the whole model yet, and there is no training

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

The layout functions are plain compile-time arithmetic, so a Metal kernel can reuse them and pass the resulting strides to a shader. Views and the two walking functions are CPU loops, and Metal will replace them with a dispatch over the same shape.

The matmul work in [[../inference/matmul_e2e.md]] is the starting point for this section.

### autograd
A backward kernel reads the gradient of its output and adds each input's share into that input's gradient. For an elementwise op, the share is the output's gradient times a local derivative, so the three binary ops again share one helper:

{{github.com/satvikprasad/harmony-gpt/src/backend_cpu.h @ "0000008:43-67"}}

The gradient of a broadcast input is written through the same broadcast view as its value. Every index along a repeated axis then adds into the same element, which is exactly the sum that the chain rule requires. An input in a region without a gradient twin, such as a constant, is skipped at compile time because the region is part of the tensor's type.

### training

## log
### 2026-12-30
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
