# Why CuTe?
## why tensors?
At their core, deep learning algorithms can be reduced to operations on *activations* (that are derived from inputs), and *weights* that modify these activations as they flow through a 'neural network'. Activations and weights are simply a list of numbers, with weights encoding the way that the activations should be augmented to produce the next stage of activations.

Since the operations performed on these activations have structure, it's useful to assign our data (activations and weights) some *logical shape.* For example, if we want to take some hidden state $h$ that consists of $n$ real numbers (floats), and apply a specific [linear transform](https://en.wikipedia.org/wiki/Linear_map) $T$, we can represent this map $T$ as a matrix $M \in \mathbb R^{m \times n}$ with specific entries. In reality, these are just $mn$ real numbers, but they have a useful logical shape, in this case an $m \times n$ grid:

![](cute_shape.png)

Matrices are an example of a rank-2 tensor, i.e., an arrangement of numbers with 2 axes (rows, and columns). In general, we are not restricted to 2 axes. For example, convolutional neural networks operate on images, and a colour image is naturally a rank-3 tensor with axes (channels, rows, columns): $C$ grids of $H \times W$ pixels stacked on top of each other, one for each of red, green and blue. Batching $N$ images together adds a fourth axis, giving a rank-4 tensor of shape $N \times C \times H \times W$.

![](cute_rank3.png)

In fact, if we organize how the *logical* shape of our data relates to its *physical* locations in hardware, it can make mapping down high-level algorithms to our chips more intuitive, efficient, and performant.

## Logical vs. physical
In an abstract sense, we've established that we can think of tensors as a multi-dimensional array of values (scalars), but this doesn't answer the question of how a list of such numbers should be stored in hardware.

![](gpu_cpu_system.png)

*A GPU and its memory beside the CPU. Figure from NVIDIA's [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html).*

Since hardware needs to support any arbitrary shape of data, it often exposes to us, the algorithm-writer, a 1-dimensional view of memory. Each slot in memory has an *address*, that can be thought of as a 1-dimensional index, and as programmers we can choose to store elements at specific addresses, or load elements from specific addresses.

### matrix example
Let's take a $3 \times 4$ matrix $M$ as an example, and see where we can store each logical element in memory.

First, we ask our hardware for memory, and if we're dealing with $4$ byte floats, we ask for $3 \times 4 \times 4 = 48$ bytes. The hardware returns us the address $a$ at which our allocated memory resides, and we as the programmer can do anything with the $48$ bytes starting at $a.$ For simplicity's sake, assume subsequent addressing is relative to this offset $a.$

![](cute_alloc.png)

*Above each slot: its offset from $a$. Below: the address where it starts.*

In reality, any coordinate $(i, j)$ can be stored at an arbitrary one of the $12$ slots starting at $a,$ as long as no two cells are mapped to the same address. However, generating such an arbitrary logical $\to$ physical mapping gives algorithm (kernel) writers no guarantee about what the hardware will do when accessing these elements.

![](cute_arbitrary.png)

*Top: the matrix, coloured by row. Bottom: memory, by offset. A valid placement, but position in the grid says nothing about the offset.*

There are some nice 'layouts' we can choose:
- store the elements of a row of $M$ contiguously (successively) in memory, and pack the rows together. This is a **row major** layout.
- store the elements of a column of $M$ contiguously, and pack the columns together. This is a **column major** layout.

![](cute_majors.png)

*Matrix above, memory below. Cells of one colour are stored together: a row (top) or a column (bottom).*

Obviously, these layouts are nice to look at, much nicer than our random layout. However, these layouts are also nice for the hardware:
- with the row-major layout, when we access elements in a row successively, we access successive elements in memory, meaning our hardware can serve several of them with one fetch. Memory is read in contiguous chunks (a cache line on a CPU, a coalesced transaction on a GPU), so loading one element brings its neighbours along, and the elements we need next are already there.
- [to the reader: replace every occurrence of *row* in the above line with *column*].

However, sometimes we'd like different layouts to suit the needs of our hardware. For example, many algorithms work on one small block of a matrix at a time, and want all of that block close together in memory. Row major spreads a block over several rows that are far apart, so instead we can store the matrix *tile by tile*: the elements of one tile contiguously, and the tiles packed together.

![](cute_tiles.png)

*Matrix above, memory below. Cells of one colour are one tile, stored together.*

This layout is neither row major nor column major $\rightarrow$ how do we abstractly represent something like this?

## shapes & strides
Let's look back at our column-major example, and try to quantify what is required to represent such a tensor (matrix in this example).

For one, we need to know where our data starts in memory so that we can use it as our base to offset off of: CuTe does this with an *iterator*, which is effectively just an abstraction of a base address.

Secondly, we need some way to represent the mapping between logical coordinates of our tensor, and physical memory locations (offset of our iterator / base address), where the corresponding value is stored. This is our *layout*:

![](cute_layout.png)

*Each cell: its coordinate $(i, j)$ above, its offset in memory below.*

In our column major case, our layout must trivially have a *shape* $\to$ a tuple of numbers that represents how large our tensor is along each axis. In this case, our tensor has shape $S = (3, 4).$

Additionally, notice that in our case the change in memory offset along the logical rows, and the change in memory offset along the logical columns, is quite uniform. In this case, to jump along rows, we must simply increase our address by $1$, and to jump along columns, we can increase our address by $3$. We call this a *stride*, which tells us how far in memory we need to move to increment our logical coordinate along some axis by 1. Since we need such a quantity along every axis, we represent this as some tuple too.

Hence, maybe we can represent a rank-$n$ tensor as:
- a base address / iterator
- an $n$-tuple that describes the shape
- an $n$-tuple that consists of the strides.

We call the shape + stride taken together, the layout.

In fact, we can represent any rank-$n$ tensor whose physical offset is some *affine function* of the logical coordinate in this form. Practically, this means such a tensor has uniform strides along each axis.

With base address $a$ and strides $(s_0, \ldots, s_{n-1})$, the coordinate $(c_0, \ldots, c_{n-1})$ is stored at

$$
a + s_0 c_0 + s_1 c_1 + \cdots + s_{n-1} c_{n-1} .
$$

For our column-major matrix, with strides $(1, 3)$, the element at $(2, 1)$ is at $a + 1 \cdot 2 + 3 \cdot 1 = a + 5$:

![](cute_affine.png)

*Two steps along rows, then one along columns: $+1$, $+1$, $+3$.*

Now, we can represent cool patterns:
- *padding*: the stride between columns doesn't have to equal the number of rows. Making it larger leaves unused slots between consecutive columns (BLAS calls this stride the *leading dimension*). This is useful on a GPU, whose shared memory is split into [32 banks](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html): consecutive 4 byte slots go to consecutive banks, and threads that read different slots of the same bank at the same time must take turns. For a $32 \times 32$ matrix of floats with strides $(1, 32)$, a whole row sits in one bank. With strides $(1, 33)$, every element of a row is in a different bank.

![](cute_padding.png)

*The bank of each element, for the top-left corner of the matrix. Orange: one row.*

- *transpose*: if we swap the two entries of the shape, and the two entries of the strides, the same memory is read as $M^\top.$ Nothing is copied.

![](cute_transpose.png)

*The offset of each element. Both are the same $12$ slots of memory.*

Looks good! Are we done? Represent tensors with a pointer, a shape, and a stride?

**A problem:** What about our tiled matrix? Here, the strides are not uniform $\rightarrow$ moving to the next column is $+1$ inside a tile and $+3$ when we cross into the next tile, so no pair of strides can describe it.

![](cute_tiles_steps.png)

*Each cell: its coordinate $(i, j)$ above, its offset below. The steps along the first row and the first column are marked.*

We can cheat, by increasing the rank. Split the row coordinate $i$ into where we are inside a tile, $i'$, and which tile we're in, $I$, and do the same with $j.$ Now the strides are uniform again: $i'$ moves by $2$, $I$ by $8$, $j'$ by $1$ and $J$ by $4.$ So our tiled matrix is a rank-4 tensor with shape $(2, 2, 2, 2)$ and strides $(2, 8, 1, 4).$

However, our matrix isn't rank-4. It has rows and columns, and an algorithm that asks for the element at $(i, j)$ shouldn't have to know that it's stored in tiles at all. What we'd like is to keep two axes, and let each axis be made of smaller pieces. How do we solve this problem?

## nested layouts, modes
Notice that in the above example, to move along a row we have two important strides: $1$, which allows us to move within a tile, and $4$, which allows us to move across a tile (and maintain our intra-tile coordinate). Similarly, if we squint hard enough we can see that we also have two important shapes along the row dim: $2$ for the width of a tile, and $2$ for the number of tiles along the row dimension.

Therefore, it seems like the horizontal axis (which was represented in the second element of our tuple) itself has $2$ important coordinates or axes.

Let us put formalisms aside, and see how we *intuitively* might represent that notationally in a simpler example, with no vertical tiling. Here, (since CuTe assigns axes column-major), maybe we could describe the shape as $(2, (2, 2))$, and the stride as $(2, (1, 4))$? Then, we still have two axes (since this is a $2$-tuple), but we can signify that the second axis itself is composed of a two-level hierarchy.

Indeed, this is what CuTe calls nested layouts (layouts inside layouts), and in our previous example we'd label the shape and stride as $((2, 2), (2, 2))$ and $((2, 8), (1, 4))$ respectively. Each element of the outermost tuple is called a 'mode'.

Now we have a way to represent tiled tensors! To index such a tensor, we can now represent the tile index and the index within the tile seperately, for example the coordinate $((1, 0), (0, 1))$ is row $1$ within tile-row $0$, and column $0$ within tile-column $1$. That is the element $M_{12}$, at offset $2 \cdot 1 + 8 \cdot 0 + 1 \cdot 0 + 4 \cdot 1 = 6.$

 Notice that nested layouts, e.g., $\{((2, 2), (2, 2)), ((2, 8), (1, 4))\},$ are physically equivalent to the flattened representation $\{(2, 2, 2, 2), (2, 8, 1, 4)\},$ and simply differ in the way they are indexed.

## an entire layout algebra
Now that we've defined our layouts, maybe we can figure out interesting ways to make constructing these layouts more ergonomic? For example, what if I've decided that I want to create $2 \times 2$ tiles for a tensor (column-major), and each tile is $5 \times 4,$ row major. I can construct the tensor's layout in terms of its tiles: shape $(2, 2)$ with strides $(1, 2)$, and the layout in terms of the shape of each tile: shape $(5, 4)$ with strides $(4, 1)$, but how do I combine these layouts to get the 'element space' layout of the final tensor?

![](cute_tile_parts.png)

*Left: the four tiles, each with its coordinate and the order it's stored in. Right: the offsets inside one tile.*

I'd like to call this the 'layout product', but we don't really know how to construct such a final layout yet.

Let's work on some building blocks first...

### concatenation

### composition
Let's think more abstract now. What is a layout? At this point you'd probably say "Satvik, it's a shape and a stride, duh." Right, but a higher-level, what is the role of a layout? What purpose does it serve? *Sorry for getting philosophical.*

If we think hard enough, we realise that a layout is simply a map from a logical coordinate space (indices of a tensor) to a physical offset (from an arbitrary base address). For a layout $L$ with shape $(n_0, \ldots, n_{k-1})$ and strides $(s_0, \ldots, s_{k-1})$, for a coordinate $(c_0, \ldots, c_{k-1})$ we can simply dot product with the strides to yield the physical offset. If the layout is nested, we can just first flatten it (and the corresponding index)! Let us call this map the 'layout function'.

Since we can compose functions, why don't we compose layouts by composing their corresponding layout functions?

However, we have a problem. Let's say we have layouts $A$ and $B,$ with shapes $(3, 4)$ and $(1, 2).$ $B$'s layout function gives back a single number, say $5.$ But $A$'s layout function wants a coordinate $(i, j)$, with $i < 3$ and $j < 4.$ So before we can apply $A,$ we have to turn $5$ into the coordinate it stands for in $A$'s shape. We do this by counting through $A$'s coordinates in order, with the first entry moving fastest: $(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), \ldots$ The index $5$ is the sixth of these, $(2, 1)$, or in general $(5 \bmod 3, \lfloor 5 / 3 \rfloor).$ Then $A(B(\cdot)) = A(2, 1).$

For example, take the layout of our tiles from before, $B$: shape $(2, 2)$ with strides $(1, 2).$ Its layout function takes a tile's coordinate $(I, J)$ to the tile's number, $I + 2J.$ Each tile holds $20$ elements, so tile number $k$ starts at offset $20k$, and that's a layout too, $A$: shape $(4)$ with stride $(20).$ Composing them,

$$
(A \circ B)(I, J) = A(I + 2J) = 20I + 40J,
$$

which is again a layout: shape $(2, 2)$ with strides $(20, 40).$ It takes a tile's coordinate straight to where that tile starts in memory.

![](cute_compose.png)

*Left to right: a tile's coordinate, its number, and where it starts.*

This is sort of an indirection: $B$ tells us given a coordinate, what is a tile's *logical index*, and $A$ tells us given a logical index, what is a tile's *physical index*.

**When can we compose?** Two things have to hold for $A \circ B$:
- every number $B$ gives back must be a valid index into $A$, so $B$ can't reach further than the number of elements $A$ has.
- the result has to be a layout again, with a shape and strides. This isn't automatic: $B$'s strides have to line up with $A$'s shape. For example, if $A$ has shape $(3, 4)$ with strides $(1, 10)$, and $B$ has shape $(6)$ with stride $(2)$, then $A \circ B$ gives the offsets $0, 2, 11, 20, 22, 31.$ No shape and strides, nested or not, produce those, because stepping by $2$ doesn't fit evenly into $A$'s rows of $3.$

CuTe calls these the *divisibility conditions*, and checks them when the code is compiled wherever it can.

### complementation