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

In reality, any coordinate $(i, j)$ can be stored at an arbitrary one of the $12$ slots starting at $a,$ as long as no two cells are mapped to the same address. However, generating such a arbitrary logical $\to$ physical mapping gives algorithm (kernel) writers no guarantee about what the hardware will do when accessing these elements.

![](cute_arbitrary.png)

*Top: the matrix, coloured by row. Bottom: memory, by offset. A valid placement, but position in the grid says nothing about the offset.*

There are a some nice 'layouts' we can choose:
- store the elements of a row of $M$ contiguously (succesively) in memory, and pack the rows together. This is a **row major** layout.
- store the elements of a column of $M$ contiguously, and pack the columns together. This is a **column major** layout.

![](cute_majors.png)

*Matrix above, memory below. Cells of one colour are stored together: a row (top) or a column (bottom).*

Obviously, these layouts are nice to look at, much nicer than our random layout. However, these layouts are also nice for the hardware:
- with the row-major layout, when we access elements in a row succesively, we access succesive elements in memory, meaning our hardware can serve several of them with one fetch. Memory is read in contiguous chunks (a cache line on a CPU, a coalesced transaction on a GPU), so loading one element brings its neighbours along, and the elements we need next are already there.
- [to the reader: replace every occurence of *row* in the above line with *column*].

However, sometimes we'd like different layouts to suit the needs of our hardware. For example, many algorithms work on one small block of a matrix at a time, and want all of that block close together in memory. Row major spreads a block over several rows that are far apart, so instead we can store the matrix *tile by tile*: the elements of one tile contiguously, and the tiles packed together.

![](cute_tiles.png)

*Matrix above, memory below. Cells of one colour are one tile, stored together.*

This layout is neither row major nor column major $\rightarrow$ how do we abstractly represent something like this?

## shapes & strides
Let's look back at our column-major example, and try to quantity what is required to represent such a tensor (matrix in this example).

For one, we need to know where our data starts in memory so that we can use it as our base to offset off of: CuTe does this with an *iterator*, which is effectively just an abstraction of a base address.

Secondly, we need some way to represent the mapping between logical coordinates of our tensor, and physical memory locations (offset of our iterator / base address), where the corresponding value is stored. This is our *layout*:

![](cute_layout.png)

*Each cell: its coordinate $(i, j)$ above, its offset in memory below.*

In our column major case, our layout must trivially have a *shape* $\to$ a tuple of numbers that represents how large our tensor is along each axis. In this case, our tensor has shape $S = (3, 4).$

Additionally, notice that in our case the change in memory offset along the logical rows, and the change in memory offset along the logical columns, is quite uniform. In this case, to jump along rows, we must simply increase our address by $1$, and to jump along columns, we can increase our address by $3$. We call this a *stride*, which tells us how far in memory we need to move to increment our logical coordinate along some axis by 1. Since we need such a quantity along every axis, we represent this as some tuple too.

Hence, maybe we can represent a rank-$n$ tensor as:
- a base address / iterator
- a $n$-tuple that describes the shape
- a $n$-tuple that consists of the strides.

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

What about our tiled matrix? Here, the strides are not uniform: moving to the next column is $+1$ inside a tile and $+3$ when we cross into the next tile, so no pair of strides can describe it.

![](cute_tiles_steps.png)

*Each cell: its coordinate $(i, j)$ above, its offset below. The steps along the first row and the first column are marked.*

We can cheat, by increasing the rank. Split the row coordinate $i$ into where we are inside a tile, $i'$, and which tile we're in, $I$, and do the same with $j.$ Now the strides are uniform again: $i'$ moves by $2$, $I$ by $8$, $j'$ by $1$ and $J$ by $4.$ So our tiled matrix is a rank-4 tensor with shape $(2, 2, 2, 2)$ and strides $(2, 8, 1, 4).$

However, our matrix isn't rank-4. It has rows and columns, and an algorithm that asks for the element at $(i, j)$ shouldn't have to know that it's stored in tiles. What we'd like is to keep two axes, and let each axis be made of smaller pieces. CuTe calls each axis a *mode*, and allows a mode to itself be a tuple: a *nested* layout. Our tiled matrix has shape $((2, 2), (2, 2))$ and strides $((2, 8), (1, 4))$: two modes, rows and columns, that each consist of a position inside a tile and a tile.