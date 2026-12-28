# Transformer Maths

## Notations
* $B$: Batch Size
* $L$: Sequence Length
* $M$: Memory Length (Length of sequence being attended to)
* $D$: Model Dimension (sometimes called `d_model` or `embedding_dim`)
* $V$: Vocabulary Size
* $F$: Feed-forward layer hidden size
* $H$: Number of attention heads in a layer
* $D_{K}$: Size of each attention key or value (sometimes called `d_kv` or `d_k`/`d_v`) It's usually equal to $D/H$.
* $N$: Number of transformer layers

## Pre-requisites
- Given $A \in \mathbb{R}^{m \times p}$ and $B \in \mathbb{R}^{p \times n}$, the matrix-matrix product AB requires $2mnp$ FLOPs.
	logseq.order-list-type:: number
	- $(AB)_{ij} = A_{i,:}^T B_{:,j}$ where $A_{i,:}, B_{:,j}$ are the $\text{i}^{\text{th}}$ row and $\text{j}^{\text{th}}$ column of A and B respectively.
	- Computing $(AB)_{ij}$ requires $p$ multiplications and $p$ additions = $2p$ floating point operations
		- Though technically we will only be performing $p - 1$ additions, but we are making approximate calculations or $O(\cdot)$ calculations
	- There are $mn$ elements in $(AB)$ so total FLOPs = $(2p)(mn) = 2mnp$
- A linear layer with $d_{in}$ input features and $d_{out}$ output features (without bias) has $d_{out} d_{in}$ parameters.
	logseq.order-list-type:: number
	- The weight matrix associated with this layer will be of size $d_{out} \times d_{in}$
- In FLOPs calculation, we usually only account for matrix multiplications because other operations such as element-wise computations, norm computations utilise insignificant FLOPs in comparison to matrix multiplication.

## Layer-wise Maths
### Embedding Layer
- Parameter Count: $VD$
	- The lookup table is of size $VD$
- FLOPs Count: 0
	- No addition/multiplication performed. We just perform a lookup.
### RMS Norm Layer
$$
RMSNorm(x_{i}) = \frac{x_{i}}{RMS(x)} g_{i}
$$
where $RMS(x) = \sqrt{\frac{1}{D} \sum_{i = 1}^{D} x_{i}^{2} + \epsilon}$ and $g_{i}$ is the gain parameter.
Alternatively, the layer can be represented as:
$$
RMSNorm(x) = \frac{x \odot g}{\sqrt{\frac{1}{D} x^Tx + \epsilon}}
$$

- Parameter Count: $D$
	- Corresponding to each dimension in the input vector we have a gain parameter.
- FLOPs Count: $2DL + DL + DL = 4DL$
	- $x \in \mathbb{R}^{L \times D}$, $g \in \mathbb{R}^{D}$
	- FLOPs in $x^Tx = L \times (2D) = 2DL$ ($D$ multiplications and $D$ additions)
	- FLOPs in $x \odot g = L \times D$ ($D$ multiplications across sequence length of $L$)
	- Element-wise division costs another $L \times D$

### SwiGLU FeedForward Layer
$$
FFN(x) = SwiGLU(x, W_{1}, W_{2}, W_{3}) = W_{2} (SiLU(W_{1}x) \odot W_{3} x)
$$
where,
$$
SiLU(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$
$$
GLU(x, W_{1}, W_{2}) = \sigma(W_{1} x) \odot W_{2} x
$$
- Parameter Count: $3DF$
	- $x \in \mathbb{R}^{L \times D}$
	- $W_{1}, W_{3} \in \mathbb{R}^{F \times D}$
	- $W_{2} \in \mathbb{R}^{D \times F}$
- FLOPs Count: $6FDL$
	- **Assumption:** Usually we assume that $e^{-x}$ takes 1 floating point operation.
		- Anyways this will not matter a lot because applying SiLU is $O(F)$ operation whereas the matrix multiplication is $O(DF)$ operation (for each $x \in \mathbb{R}^{D}$).
	- Each matrix multiplications take $2FDL$ FLOPs.
### Rotary Positional Encoding (RoPE)
- Parameter Count: 0
	- RoPE is not a learned encoding
- FLOPs Count: $4D_{K}L$
	- Each 2-D rotation costs $8$ FLOPs (Matrix Multiplication between matrices of size $2 \times 2$ and $2 \times 1$).
		- Note here we are using the $2mnp$ rule defined above. However, the actual number of FLOPs is $6$ (for each row of final result we do $2$ multiplications + $1$ additions, in total $6$ FLOPs). This is in-line with $2mnp$ rule is actually $(p + p - 1) \times mn$.
	- There are $\frac{D_K}{2}$ such multiplications across a sequence of length $L$.
### Scaled Dot-Product Attention
$$
\text{Attention}(Q, K, V) = \text{softmax} \left ( \frac{QK^T}{\sqrt{d_k}} \right) V
$$
- Note that this layer assumes that: $Q, K, V = W_QX, W_KX, W_VX$ has already been applied.
- Parameter Count: 0
	- Since the Query, Key and Value has already been computed, this layer doesn't have any learnable parameter
- FLOPs Count: $4L^2D_{K}$
	- **Notation:** Let $S = \text{softmax} \left ( \frac{QK^T}{\sqrt{d_k}} \right)$
	- $Q \in \mathbb{R}^{L \times D_{K}}, K \in \mathbb{R}^{L \times D_{K}}$, so $QK^T$ accounts for $2L^2D_{K}$ FLOPs
	- $S \in \mathbb{R}^{L \times L}, V \in \mathbb{R}^{L \times D_{K}}$, so $SV$ accounts for $2L^2D_{K}$ FLOPs

### Causal Multi-Head Attention
$$
MultiHead(Q, K, V) = Concat(head_{1}, ..., head_{n}) \\
\text{for } head_{i} = Attention(Q_{i}, K_{i}, V_{i})
$$
The entire layer can be summarised as:
$$
MultiHeadSelfAttention(x) = W_{O} MultiHead(W_{Q} x, W_{K} x, W_{V} x)
$$
- Parameter Count: $4D^2$
	- Assuming $D_K = \frac{D}{H}$, $W_{Q}, W_{K}, W_{V}, W_{O} \in \mathbb{R}^{D \times D}$
- FLOPs Count: $4L^2D + 8LD + 8D^2L \approx 4L^2D + 8D^2L$
	- Projections using matrix $W_Q, W_K, W_V, W_O$ account for $8D^2L$ FLOPs ($4\times (2D) \times (LD)$ FLOPs)
	- Application of RoPE to Query and Key: $2 \times H \times 4D_{K}L = 8LD$ (assuming $D_K = \frac{D}{H}$)
	- Scaled Dot-Product Attention: $H \times 4L^2D_{K} = 4 L^2 D$ (assuming $D_K = \frac{D}{H}$)
	- The last approximation holds because the dominating terms come from projection and attention

### Transformer Layer/Block
$$
	y = x + MultiHeadSelfAttention(RMSNorm(x)) \\
	z = y + FFN(RMSNorm(y))
$$

- Parameter Count: $4D^2 + 2D + 3DF$
	- Multi-head Self Attention Parameter Count: $4D^2$
	- RMS Norm Parameter Count: $2 \times D = 2D$
	- Feed Forward Parameter Count: $3DF$

- FLOPs Count: $4L^2D + 8D^2L + 8DL + 6FDL \approx 4L^2D + 8D^2L + 6FDL$
	- Multi-head Self Attention FLOPs count: $4L^2D + 8D^2L$
	- RMSNorm FLOPs count: $2 \times 4DL = 8DL$
	- Feed Forward FLOPs Count: $6FDL$

## Entire Transformer
- Parameter Count: $2 \times VD +  4ND^2 + 2ND + 3NDF + D \approx 2VD +  4ND^2 + 3NDF$
	- Input Embedding Layer: $VD$
	- Transformer Layers: $N \times (4D^2 + 2D + 3DF) = 4ND^2 + 2ND + 3NDF$
	- RMSNorm: D
	- Output Embedding Layer: $VD$
- FLOPs Count: $4NL^2D + 8ND^2L + 6NFDL + 2VDL + 3DL \approx 4NL^2D + 8ND^2L + 6NFDL + 2VDL$
	- Input Embedding Layer: $0$
	- Transformer Layer: $N \times (4L^2D + 8D^2L + 6FDL) = 4NL^2D + 8ND^2L + 6NFDL$
	- RMSNorm: $3DL$
	- Output Linear Layer:
		- Matrix Multiplication between matrices of size $L \times D$ and $D \times V$
		- FLOPs: $2VDL$