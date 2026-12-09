# Graph Neural Networks — Learning on Relational Structure

## The Problem

Images live on grids, text on sequences. But molecules, social networks, citation graphs and meshes live on **graphs**: arbitrary nodes with arbitrary connections. There is no fixed ordering of neighbors, so convolutions and RNNs don't apply directly.

A graph is G = (V, E) with node features X ∈ ℝ^{N×F} and adjacency matrix A ∈ {0,1}^{N×N}.

## Message Passing

Every GNN in this module is a variant of one idea: each node updates its representation by aggregating messages from its neighbors.

```
h_v^{(l+1)} = UPDATE( h_v^{(l)}, AGGREGATE({ h_u^{(l)} : u ∈ N(v) }) )
```

AGGREGATE must be **permutation invariant** (sum, mean, max, attention-weighted sum), because neighbors have no natural order. After L layers, each node "sees" its L-hop neighborhood.

## GCN (Kipf & Welling)

Add self-loops and symmetrically normalize the adjacency:

```
Â = A + I,    D̂_ii = Σ_j Â_ij
H^{(l+1)} = σ( D̂^{-1/2} Â D̂^{-1/2} H^{(l)} W^{(l)} )
```

The normalization keeps feature scale stable regardless of node degree. It is a first-order approximation of spectral graph convolution.

## GraphSAGE (Hamilton et al.)

Separate the node's own features from its neighborhood summary, then concatenate:

```
h_v' = σ( W · [ h_v ‖ MEAN_{u∈N(v)} h_u ] )
```

Because it learns an aggregation function rather than a fixed spectral filter, it is **inductive**: it generalizes to nodes and graphs unseen during training.

## GAT (Veličković et al.)

Learn how much each neighbor matters, using attention:

```
e_vu = LeakyReLU( aᵀ [ W h_v ‖ W h_u ] )
α_vu = softmax_u(e_vu)               (over u ∈ N(v))
h_v' = σ( Σ_u α_vu W h_u )
```

Multi-head attention concatenates (or averages) several independent heads for stability.

## Graph-Level Readout

For whole-graph prediction (e.g. molecule properties), pool node embeddings into one vector: `global_mean_pool`, `global_max_pool`, `global_add_pool`. Sum pooling is the most expressive (it can count); mean is the most stable.

## Connection to the Code

- `Graph` stores X and A; `GCNLayer`, `GraphSAGELayer`, `GATLayer` implement the three update rules above, forward and backward, in NumPy.
- `SimpleGCN` stacks two GCN layers for node classification.
- `karate_club_graph()` builds Zachary's Karate Club: 34 members, and the task is predicting which faction each joins after the club split. Semi-supervised, with only a few labeled nodes.

## Limits

- **Over-smoothing:** with many layers, all node embeddings converge to the same vector.
- **Expressivity:** message-passing GNNs are at most as powerful as the 1-WL graph isomorphism test (Xu et al., 2019). Some non-isomorphic graphs look identical to them.
- **Over-squashing:** information from exponentially many distant nodes is squeezed into a fixed-size vector.

## Key Insight for Breakthroughs

GNNs build in **permutation symmetry**, the same principle as CNNs' translation symmetry. Geometric deep learning generalizes this: pick the symmetry group of your data and build networks equivariant to it.

## References
- Kipf & Welling (2017) "Semi-Supervised Classification with Graph Convolutional Networks"
- Hamilton, Ying & Leskovec (2017) "Inductive Representation Learning on Large Graphs" (GraphSAGE)
- Veličković et al. (2018) "Graph Attention Networks"
- Xu et al. (2019) "How Powerful are Graph Neural Networks?" (GIN)
- Bronstein et al. (2021) "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges"
