# spectral-fingerprint

Spectral fingerprinting for code similarity — eigenvalue decomposition of AST adjacency matrices.

[![crates.io](https://img.shields.io/crates/v/spectral-fingerprint.svg)](https://crates.io/crates/spectral-fingerprint)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## The Big Idea

Every function's abstract syntax tree has a **shape** — a topology of parent-child relationships between nodes. Two functions with the same structure look the same even if they use different variable names or literals. Only the shape of the tree is used: node types are ignored too, so a `for` and an `if` with the same children are identical.

**Spectral fingerprinting** converts that shape into a fixed-length vector:

1. **AST → Adjacency Matrix**: Each AST node becomes a vertex; parent-child edges become entries in a symmetric adjacency matrix.
2. **Adjacency Matrix → Eigenvalues**: The eigenvalues of the adjacency matrix capture its structural properties — connectivity, branching factor, depth distribution.
3. **Eigenvalues → Fingerprint**: We extract the top 64 eigenvalues (by absolute value), pad with zeros if needed, and L2-normalize the result.

The result is a **64-dimensional vector**, a compact summary of the shape. It is not unique: different trees can share a spectrum. Treat a match as a candidate to look at, not as proof.

Normalizing removes size (every star, whatever its number of children, points the same way), so each fingerprint also keeps its `scale`, the length before normalizing. Duplicate detection uses `size_aware_similarity`, the cosine similarity multiplied by the ratio of the smaller scale to the larger.

## Why Eigenvalues Capture Structure

An adjacency matrix `A` of a graph `G` encodes all connectivity information. Its eigenvalue decomposition `A = QΛQᵀ` reveals fundamental properties:

- **The largest eigenvalue** is bounded by the maximum degree and correlates with graph density.
- **The eigenvalue spectrum** determines the number of paths of each length between nodes. Two graphs with the same spectrum are **cospectral** — they share all path-count statistics.
- **The spectral gap** (difference between the two largest eigenvalues) relates to expansion properties and connectivity robustness.
- **Negative eigenvalues** indicate bipartite-like substructures (alternating node types in the AST).

## Computing the eigenvalues

No external linear algebra library is needed. The adjacency matrix is reduced to tridiagonal form by Householder reflections, and the eigenvalues are found by bisection on its Sturm sequence. A tree's eigenvalues come in pairs `+λ` and `-λ`, so power iteration does not work here.

The matrix is dense, so a graph is limited to `MAX_NODES` (2048) nodes.

## Similarity Measures

Three comparison methods are provided:

| Method | Formula | Properties |
|--------|---------|------------|
| **Cosine Similarity** | `dot(a,b) / (‖a‖·‖b‖)` | Scale-invariant, 1.0 = identical direction |
| **L2 Distance** | `‖a - b‖₂` | Magnitude-sensitive, 0.0 = identical |
| **Jaccard (binarized)** | `|A∩B| / |A∪B|` on sign bits | Robust to magnitude noise, discrete |

## Locality-Sensitive Hashing

**LSH via random projections** narrows down which fingerprints to compare:

1. Generate 128 random projection vectors
2. Hash each fingerprint by computing `sign(projection · fingerprint)` for each projection
3. Split the 128-bit hash into 8 sub-hashes (bands)
4. Candidates sharing any sub-hash bucket are approximate neighbors
5. Verify with exact cosine similarity

Identical fingerprints are always found; similar ones usually are, without a guarantee. The lookup itself scans every entry, so it saves cosine computations rather than changing the growth rate.

## Quick Start

```rust
use spectral_fingerprint::{CodeGraph, CodeNode, SpectralFingerprint};

// Build a code graph from an AST-like tree
let nodes = vec![
    CodeNode::new("fn", Some("my_func".into()), 0),
    CodeNode::new("if", None, 1),
    CodeNode::new("return", None, 2),
    CodeNode::new("return", None, 2),
];
let parents = vec![None, Some(0), Some(1), Some(1)];
let graph = CodeGraph::from_tree(nodes, &parents).unwrap();

// Compute a 64-dimensional spectral fingerprint
let fp = SpectralFingerprint::from_graph(&graph).unwrap();

// Compare two fingerprints
let other = SpectralFingerprint::from_graph(&graph).unwrap();
assert!(fp.size_aware_similarity(&other) > 0.99);
```

## Batch Processing

```rust
use spectral_fingerprint::BatchProcessor;

let mut bp = BatchProcessor::new();
bp.register("foo", "src/lib.rs", "(fn foo (if (return 1) (return 2)))");
bp.register("bar", "src/utils.rs", "(fn bar (if (return 1) (return 2)))");

let result = bp.process().unwrap();
println!("Found {} duplicate pairs", result.duplicates.len());
```

## Structural Diffing

```rust
use spectral_fingerprint::{CodeGraph, StructuralDiff};

let old_graph = CodeGraph::from_sexp("(fn foo (if (return 1)))").unwrap();
let new_graph = CodeGraph::from_sexp("(fn foo (if (return 1)) (assign x))").unwrap();
let diff = StructuralDiff::diff(&old_graph, &new_graph);
println!("{}", diff.report());
```

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                      Source Code (AST)                       │
└────────────────────────┬────────────────────────────────────┘
                         │
                    ┌────▼────┐
                    │CodeGraph│  ast_matrix.rs — adjacency matrix + node metadata
                    └────┬────┘
                         │ eigenvalue decomposition (Householder + bisection)
                    ┌────▼─────────────┐
                    │SpectralFingerprint│  fingerprint.rs — 64-dim L2-normalized vector
                    └────┬─────────────┘
                         │
              ┌──────────┼──────────┐
              │          │          │
        ┌─────▼────┐ ┌──▼───┐ ┌───▼──────┐
        │Similarity│ │LSH   │ │StructDiff│
        │  Index   │ │Hash  │ │          │
        └─────┬────┘ └──┬───┘ └──────────┘
              │         │
        ┌─────▼─────────▼──────┐
        │   BatchProcessor     │  batch.rs — directory-level duplicate detection
        └──────────────────────┘
```

## Module Overview

| Module | Purpose |
|--------|---------|
| `ast_matrix` | `CodeGraph` and `CodeNode` — AST → adjacency matrix conversion |
| `fingerprint` | `SpectralFingerprint` — eigenvalue computation, similarity metrics |
| `similarity` | `SimilarityIndex` — top-K queries, threshold search, k-means clustering |
| `hash` | `SpectralHash` — locality-sensitive hashing for fast approximate search |
| `diff` | `StructuralDiff` — structural comparison of code graphs |
| `batch` | `BatchProcessor` — batch processing, incremental updates, LSH integration |

## Design Principles

- **Pure Rust** — no `unsafe`, no external math libraries (own eigenvalue solver)
- **Fixed-length fingerprints** — 64 eigenvalues regardless of input graph size
- **Serde-friendly** — the data types implement `Serialize`/`Deserialize`, and graphs and fingerprints are checked when loaded
- **Plain data** — flat `Vec<f64>` adjacency matrices, no trait objects

## Install

```toml
[dependencies]
spectral-fingerprint = "0.2"
```

See crates.io for the published version.

## Version history

See CHANGELOG.md. 0.1.0 computed wrong eigenvalues for trees; fingerprints saved by it must be recomputed and do not load.

## License

MIT
