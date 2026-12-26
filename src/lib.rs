//! # spectral-fingerprint
//!
//! **Spectral fingerprinting for code similarity — eigenvalue decomposition of AST adjacency matrices.**
//!
//! This crate converts code structure into compact, fixed-length "fingerprints" using
//! eigenvalue decomposition. A function's AST becomes an adjacency matrix; the eigenvalues
//! form a 64-dimensional vector that captures structural topology and is invariant to node
//! ordering. Functions with the same tree shape get the same fingerprint, whatever their
//! names, literals or node types. Different shapes can share a spectrum, so a
//! match is a candidate rather than proof.
//!
//! ## The Key Insight
//!
//! An adjacency matrix `A` of a graph `G` encodes all connectivity information. Its
//! eigenvalue decomposition `A = QΛQᵀ` reveals fundamental structural properties:
//! the largest eigenvalue correlates with graph density, the eigenvalue spectrum determines
//! path counts between nodes, and the spectral gap relates to connectivity robustness.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                      Source Code (AST)                       │
//! └────────────────────────┬────────────────────────────────────┘
//!                          │
//!                     ┌────▼────┐
//!                     │CodeGraph│  ast_matrix.rs — adjacency matrix + node metadata
//!                     └────┬────┘
//!                          │ eigenvalue decomposition (Householder + bisection)
//!                     ┌────▼─────────────┐
//!                     │SpectralFingerprint│  fingerprint.rs — 64-dim L2-normalized vector
//!                     └────┬─────────────┘
//!                          │
//!               ┌──────────┼──────────┐
//!               │          │          │
//!         ┌─────▼────┐ ┌──▼───┐ ┌───▼──────┐
//!         │Similarity│ │LSH   │ │StructDiff│
//!         │  Index   │ │Hash  │ │          │
//!         └─────┬────┘ └──┬───┘ └──────────┘
//!               │         │
//!         ┌─────▼─────────▼──────┐
//!         │   BatchProcessor     │  batch.rs — directory-level duplicate detection
//!         └──────────────────────┘
//! ```
//!
//! # Quick Start
//!
//! ```
//! use spectral_fingerprint::{CodeGraph, CodeNode, SpectralFingerprint};
//!
//! // Build a code graph from a tree of AST nodes.
//! let nodes = vec![
//!     CodeNode::new("fn", Some("my_func".into()), 0),
//!     CodeNode::new("if", None, 1),
//!     CodeNode::new("return", None, 2),
//! ];
//! let parents = vec![None, Some(0), Some(1)];
//! let graph = CodeGraph::from_tree(nodes, &parents).unwrap();
//!
//! // Compute a spectral fingerprint.
//! let fp = SpectralFingerprint::from_graph(&graph).unwrap();
//!
//! // Compare with another fingerprint.
//! let fp2 = SpectralFingerprint::from_graph(&graph).unwrap();
//! let similarity = fp.cosine_similarity(&fp2);
//! assert!(similarity > 0.99);
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod ast_matrix;
pub mod batch;
pub mod diff;
mod eigen;
pub mod fingerprint;
pub mod hash;
pub mod similarity;

// Re-export key types.
pub use ast_matrix::{CodeGraph, CodeNode, GraphError, MAX_NODES};
pub use batch::{BatchError, BatchProcessor, BatchResult, DuplicatePair, FunctionEntry};
pub use diff::{DiffEntry, StructuralDiff};
pub use fingerprint::{FingerprintError, SpectralFingerprint, FINGERPRINT_LEN};
pub use hash::{SpectralHash, HASH_BITS, NUM_TABLES};
pub use similarity::{Cluster, SimilarityIndex, SimilarityMatch};
