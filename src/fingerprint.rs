//! Spectral fingerprinting via eigenvalue decomposition.
//!
//! A [`SpectralFingerprint`] is a fixed-length vector of eigenvalues derived
//! from a code graph's adjacency or Laplacian matrix. It supports comparison
//! via cosine similarity, L2 distance, and Jaccard on binarized values.

use crate::ast_matrix::CodeGraph;
use crate::eigen::extreme_eigenvalues;
use serde::{Deserialize, Serialize};

/// Fixed fingerprint length (number of eigenvalue slots).
pub const FINGERPRINT_LEN: usize = 64;

/// A spectral fingerprint: a fixed-length, L2-normalized vector of eigenvalues.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(try_from = "Saved")]
pub struct SpectralFingerprint {
    /// The eigenvalue vector (length = `FINGERPRINT_LEN`).
    pub eigenvalues: Vec<f64>,
    /// Optional label identifying the source function.
    pub label: Option<String>,
    /// Length of the eigenvalue vector before normalization. It grows with the
    /// size of the graph, which the normalized vector no longer shows.
    pub scale: f64,
}

/// The serialized form, checked before it becomes a fingerprint.
#[derive(Deserialize)]
struct Saved {
    eigenvalues: Vec<f64>,
    label: Option<String>,
    scale: f64,
}

impl TryFrom<Saved> for SpectralFingerprint {
    type Error = FingerprintError;

    fn try_from(saved: Saved) -> Result<Self, FingerprintError> {
        let finite = saved.eigenvalues.iter().all(|x| x.is_finite());
        if saved.eigenvalues.len() != FINGERPRINT_LEN
            || !finite
            || !saved.scale.is_finite()
            || saved.scale < 0.0
        {
            return Err(FingerprintError::Invalid);
        }
        Ok(Self {
            eigenvalues: saved.eigenvalues,
            label: saved.label,
            scale: saved.scale,
        })
    }
}

/// Errors during fingerprint computation.
#[derive(Debug, thiserror::Error)]
pub enum FingerprintError {
    #[error("graph is empty, cannot compute fingerprint")]
    EmptyGraph,
    #[error("graph is inconsistent, too large, not symmetric or has unusable weights")]
    InvalidGraph,
    #[error("fingerprint values are unusable (not finite, or the wrong length)")]
    Invalid,
}

impl SpectralFingerprint {
    /// Compute a spectral fingerprint from a [`CodeGraph`].
    ///
    /// Takes the eigenvalues of the adjacency matrix that are largest in
    /// absolute value (positive before negative on a tie), pads with zeros to
    /// [`FINGERPRINT_LEN`] and L2-normalizes. Only the shape of the graph is
    /// used: node types and labels are ignored.
    pub fn from_graph(graph: &CodeGraph) -> Result<Self, FingerprintError> {
        if graph.node_count == 0 {
            return Err(FingerprintError::EmptyGraph);
        }
        if !graph.is_valid() {
            return Err(FingerprintError::InvalidGraph);
        }
        let mut values = extreme_eigenvalues(&graph.adjacency, graph.node_count, FINGERPRINT_LEN);
        order_by_magnitude(&mut values);
        Self::from_eigenvalues(values)
    }

    /// Compute fingerprint with a label.
    pub fn from_graph_labeled(
        graph: &CodeGraph,
        label: impl Into<String>,
    ) -> Result<Self, FingerprintError> {
        let mut fp = Self::from_graph(graph)?;
        fp.label = Some(label.into());
        Ok(fp)
    }

    /// Create a fingerprint directly from eigenvalue data. Values past
    /// [`FINGERPRINT_LEN`] are dropped; non-finite values are an error.
    pub fn from_eigenvalues(mut values: Vec<f64>) -> Result<Self, FingerprintError> {
        values.resize(FINGERPRINT_LEN, 0.0);
        if values.iter().any(|x| !x.is_finite()) {
            return Err(FingerprintError::Invalid);
        }
        // Divide by the largest value first so that squaring cannot overflow.
        let largest = values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mut scale = 0.0;
        if largest > 0.0 {
            values.iter_mut().for_each(|x| *x /= largest);
            let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
            values.iter_mut().for_each(|x| *x /= norm);
            scale = largest * norm;
            if !scale.is_finite() {
                return Err(FingerprintError::Invalid);
            }
        }
        Ok(Self {
            eigenvalues: values,
            label: None,
            scale,
        })
    }

    /// Cosine similarity between two fingerprints (1.0 = identical direction).
    pub fn cosine_similarity(&self, other: &SpectralFingerprint) -> f64 {
        let dot: f64 = self
            .eigenvalues
            .iter()
            .zip(other.eigenvalues.iter())
            .map(|(a, b)| a * b)
            .sum();
        let norm_a: f64 = self.eigenvalues.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_b: f64 = other.eigenvalues.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm_a == 0.0 && norm_b == 0.0 {
            return 1.0;
        }
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    /// Cosine similarity multiplied by the ratio of the smaller [`scale`] to
    /// the larger. Cosine alone ignores size: every star, whatever its number
    /// of children, has the same direction. Duplicate detection uses this.
    ///
    /// [`scale`]: SpectralFingerprint::scale
    pub fn size_aware_similarity(&self, other: &SpectralFingerprint) -> f64 {
        let (small, large) = (self.scale.min(other.scale), self.scale.max(other.scale));
        let ratio = if large > 0.0 { small / large } else { 1.0 };
        self.cosine_similarity(other) * ratio
    }

    /// L2 (Euclidean) distance between two fingerprints.
    pub fn l2_distance(&self, other: &SpectralFingerprint) -> f64 {
        self.eigenvalues
            .iter()
            .zip(other.eigenvalues.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Jaccard similarity on binarized eigenvalues.
    ///
    /// Each eigenvalue is thresholded: > 0 → 1, else → 0.
    /// Jaccard = |intersection| / |union|.
    pub fn jaccard_similarity(&self, other: &SpectralFingerprint) -> f64 {
        let a_bits: Vec<bool> = self.eigenvalues.iter().map(|x| *x > 0.0).collect();
        let b_bits: Vec<bool> = other.eigenvalues.iter().map(|x| *x > 0.0).collect();
        let intersection = a_bits
            .iter()
            .zip(b_bits.iter())
            .filter(|(a, b)| **a && **b)
            .count();
        let union = a_bits
            .iter()
            .zip(b_bits.iter())
            .filter(|(a, b)| **a || **b)
            .count();
        if union == 0 {
            return 1.0; // both all-zero
        }
        intersection as f64 / union as f64
    }

    /// Raw eigenvalue slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.eigenvalues
    }
}

/// Sort by absolute value, largest first. Values equal in magnitude up to
/// rounding are ordered positive first, so that the order does not depend on
/// the rounding.
fn order_by_magnitude(values: &mut [f64]) {
    for x in values.iter_mut() {
        if x.abs() < 1e-9 {
            *x = 0.0;
        }
    }
    values.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    let mut start = 0;
    while start < values.len() {
        let mut end = start + 1;
        while end < values.len() && values[end - 1].abs() - values[end].abs() < 1e-8 {
            end += 1;
        }
        values[start..end].sort_by(|a, b| b.total_cmp(a));
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast_matrix::{CodeGraph, CodeNode};

    fn make_simple_graph() -> CodeGraph {
        let nodes = vec![
            CodeNode::new("fn", Some("test".into()), 0),
            CodeNode::new("if", None, 1),
            CodeNode::new("return", None, 2),
            CodeNode::new("return", None, 2),
        ];
        let parents = vec![None, Some(0), Some(1), Some(1)];
        CodeGraph::from_tree(nodes, &parents).unwrap()
    }

    #[test]
    fn test_fingerprint_from_graph() {
        let g = make_simple_graph();
        let fp = SpectralFingerprint::from_graph(&g).unwrap();
        assert_eq!(fp.eigenvalues.len(), FINGERPRINT_LEN);
    }

    #[test]
    fn test_fingerprint_empty_graph() {
        let g = CodeGraph::new();
        assert!(SpectralFingerprint::from_graph(&g).is_err());
    }

    #[test]
    fn test_identical_graphs_identical_fingerprint() {
        let g1 = make_simple_graph();
        let g2 = make_simple_graph();
        let fp1 = SpectralFingerprint::from_graph(&g1).unwrap();
        let fp2 = SpectralFingerprint::from_graph(&g2).unwrap();
        // Eigenvalues should be identical.
        assert!((fp1.eigenvalues[0] - fp2.eigenvalues[0]).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let g = make_simple_graph();
        let fp = SpectralFingerprint::from_graph(&g).unwrap();
        let sim = fp.cosine_similarity(&fp);
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_similarity_different() {
        let g1 = make_simple_graph();
        let nodes2 = vec![
            CodeNode::new("fn", Some("other".into()), 0),
            CodeNode::new("for", None, 1),
            CodeNode::new("assign", None, 2),
        ];
        let parents2 = vec![None, Some(0), Some(1)];
        let g2 = CodeGraph::from_tree(nodes2, &parents2).unwrap();
        let fp1 = SpectralFingerprint::from_graph(&g1).unwrap();
        let fp2 = SpectralFingerprint::from_graph(&g2).unwrap();
        // Both graphs are stars, whose spectra differ only in size.
        assert!((fp1.cosine_similarity(&fp2) - 1.0).abs() < 1e-9);
        assert!(fp1.size_aware_similarity(&fp2) < 0.9);
    }

    #[test]
    fn test_l2_distance_identical() {
        let g = make_simple_graph();
        let fp = SpectralFingerprint::from_graph(&g).unwrap();
        let dist = fp.l2_distance(&fp);
        assert!(dist.abs() < 1e-10);
    }

    #[test]
    fn test_l2_distance_different() {
        let g1 = make_simple_graph();
        let nodes2 = vec![
            CodeNode::new("fn", Some("x".into()), 0),
            CodeNode::new("for", None, 1),
        ];
        let g2 = CodeGraph::from_tree(nodes2, &[None, Some(0)]).unwrap();
        let fp1 = SpectralFingerprint::from_graph(&g1).unwrap();
        let fp2 = SpectralFingerprint::from_graph(&g2).unwrap();
        assert!(fp1.l2_distance(&fp2) > 0.0);
    }

    #[test]
    fn test_jaccard_identical() {
        let g = make_simple_graph();
        let fp = SpectralFingerprint::from_graph(&g).unwrap();
        let sim = fp.jaccard_similarity(&fp);
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_jaccard_all_positive() {
        // If all eigenvalues > 0 in both, Jaccard should be 1.0.
        let fp1 = SpectralFingerprint::from_eigenvalues(vec![1.0, 2.0, 3.0]).unwrap();
        let fp2 = SpectralFingerprint::from_eigenvalues(vec![3.0, 2.0, 1.0]).unwrap();
        let sim = fp1.jaccard_similarity(&fp2);
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_from_eigenvalues() {
        let fp = SpectralFingerprint::from_eigenvalues(vec![3.0, 1.0, 0.5]).unwrap();
        assert_eq!(fp.eigenvalues.len(), FINGERPRINT_LEN);
    }

    #[test]
    fn test_labeled_fingerprint() {
        let g = make_simple_graph();
        let fp = SpectralFingerprint::from_graph_labeled(&g, "my_func").unwrap();
        assert_eq!(fp.label.as_deref(), Some("my_func"));
    }

    #[test]
    fn test_as_slice() {
        let fp = SpectralFingerprint::from_eigenvalues(vec![1.0]).unwrap();
        assert_eq!(fp.as_slice().len(), FINGERPRINT_LEN);
    }
}
