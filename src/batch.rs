//! Batch processing: fingerprint directories of source files.
//!
//! [`BatchProcessor`] processes multiple "files" (represented as AST sexp strings),
//! builds fingerprints for all functions, and detects duplicates/near-duplicates.

use crate::ast_matrix::CodeGraph;
use crate::fingerprint::SpectralFingerprint;
use crate::hash::SpectralHash;
use crate::similarity::SimilarityMatch;
use serde::{Deserialize, Serialize};

/// A function extracted from a source file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionEntry {
    /// Function name or identifier.
    pub name: String,
    /// Source file path (logical).
    pub file: String,
    /// The AST as an s-expression string.
    pub sexp: String,
}

/// A duplicate pair detected during batch processing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DuplicatePair {
    /// First function.
    pub function_a: String,
    /// Second function.
    pub function_b: String,
    /// Cosine similarity score.
    pub similarity: f64,
    /// File of function_a.
    pub file_a: String,
    /// File of function_b.
    pub file_b: String,
}

/// Results of a batch processing run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchResult {
    /// Total number of functions processed.
    pub total_functions: usize,
    /// Number of unique fingerprints.
    pub unique_count: usize,
    /// Detected duplicate pairs.
    pub duplicates: Vec<DuplicatePair>,
    /// Number of near-duplicate clusters.
    pub cluster_count: usize,
}

/// A batch processor for code similarity detection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchProcessor {
    /// Registered functions.
    pub functions: Vec<FunctionEntry>,
    /// Computed fingerprints.
    pub fingerprints: Vec<SpectralFingerprint>,
    /// Similarity threshold for duplicate detection.
    pub duplicate_threshold: f64,
    /// Near-duplicate threshold (lower than duplicate).
    pub near_duplicate_threshold: f64,
}

/// Errors for batch processing.
#[derive(Debug, thiserror::Error)]
pub enum BatchError {
    #[error("failed to parse sexp for function '{name}': {error}")]
    ParseFailed { name: String, error: String },
    #[error("no functions registered")]
    NoFunctions,
    #[error("similarity thresholds must be finite numbers")]
    BadThreshold,
}

impl BatchProcessor {
    /// Create a new batch processor with default thresholds.
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
            fingerprints: Vec::new(),
            duplicate_threshold: 0.98,
            near_duplicate_threshold: 0.90,
        }
    }

    /// Create with custom thresholds.
    pub fn with_thresholds(duplicate: f64, near_duplicate: f64) -> Self {
        Self {
            functions: Vec::new(),
            fingerprints: Vec::new(),
            duplicate_threshold: duplicate,
            near_duplicate_threshold: near_duplicate,
        }
    }

    /// Register a function for processing.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        file: impl Into<String>,
        sexp: impl Into<String>,
    ) {
        self.functions.push(FunctionEntry {
            name: name.into(),
            file: file.into(),
            sexp: sexp.into(),
        });
    }

    /// Fingerprint the functions from index `from` onwards.
    fn fingerprint_from(&self, from: usize) -> Result<Vec<SpectralFingerprint>, BatchError> {
        self.functions[from..].iter().map(fingerprint).collect()
    }

    fn check_thresholds(&self) -> Result<(), BatchError> {
        if self.duplicate_threshold.is_finite() && self.near_duplicate_threshold.is_finite() {
            Ok(())
        } else {
            Err(BatchError::BadThreshold)
        }
    }

    fn pair(&self, a: usize, b: usize, similarity: f64) -> DuplicatePair {
        let (fa, fb) = (&self.functions[a], &self.functions[b]);
        DuplicatePair {
            function_a: fa.name.clone(),
            function_b: fb.name.clone(),
            similarity,
            file_a: fa.file.clone(),
            file_b: fb.file.clone(),
        }
    }

    /// Process all registered functions: build graphs, compute fingerprints.
    ///
    /// Similarity is [`SpectralFingerprint::size_aware_similarity`]. Pairs at or
    /// above `near_duplicate_threshold` are listed and clustered. `unique_count`
    /// is the number of groups left after joining pairs at or above
    /// `duplicate_threshold`. If any function fails to parse, nothing changes.
    pub fn process(&mut self) -> Result<BatchResult, BatchError> {
        if self.functions.is_empty() {
            return Err(BatchError::NoFunctions);
        }
        self.check_thresholds()?;
        self.fingerprints = self.fingerprint_from(0)?;

        let n = self.fingerprints.len();
        let mut duplicates = Vec::new();
        let mut near = Groups::new(n);
        let mut exact = Groups::new(n);
        for b in 1..n {
            for a in 0..b {
                let similarity = self.fingerprints[a].size_aware_similarity(&self.fingerprints[b]);
                if similarity >= self.near_duplicate_threshold {
                    duplicates.push(self.pair(a, b, similarity));
                    near.join(a, b);
                }
                if similarity >= self.duplicate_threshold {
                    exact.join(a, b);
                }
            }
        }

        Ok(BatchResult {
            total_functions: n,
            unique_count: exact.sizes().len(),
            duplicates,
            cluster_count: near.sizes().iter().filter(|&&size| size > 1).count(),
        })
    }

    /// Add functions and report the near-duplicate pairs that involve them (or
    /// any function registered but not yet processed). If any function fails to
    /// parse, nothing is added.
    pub fn update(
        &mut self,
        new_functions: Vec<FunctionEntry>,
    ) -> Result<Vec<DuplicatePair>, BatchError> {
        self.check_thresholds()?;
        let done = if self.fingerprints.len() <= self.functions.len() {
            self.fingerprints.len()
        } else {
            0
        };
        let mut fresh = self.fingerprint_from(done)?;
        for function in &new_functions {
            fresh.push(fingerprint(function)?);
        }
        self.functions.extend(new_functions);
        self.fingerprints.truncate(done);
        self.fingerprints.extend(fresh);

        let mut new_dupes = Vec::new();
        for b in done..self.fingerprints.len() {
            for a in 0..b {
                let similarity = self.fingerprints[a].size_aware_similarity(&self.fingerprints[b]);
                if similarity >= self.near_duplicate_threshold {
                    new_dupes.push(self.pair(a, b, similarity));
                }
            }
        }

        Ok(new_dupes)
    }

    /// Build an LSH index for fast approximate queries.
    pub fn build_lsh_index(&self) -> SpectralHash {
        SpectralHash::build_index(&self.fingerprints)
    }

    /// Query the LSH index for approximate nearest neighbors.
    pub fn query_approximate(
        &self,
        lsh: &SpectralHash,
        query: &SpectralFingerprint,
        exact_threshold: f64,
    ) -> Vec<SimilarityMatch> {
        let candidates = lsh.query(query);
        candidates
            .into_iter()
            .filter_map(|c| {
                let fp = self.fingerprints.get(c.index)?;
                let score = query.cosine_similarity(fp);
                if score >= exact_threshold {
                    Some(SimilarityMatch {
                        index: c.index,
                        score,
                        label: fp.label.clone(),
                    })
                } else {
                    None
                }
            })
            .collect()
    }
}

impl Default for BatchProcessor {
    fn default() -> Self {
        Self::new()
    }
}

fn fingerprint(function: &FunctionEntry) -> Result<SpectralFingerprint, BatchError> {
    let failed = |error: String| BatchError::ParseFailed {
        name: function.name.clone(),
        error,
    };
    let graph = CodeGraph::from_sexp(&function.sexp).map_err(|e| failed(e.to_string()))?;
    let mut fp = SpectralFingerprint::from_graph(&graph).map_err(|e| failed(e.to_string()))?;
    fp.label = Some(format!("{}:{}", function.file, function.name));
    Ok(fp)
}

/// Union-find over function indices.
struct Groups(Vec<usize>);

impl Groups {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    fn root(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a] = b;
    }

    /// The size of every group.
    fn sizes(&mut self) -> Vec<usize> {
        let mut sizes = vec![0usize; self.0.len()];
        for x in 0..self.0.len() {
            let root = self.root(x);
            sizes[root] += 1;
        }
        sizes.retain(|&size| size > 0);
        sizes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_processor() -> BatchProcessor {
        BatchProcessor::with_thresholds(0.98, 0.90)
    }

    #[test]
    fn test_empty_processor() {
        let mut bp = BatchProcessor::new();
        assert!(bp.process().is_err());
    }

    #[test]
    fn test_single_function() {
        let mut bp = make_processor();
        bp.register("foo", "test.rs", "(fn foo (return 1))");
        let result = bp.process().unwrap();
        assert_eq!(result.total_functions, 1);
        assert_eq!(result.duplicates.len(), 0);
    }

    #[test]
    fn test_identical_functions() {
        let mut bp = make_processor();
        bp.register("foo", "a.rs", "(fn foo (if (return 1) (return 2)))");
        bp.register("bar", "b.rs", "(fn bar (if (return 1) (return 2)))");
        let result = bp.process().unwrap();
        assert_eq!(result.total_functions, 2);
        assert!(!result.duplicates.is_empty());
    }

    #[test]
    fn test_different_functions() {
        let mut bp = make_processor();
        bp.register("foo", "a.rs", "(fn foo (return 1))");
        bp.register("bar", "b.rs", "(for (assign x))");
        let result = bp.process().unwrap();
        // These may or may not be duplicates depending on spectral similarity.
        assert_eq!(result.total_functions, 2);
    }

    #[test]
    fn test_incremental_update() {
        let mut bp = make_processor();
        bp.register("foo", "a.rs", "(fn foo (if (return 1) (return 2)))");
        let _ = bp.process().unwrap();

        let new_funcs = vec![FunctionEntry {
            name: "bar".into(),
            file: "b.rs".into(),
            sexp: "(fn bar (if (return 1) (return 2)))".into(),
        }];
        let dupes = bp.update(new_funcs).unwrap();
        // Should detect bar as duplicate of foo.
        assert!(!dupes.is_empty());
    }

    #[test]
    fn test_lsh_query() {
        let mut bp = make_processor();
        bp.register("foo", "a.rs", "(fn foo (if (return 1) (return 2)))");
        bp.register("bar", "b.rs", "(for (assign x))");
        bp.process().unwrap();

        let lsh = bp.build_lsh_index();
        // Query with foo's fingerprint.
        let query = bp.fingerprints[0].clone();
        let results = bp.query_approximate(&lsh, &query, 0.0);
        // Should get at least the exact match.
        assert!(!results.is_empty());
    }

    #[test]
    fn test_batch_result_report() {
        let mut bp = make_processor();
        bp.register("foo", "a.rs", "(fn foo (return 1))");
        bp.register("bar", "b.rs", "(fn bar (return 1))");
        let result = bp.process().unwrap();
        // Verify the result structure.
        assert_eq!(result.total_functions, 2);
        assert!(result.unique_count <= 2);
    }

    #[test]
    fn test_register_multiple() {
        let mut bp = make_processor();
        for i in 0..5 {
            bp.register(format!("func_{}", i), "test.rs", format!("(fn f{})", i));
        }
        let result = bp.process().unwrap();
        assert_eq!(result.total_functions, 5);
    }

    #[test]
    fn test_default_processor() {
        let bp = BatchProcessor::default();
        assert!(bp.functions.is_empty());
        assert_eq!(bp.duplicate_threshold, 0.98);
    }
}
