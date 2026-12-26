//! Convert AST-like structures into adjacency matrices.
//!
//! A [`CodeGraph`] represents a simplified AST as an undirected adjacency matrix.
//! Each AST node becomes a [`CodeNode`] with a type label, optional text label,
//! and depth in the tree. Edges connect parent-child relationships.

use serde::{Deserialize, Serialize};

/// The most nodes a graph may have. The adjacency matrix is dense, so memory
/// grows with the square of this and fingerprinting time with the cube.
pub const MAX_NODES: usize = 2048;

/// A single node in a code graph, representing an AST node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeNode {
    /// The node type (e.g., "function", "if", "return", "literal").
    pub node_type: String,
    /// An optional label (e.g., variable name, function name).
    pub label: Option<String>,
    /// Depth in the AST (0 = root).
    pub depth: usize,
}

impl CodeNode {
    /// Create a new `CodeNode`.
    pub fn new(node_type: impl Into<String>, label: Option<String>, depth: usize) -> Self {
        Self {
            node_type: node_type.into(),
            label,
            depth,
        }
    }
}

/// A code graph: an adjacency matrix plus metadata for each node.
///
/// The adjacency matrix is stored as a flat `Vec<f64>` in row-major order.
/// For an undirected graph, `matrix[i * n + j] == matrix[j * n + i]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(try_from = "Saved")]
pub struct CodeGraph {
    /// Number of nodes.
    pub node_count: usize,
    /// Flat adjacency matrix (row-major), size `node_count * node_count`.
    pub adjacency: Vec<f64>,
    /// Metadata for each node.
    pub nodes: Vec<CodeNode>,
}

/// The serialized form, checked before it becomes a graph.
#[derive(Deserialize)]
struct Saved {
    node_count: usize,
    adjacency: Vec<f64>,
    nodes: Vec<CodeNode>,
}

impl TryFrom<Saved> for CodeGraph {
    type Error = GraphError;

    fn try_from(saved: Saved) -> Result<Self, GraphError> {
        let graph = Self {
            node_count: saved.node_count,
            adjacency: saved.adjacency,
            nodes: saved.nodes,
        };
        if !graph.is_valid() {
            return Err(GraphError::Inconsistent);
        }
        Ok(graph)
    }
}

/// Errors for graph operations.
#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error("node index {index} out of bounds (node_count={node_count})")]
    IndexOutOfBounds { index: usize, node_count: usize },
    #[error("empty graph has no nodes")]
    EmptyGraph,
    #[error("invalid edge: {message}")]
    InvalidEdge { message: String },
    #[error("graph would have more than {MAX_NODES} nodes")]
    TooLarge,
    #[error("graph data is inconsistent, not symmetric or has unusable weights")]
    Inconsistent,
    #[error("cannot parse s-expression: {message}")]
    Parse { message: String },
}

impl CodeGraph {
    /// Create a new empty graph.
    pub fn new() -> Self {
        Self {
            node_count: 0,
            adjacency: Vec::new(),
            nodes: Vec::new(),
        }
    }

    /// Create a graph with `n` placeholder nodes and a zero adjacency matrix.
    pub fn with_capacity(n: usize) -> Result<Self, GraphError> {
        if n > MAX_NODES {
            return Err(GraphError::TooLarge);
        }
        Ok(Self {
            node_count: n,
            adjacency: vec![0.0; n * n],
            nodes: (0..n)
                .map(|_| CodeNode::new("placeholder", None, 0))
                .collect(),
        })
    }

    /// Whether the three fields agree with each other and describe a symmetric
    /// matrix of usable weights within [`MAX_NODES`].
    pub fn is_valid(&self) -> bool {
        let n = self.node_count;
        n <= MAX_NODES
            && self.nodes.len() == n
            && self.adjacency.len() == n * n
            && (0..n).all(|i| {
                (0..=i).all(|j| {
                    let w = self.adjacency[i * n + j];
                    w.abs() <= 1e100 && w == self.adjacency[j * n + i]
                })
            })
    }

    /// Add a node and return its index.
    pub fn add_node(&mut self, node: CodeNode) -> Result<usize, GraphError> {
        let old = self.node_count;
        if old >= MAX_NODES {
            return Err(GraphError::TooLarge);
        }
        if self.adjacency.len() != old * old || self.nodes.len() != old {
            return Err(GraphError::Inconsistent);
        }
        // Extend the adjacency matrix by one row and one column.
        let n = old + 1;
        let mut grown = vec![0.0; n * n];
        for r in 0..old {
            grown[r * n..r * n + old].copy_from_slice(&self.adjacency[r * old..(r + 1) * old]);
        }
        self.node_count = n;
        self.nodes.push(node);
        self.adjacency = grown;
        Ok(old)
    }

    /// Add an undirected edge between `a` and `b`.
    pub fn add_edge(&mut self, a: usize, b: usize) -> Result<(), GraphError> {
        if a >= self.node_count || b >= self.node_count {
            return Err(GraphError::IndexOutOfBounds {
                index: a.max(b),
                node_count: self.node_count,
            });
        }
        if !self.has_full_matrix() {
            return Err(GraphError::Inconsistent);
        }
        self.adjacency[a * self.node_count + b] = 1.0;
        self.adjacency[b * self.node_count + a] = 1.0;
        Ok(())
    }

    /// Get the adjacency value at (row, col).
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.node_count || col >= self.node_count {
            None
        } else {
            let at = row.checked_mul(self.node_count)?.checked_add(col)?;
            self.adjacency.get(at).copied()
        }
    }

    fn has_full_matrix(&self) -> bool {
        self.node_count.checked_mul(self.node_count) == Some(self.adjacency.len())
    }

    /// Degree of node `i` (sum of row i in the adjacency matrix); 0 for a node
    /// that does not exist.
    pub fn degree(&self, i: usize) -> f64 {
        if i >= self.node_count || !self.has_full_matrix() {
            return 0.0;
        }
        (0..self.node_count)
            .map(|j| self.adjacency[i * self.node_count + j])
            .sum()
    }

    /// Compute the degree matrix as a flat vector (diagonal only). Empty if the
    /// fields of the graph disagree.
    pub fn degree_matrix(&self) -> Vec<f64> {
        if !self.has_full_matrix() {
            return Vec::new();
        }
        (0..self.node_count).map(|i| self.degree(i)).collect()
    }

    /// Compute the Laplacian matrix: L = D - A. Empty if the fields of the
    /// graph disagree.
    pub fn laplacian(&self) -> Vec<f64> {
        if !self.has_full_matrix() {
            return Vec::new();
        }
        let n = self.node_count;
        let degrees = self.degree_matrix();
        let mut lap = vec![0.0; n * n];
        for i in 0..n {
            lap[i * n + i] = degrees[i];
            for j in 0..n {
                lap[i * n + j] -= self.adjacency[i * n + j];
            }
        }
        lap
    }

    /// Build a `CodeGraph` from a tree represented as a flat list of nodes
    /// where `parent[i]` is `None` for the root or `Some(parent_index)`.
    pub fn from_tree(nodes: Vec<CodeNode>, parents: &[Option<usize>]) -> Result<Self, GraphError> {
        if nodes.is_empty() {
            return Err(GraphError::EmptyGraph);
        }
        if nodes.len() != parents.len() {
            return Err(GraphError::InvalidEdge {
                message: format!(
                    "nodes len ({}) != parents len ({})",
                    nodes.len(),
                    parents.len()
                ),
            });
        }
        let n = nodes.len();
        if n > MAX_NODES {
            return Err(GraphError::TooLarge);
        }
        let mut graph = Self {
            node_count: n,
            adjacency: vec![0.0; n * n],
            nodes,
        };
        for (child, maybe_parent) in parents.iter().enumerate() {
            if let Some(parent) = maybe_parent {
                if *parent >= n {
                    return Err(GraphError::IndexOutOfBounds {
                        index: *parent,
                        node_count: n,
                    });
                }
                graph.add_edge(child, *parent)?;
            }
        }
        Ok(graph)
    }

    /// Build a `CodeGraph` from a simplified S-expression AST string.
    ///
    /// The input is one expression, such as
    /// `(fn foo (if (return 1) (return 2)))`. The first atom after each `(` is a
    /// node; the other atoms and lists inside it are its children. A quoted
    /// string is one atom and may contain spaces and parentheses. Unbalanced
    /// parentheses, an empty list or trailing input are errors.
    pub fn from_sexp(sexp: &str) -> Result<Self, GraphError> {
        fn bad(message: &str) -> GraphError {
            GraphError::Parse {
                message: message.into(),
            }
        }

        let mut nodes: Vec<CodeNode> = Vec::new();
        let mut parents: Vec<Option<usize>> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        let mut needs_head = false;
        let mut chars = sexp.chars().peekable();

        while let Some(c) = chars.next() {
            if c.is_whitespace() {
                continue;
            }
            if open.is_empty() && !needs_head && !nodes.is_empty() {
                return Err(bad("input continues after the expression"));
            }
            match c {
                '(' => {
                    if needs_head {
                        return Err(bad("a list must start with an atom"));
                    }
                    needs_head = true;
                }
                ')' => {
                    if needs_head {
                        return Err(bad("empty list"));
                    }
                    if open.pop().is_none() {
                        return Err(bad("unmatched ')'"));
                    }
                }
                _ => {
                    let mut atom = String::from(c);
                    let label = if c == '"' {
                        let mut text = String::new();
                        loop {
                            let next = chars.next().ok_or_else(|| bad("unterminated string"))?;
                            atom.push(next);
                            match next {
                                '"' => break,
                                '\\' => {
                                    let escaped =
                                        chars.next().ok_or_else(|| bad("unterminated string"))?;
                                    atom.push(escaped);
                                    text.push(escaped);
                                }
                                other => text.push(other),
                            }
                        }
                        Some(text)
                    } else {
                        while let Some(&next) = chars.peek() {
                            if next.is_whitespace() || next == '(' || next == ')' {
                                break;
                            }
                            atom.push(next);
                            chars.next();
                        }
                        None
                    };
                    if nodes.len() == MAX_NODES {
                        return Err(GraphError::TooLarge);
                    }
                    let index = nodes.len();
                    parents.push(open.last().copied());
                    nodes.push(CodeNode::new(atom, label, open.len()));
                    if needs_head {
                        open.push(index);
                        needs_head = false;
                    }
                }
            }
        }

        if needs_head || !open.is_empty() {
            return Err(bad("unmatched '('"));
        }
        if nodes.is_empty() {
            return Err(GraphError::EmptyGraph);
        }

        Self::from_tree(nodes, &parents)
    }
}

impl Default for CodeGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_graph() {
        let g = CodeGraph::new();
        assert_eq!(g.node_count, 0);
    }

    #[test]
    fn test_add_nodes() {
        let mut g = CodeGraph::new();
        let a = g
            .add_node(CodeNode::new("fn", Some("main".into()), 0))
            .unwrap();
        let b = g.add_node(CodeNode::new("return", None, 1)).unwrap();
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert_eq!(g.node_count, 2);
    }

    #[test]
    fn test_add_edge() {
        let mut g = CodeGraph::new();
        let a = g.add_node(CodeNode::new("fn", None, 0)).unwrap();
        let b = g.add_node(CodeNode::new("block", None, 1)).unwrap();
        g.add_edge(a, b).unwrap();
        assert_eq!(g.get(a, b), Some(1.0));
        assert_eq!(g.get(b, a), Some(1.0)); // undirected
        assert_eq!(g.get(a, a), Some(0.0)); // no self-loop
    }

    #[test]
    fn test_edge_out_of_bounds() {
        let mut g = CodeGraph::with_capacity(2).unwrap();
        assert!(g.add_edge(0, 5).is_err());
    }

    #[test]
    fn test_degree() {
        let mut g = CodeGraph::new();
        let a = g.add_node(CodeNode::new("a", None, 0)).unwrap();
        let b = g.add_node(CodeNode::new("b", None, 0)).unwrap();
        let c = g.add_node(CodeNode::new("c", None, 0)).unwrap();
        g.add_edge(a, b).unwrap();
        g.add_edge(a, c).unwrap();
        assert_eq!(g.degree(a), 2.0);
        assert_eq!(g.degree(b), 1.0);
    }

    #[test]
    fn test_laplacian() {
        let mut g = CodeGraph::new();
        let a = g.add_node(CodeNode::new("a", None, 0)).unwrap();
        let b = g.add_node(CodeNode::new("b", None, 0)).unwrap();
        g.add_edge(a, b).unwrap();
        let lap = g.laplacian();
        // L = [[1, -1], [-1, 1]]
        assert_eq!(lap[0], 1.0);
        assert_eq!(lap[1], -1.0);
        assert_eq!(lap[2], -1.0);
        assert_eq!(lap[3], 1.0);
    }

    #[test]
    fn test_from_tree() {
        let nodes = vec![
            CodeNode::new("fn", Some("foo".into()), 0),
            CodeNode::new("return", None, 1),
            CodeNode::new("if", None, 1),
        ];
        let parents = vec![None, Some(0), Some(0)];
        let g = CodeGraph::from_tree(nodes, &parents).unwrap();
        assert_eq!(g.node_count, 3);
        assert_eq!(g.get(0, 1), Some(1.0));
        assert_eq!(g.get(0, 2), Some(1.0));
        assert_eq!(g.get(1, 2), Some(0.0)); // siblings not connected
    }

    #[test]
    fn test_from_tree_empty() {
        let result = CodeGraph::from_tree(vec![], &[]);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_tree_mismatched_lengths() {
        let nodes = vec![CodeNode::new("a", None, 0)];
        let parents: Vec<Option<usize>> = vec![];
        let result = CodeGraph::from_tree(nodes, &parents);
        assert!(result.is_err());
    }

    #[test]
    fn test_with_capacity() {
        let g = CodeGraph::with_capacity(5).unwrap();
        assert_eq!(g.node_count, 5);
        assert_eq!(g.adjacency.len(), 25);
        assert!(g.adjacency.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_default() {
        let g = CodeGraph::default();
        assert_eq!(g.node_count, 0);
    }
}
