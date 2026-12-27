use spectral_fingerprint::*;

fn fingerprint(sexp: &str) -> SpectralFingerprint {
    SpectralFingerprint::from_graph(&CodeGraph::from_sexp(sexp).unwrap()).unwrap()
}

#[test]
fn a_tree_has_its_real_eigenvalues() {
    // A path of four nodes: +-1.618.. and +-0.618.., norm sqrt(6).
    let fp = fingerprint("(a (b (c d)))");
    let golden = (1.0 + 5f64.sqrt()) / 2.0;
    let expected = [golden, -golden, golden - 1.0, 1.0 - golden];
    for (value, want) in fp.eigenvalues.iter().zip(expected) {
        assert!((value - want / 6f64.sqrt()).abs() < 1e-9, "{value} {want}");
    }
}

#[test]
fn ten_identical_functions_are_one_unique_function() {
    let mut batch = BatchProcessor::new();
    for i in 0..10 {
        batch.register(format!("f{i}"), "a.rs", "(fn x (if (return 1) (return 2)))");
    }
    assert_eq!(batch.process().unwrap().unique_count, 1);
    // Stars point the same way whatever their size; size still counts.
    batch.register("small", "b.rs", "(f a)");
    batch.register("large", "b.rs", "(f a b c d e f g)");
    assert_eq!(batch.process().unwrap().unique_count, 3);
}

#[test]
fn a_failed_update_adds_nothing() {
    let mut batch = BatchProcessor::new();
    batch.register("a", "a.rs", "(fn a)");
    batch.process().unwrap();
    let entry = |name: &str, sexp: &str| FunctionEntry {
        name: name.into(),
        file: "b.rs".into(),
        sexp: sexp.into(),
    };
    assert!(batch
        .update(vec![entry("b", "(fn b)"), entry("c", "")])
        .is_err());
    assert_eq!(batch.functions.len(), 1);
    assert_eq!(batch.fingerprints.len(), 1);
}

#[test]
fn a_single_cluster_is_centred_on_the_mean() {
    let mut index = SimilarityIndex::new();
    index.add(fingerprint("(a (b (c d)))"));
    index.add(fingerprint("(a b)"));
    let cluster = index.cluster(1, 10).unwrap().remove(0);
    let mean = (index.get(0).unwrap().eigenvalues[0] + index.get(1).unwrap().eigenvalues[0]) / 2.0;
    assert!((cluster.centroid[0] - mean).abs() < 1e-12);
}

#[test]
fn text_that_is_not_one_expression_is_refused() {
    for bad in ["(a", "a)", "(a) (b)", "()", "((a) b)", "(a \"b)"] {
        assert!(CodeGraph::from_sexp(bad).is_err(), "{bad}");
    }
    // A head glued to a parenthesis is still two nodes.
    assert_eq!(CodeGraph::from_sexp("(a(b))").unwrap().node_count, 2);
}

#[test]
fn tiny_edge_weights_are_not_turned_into_large_eigenvalues() {
    let mut g = CodeGraph::with_capacity(4).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            g.adjacency[i * 4 + j] = if i == j { 0.0 } else { 1e-200 };
        }
    }
    let f = SpectralFingerprint::from_graph(&g).unwrap();
    assert_eq!(f.scale, 0.0, "{f:?}");
}
