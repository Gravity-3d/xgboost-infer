//! Internal tree representation and evaluation.
//!
//! Nodes are stored as parallel arrays exactly as in the XGBoost JSON
//! dump, with thresholds and leaf values already quantized to `f32`
//! precision (the precision libxgboost uses internally).

/// A single regression/classification tree stored as parallel node arrays.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    /// Left child index per node; `-1` marks no child.
    left_children: Vec<i32>,
    /// Right child index per node; `-1` marks no child.
    right_children: Vec<i32>,
    /// Missing-value routing: `true` sends NaN to the left child.
    default_left: Vec<bool>,
    /// Feature index tested at each node (ignored for leaves).
    split_indices: Vec<usize>,
    /// Threshold at internal nodes, leaf value at leaves (quantized to `f32`).
    split_conditions: Vec<f64>,
    /// Class index this tree contributes to (`tree_info` entry).
    class_id: usize,
}

impl Tree {
    /// Build a tree from raw parallel arrays.
    ///
    /// The caller is responsible for having validated the arrays (equal
    /// lengths, in-range indices, acyclic structure).
    pub(crate) fn new(
        left_children: Vec<i32>,
        right_children: Vec<i32>,
        default_left: Vec<bool>,
        split_indices: Vec<usize>,
        split_conditions: Vec<f64>,
        class_id: usize,
    ) -> Self {
        Tree {
            left_children,
            right_children,
            default_left,
            split_indices,
            split_conditions,
            class_id,
        }
    }

    /// Class index this tree contributes to.
    pub(crate) fn class_id(&self) -> usize {
        self.class_id
    }

    /// Evaluate the tree on a row whose features are already quantized to
    /// `f32` precision.
    ///
    /// Walk starts at node 0. At an internal node the tested feature value
    /// is compared against the quantized threshold: NaN follows
    /// `default_left`, otherwise the split goes left only on a *strict*
    /// less-than (equality goes right).
    pub(crate) fn predict(&self, row: &[f64]) -> f64 {
        let mut node = 0usize;
        loop {
            let left = self.left_children[node];
            let right = self.right_children[node];
            if left == -1 && right == -1 {
                return self.split_conditions[node];
            }
            let value = row[self.split_indices[node]];
            let go_left = if value.is_nan() {
                self.default_left[node]
            } else {
                value < self.split_conditions[node]
            };
            node = if go_left {
                left as usize
            } else {
                right as usize
            };
        }
    }
}
