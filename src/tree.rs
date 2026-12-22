//! Internal tree representation and evaluation.
//!
//! Nodes are stored as parallel arrays exactly as in the XGBoost JSON
//! dump, with thresholds and leaf values already quantized to `f32`
//! precision (the precision libxgboost uses internally). Categorical split
//! metadata is stored per node as optional category-code lists.

/// A single regression/classification tree stored as parallel node arrays.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    /// Left child index per node; `-1` marks no child.
    left_children: Vec<i32>,
    /// Right child index per node; `-1` marks no child.
    right_children: Vec<i32>,
    /// Missing-value routing: `true` sends NaN to the left child.
    default_left: Vec<bool>,
    /// Split kind per node: `0` = numerical threshold, `1` = categorical.
    split_types: Vec<u8>,
    /// Feature index tested at each node (ignored for leaves).
    split_indices: Vec<usize>,
    /// Threshold at numerical internal nodes, leaf value at leaves
    /// (quantized to `f32`).
    split_conditions: Vec<f64>,
    /// Per-node category code list for categorical splits; `None` for
    /// numerical nodes.
    categories: Vec<Option<Vec<i64>>>,
    /// Class index this tree contributes to (`tree_info` entry).
    class_id: usize,
}

impl Tree {
    /// Build a tree from raw parallel arrays.
    ///
    /// The caller is responsible for having validated the arrays (equal
    /// lengths, in-range indices, acyclic structure, category metadata).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        left_children: Vec<i32>,
        right_children: Vec<i32>,
        default_left: Vec<bool>,
        split_types: Vec<u8>,
        split_indices: Vec<usize>,
        split_conditions: Vec<f64>,
        categories: Vec<Option<Vec<i64>>>,
        class_id: usize,
    ) -> Self {
        Tree {
            left_children,
            right_children,
            default_left,
            split_types,
            split_indices,
            split_conditions,
            categories,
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
    /// Walk starts at node 0. At a numerical internal node the tested feature
    /// value is compared against the quantized threshold: NaN follows
    /// `default_left`, otherwise the split goes left only on a *strict*
    /// less-than (equality goes right).
    ///
    /// At a categorical internal node the feature is converted to a category
    /// code (truncated toward zero, saturating, matching Python `int()`):
    /// NaN follows `default_left`, a code present in the node's category list
    /// goes right, and an unseen code goes left.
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
            } else if self.split_types[node] != 0 {
                let code = value as i64;
                let in_list = self.categories[node]
                    .as_ref()
                    .is_some_and(|codes| codes.contains(&code));
                !in_list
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
