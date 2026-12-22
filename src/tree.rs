//! Internal tree representation and evaluation.
//!
//! Nodes are stored in a packed array-of-structures representation, with
//! thresholds and leaf values already quantized to `f32` precision (the
//! precision libxgboost uses internally). Categorical split metadata is kept
//! in a side table so the hot node array remains compact.

/// A packed tree node. The explicit C layout keeps the node at one cache-line
///-sized footprint on the supported targets (24 bytes with the fields below).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct PackedNode {
    /// Threshold at numerical internal nodes, leaf value at leaves
    /// (quantized to `f32`).
    condition: f64,
    /// Left child index; `-1` marks no child.
    left_child: i32,
    /// Right child index; `-1` marks no child.
    right_child: i32,
    /// Feature index tested at each internal node (ignored for leaves).
    split_index: u32,
    /// Bit 0: categorical split; bit 1: default-left missing routing.
    flags: u8,
}

const CATEGORICAL_FLAG: u8 = 1;
const DEFAULT_LEFT_FLAG: u8 = 2;

impl PackedNode {
    fn is_categorical(&self) -> bool {
        self.flags & CATEGORICAL_FLAG != 0
    }

    fn default_left(&self) -> bool {
        self.flags & DEFAULT_LEFT_FLAG != 0
    }
}

/// A single regression/classification tree stored as packed nodes.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    nodes: Vec<PackedNode>,
    /// Per-node category code list for categorical splits; `None` for
    /// numerical nodes. This is deliberately outside the packed array.
    categories: Vec<Option<Vec<i64>>>,
    /// On 64-bit targets, feature indices that do not fit in the packed u32
    /// are retained here. Normal XGBoost models take the packed fast path.
    wide_split_indices: Option<Vec<usize>>,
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
        let num_nodes = left_children.len();
        debug_assert_eq!(right_children.len(), num_nodes);
        debug_assert_eq!(default_left.len(), num_nodes);
        debug_assert_eq!(split_types.len(), num_nodes);
        debug_assert_eq!(split_indices.len(), num_nodes);
        debug_assert_eq!(split_conditions.len(), num_nodes);
        debug_assert_eq!(categories.len(), num_nodes);

        // Usually every feature index fits in u32. If a 64-bit model uses a
        // wider index, retain the original usize values and select the wide
        // path once per prediction rather than truncating them.
        let has_wide_indices = split_indices.iter().any(|&index| index > u32::MAX as usize);
        let mut nodes = Vec::with_capacity(num_nodes);
        for i in 0..num_nodes {
            let flags = (if split_types[i] != 0 {
                CATEGORICAL_FLAG
            } else {
                0
            }) | (if default_left[i] {
                DEFAULT_LEFT_FLAG
            } else {
                0
            });
            nodes.push(PackedNode {
                condition: split_conditions[i],
                left_child: left_children[i],
                right_child: right_children[i],
                split_index: if has_wide_indices {
                    0
                } else {
                    split_indices[i] as u32
                },
                flags,
            });
        }
        let wide_split_indices = if has_wide_indices {
            Some(split_indices)
        } else {
            None
        };

        Tree {
            nodes,
            categories,
            wide_split_indices,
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
        if let Some(wide) = &self.wide_split_indices {
            self.predict_with(row, |node, _| {
                // SAFETY: `wide_split_indices` has one entry per node, just
                // like `nodes`; parse_tree validates the source array lengths.
                unsafe { *wide.get_unchecked(node) }
            })
        } else {
            self.predict_with(row, |_, packed| packed.split_index as usize)
        }
    }

    fn predict_with<F>(&self, row: &[f64], feature_index: F) -> f64
    where
        F: Fn(usize, &PackedNode) -> usize,
    {
        let mut node = 0usize;
        loop {
            // SAFETY: `node` starts at the valid root. parse_tree rejects
            // empty trees, out-of-range children, cycles, and shared children,
            // so every child visited here is an existing node and the walk
            // terminates.
            let packed = unsafe { self.nodes.get_unchecked(node) };
            let left = packed.left_child;
            let right = packed.right_child;
            if left == -1 && right == -1 {
                return packed.condition;
            }

            let feature = feature_index(node, packed);
            // SAFETY: prediction validates row.len() == model.num_features,
            // and parse_tree validates every split index < num_features. The
            // wide-index path uses the original validated usize values.
            let value = unsafe { row.get_unchecked(feature) };
            let go_left = if value.is_nan() {
                packed.default_left()
            } else if packed.is_categorical() {
                let code = *value as i64;
                // SAFETY: parse_tree constructs one category entry per node;
                // categorical nodes are required to have a category list.
                let categories = unsafe { self.categories.get_unchecked(node) };
                let in_list = categories
                    .as_ref()
                    .is_some_and(|codes| codes.contains(&code));
                !in_list
            } else {
                *value < packed.condition
            };
            node = if go_left {
                left as usize
            } else {
                right as usize
            };
        }
    }
}
