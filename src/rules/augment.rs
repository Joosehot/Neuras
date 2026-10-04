//! Augmentation: train on each image as it is, or shifted by a few pixels
//! each time it is seen (a new shift every epoch, from the seed). A digit
//! is the same digit a little to the left; the network learns that instead
//! of where the pixels happen to be. Free when the network runs.

use super::{Chosen, Rule};
use crate::model::Spec;

pub struct Augment;

impl Rule for Augment {
    fn name(&self) -> &'static str {
        "augment"
    }
    fn applies(&self, spec: &Spec, _: &Chosen) -> bool {
        // a board shifted is another board: no shifting when the answer is per node
        !spec.per_node
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "shift" => "training images shifted by a few pixels, a new shift each epoch".into(),
            _ => "training images as they are".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_a_shift_does() {
        assert!(Augment.meaning("shift", &Chosen::new()).contains("shifted"));
        assert!(Augment.meaning("none", &Chosen::new()).contains("as they are"));
    }
}
