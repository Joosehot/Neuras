//! The learning-rate schedule: constant, or a cosine that starts higher
//! and eases down to zero by the last step, so training ends in small
//! careful steps instead of bouncing around the best weights.

use super::{Chosen, Rule};
use crate::model::Spec;

pub struct Schedule;

impl Rule for Schedule {
    fn name(&self) -> &'static str {
        "schedule"
    }
    fn applies(&self, _: &Spec, _: &Chosen) -> bool {
        true
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "cosine" => "learning rate on a cosine, from a higher peak down to zero".into(),
            _ => "a constant learning rate".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_a_cosine_does() {
        assert!(Schedule.meaning("cosine", &Chosen::new()).contains("cosine"));
    }
}
