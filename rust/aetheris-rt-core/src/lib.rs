//! Pure `#![no_std]` real-time safety core for Aetheris with zero external dependencies.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod formal_proofs;
pub mod iso15066;
pub mod math;
pub mod micro_os;
pub mod perception_3d;
pub mod rt_cbf;
pub mod security_tcb;
pub mod seqlock;
