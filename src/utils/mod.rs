//! Input/output, encoding, hashing, quality profiles, logging, and timing.

#[cfg(not(target_family = "wasm"))]
pub(crate) mod assembly_output;
pub mod bit_encoding;
pub(crate) mod clock;
pub(crate) mod error;
#[cfg(target_family = "wasm")]
pub(crate) mod fastx_wasm;
pub(crate) mod io_utils;
pub(crate) mod logging;
pub mod nthash;
pub(crate) mod qual_profile;
pub mod reads;
