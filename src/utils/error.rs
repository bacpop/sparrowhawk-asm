//! Errors returned by the complete and component assembly APIs.

use crate::{graph_works::spelling::SpellError, preprocessing::PreprocessingError};
use std::{error::Error, fmt, io};

/// An invalid configuration, input failure, biological rejection, output failure, or internal error.
#[derive(Debug)]
#[non_exhaustive]
pub enum AssemblyError {
    /// Settings cannot be used together or exceed the supported representation.
    InvalidOptions(String),
    /// Opening, parsing, or storing an input record failed.
    Input(io::Error),
    /// A k could not produce a useful assembly step.
    Preprocessing(PreprocessingError),
    /// A collapsed walk could not be recovered as a sequence.
    Spelling(SpellError),
    /// The caller's graph-output callback failed.
    GraphOutput(io::Error),
    /// Writing or publishing assembly files failed.
    Output(io::Error),
    /// A non-I/O failure with the ladder rung and operation that produced it.
    Step {
        /// The failing k-mer size.
        k: usize,
        /// The operation in progress.
        operation: &'static str,
        /// The original failure.
        error: Box<AssemblyError>,
    },
    /// An internal panic stopped a native ladder. No later rung is attempted.
    Internal {
        /// The failing k-mer size.
        k: usize,
        /// The operation in progress.
        operation: &'static str,
        /// The panic's diagnostic, when available.
        message: String,
    },
}

impl fmt::Display for AssemblyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOptions(message) => f.write_str(message),
            Self::Input(error) => write!(f, "input: {error}"),
            Self::Preprocessing(error) => error.fmt(f),
            Self::Spelling(error) => error.fmt(f),
            Self::GraphOutput(error) => write!(f, "graph output: {error}"),
            Self::Output(error) => write!(f, "assembly output: {error}"),
            Self::Step {
                k,
                operation,
                error,
            } => write!(f, "k={k} during {operation}: {error}"),
            Self::Internal {
                k,
                operation,
                message,
            } => write!(f, "k={k} during {operation}: internal error: {message}"),
        }
    }
}

impl Error for AssemblyError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidOptions(_) => None,
            Self::Input(error) | Self::GraphOutput(error) | Self::Output(error) => Some(error),
            Self::Preprocessing(error) => Some(error),
            Self::Spelling(error) => Some(error),
            Self::Step { error, .. } => Some(error),
            Self::Internal { .. } => None,
        }
    }
}

impl AssemblyError {
    pub(crate) fn at_k(self, k: usize, operation: &'static str) -> Self {
        // Preserve the public I/O error variants and the underlying error's source/kind.
        let context = |error: io::Error| {
            io::Error::new(
                error.kind(),
                RungIoError {
                    k,
                    operation,
                    error,
                },
            )
        };
        match self {
            Self::Input(error) => Self::Input(context(error)),
            Self::GraphOutput(error) => Self::GraphOutput(context(error)),
            Self::Output(error) => Self::Output(context(error)),
            Self::Preprocessing(_) | Self::Internal { .. } | Self::Step { .. } => self,
            error => Self::Step {
                k,
                operation,
                error: Box::new(error),
            },
        }
    }
}

#[derive(Debug)]
struct RungIoError {
    k: usize,
    operation: &'static str,
    error: io::Error,
}
impl fmt::Display for RungIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "k={} during {}: {}", self.k, self.operation, self.error)
    }
}
impl Error for RungIoError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.error)
    }
}

impl From<io::Error> for AssemblyError {
    fn from(error: io::Error) -> Self {
        Self::Input(error)
    }
}
impl From<PreprocessingError> for AssemblyError {
    fn from(error: PreprocessingError) -> Self {
        Self::Preprocessing(error)
    }
}
impl From<SpellError> for AssemblyError {
    fn from(error: SpellError) -> Self {
        Self::Spelling(error)
    }
}
