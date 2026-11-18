use std::fmt;

#[derive(Debug)]
pub enum OvisError {
    Config(String),
    Identity(String),
    Storage(String),
    Protocol(String),
    WorldReject(String),
    Io(std::io::Error),
}

impl fmt::Display for OvisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OvisError::Config(message) => write!(f, "invalid configuration: {message}"),
            OvisError::Identity(message) => write!(f, "identity mismatch: {message}"),
            OvisError::Storage(message) => write!(f, "storage failure: {message}"),
            OvisError::Protocol(message) => write!(f, "runtime protocol violation: {message}"),
            OvisError::WorldReject(message) => write!(f, "world rejected the action: {message}"),
            OvisError::Io(error) => write!(f, "io failure: {error}"),
        }
    }
}

impl std::error::Error for OvisError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OvisError::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for OvisError {
    fn from(error: std::io::Error) -> Self {
        OvisError::Io(error)
    }
}
