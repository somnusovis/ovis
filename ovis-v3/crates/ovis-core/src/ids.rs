macro_rules! id_newtype {
    ($(#[$meta:meta])* $name:ident, $inner:ty) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub $inner);

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}#{}", stringify!($name), self.0)
            }
        }

        impl $name {
            pub fn to_json_value(self) -> crate::json::Value {
                crate::json::Value::Int(self.0 as i64)
            }

            pub fn from_json_value(
                value: &crate::json::Value,
            ) -> crate::Result<Self> {
                let raw = value.as_u64().ok_or_else(|| {
                    crate::OvisError::Storage(concat!(stringify!($name), " expects u64").into())
                })?;
                Ok($name(raw as $inner))
            }
        }
    };
}

id_newtype!(
    /// Stable identity of one electronic organism inside a v3 world.
    OrganismId,
    u32
);
id_newtype!(
    /// Index into the world-provided legal action list for one tick.
    ActionId,
    u16
);
id_newtype!(
    /// Monotonic id of a prediction; unique within one organism runtime.
    PredictionId,
    u64
);
id_newtype!(
    /// Sequence number of an event in the append-only evidence ledger.
    EventSeq,
    u64
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_roundtrip_through_json() {
        let id = PredictionId(17);
        let value = id.to_json_value();
        assert_eq!(PredictionId::from_json_value(&value).unwrap(), id);
    }

    #[test]
    fn display_is_stable() {
        let text = format!("{}", OrganismId(3));
        assert_eq!(text, "OrganismId#3");
    }
}
