// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::any::{self, Any, TypeId};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

pub trait Capability: 'static {
    type Object: Send + Sync + 'static;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    Missing {
        type_name: &'static str,
    },
    Ambiguous {
        type_name: &'static str,
        count: usize,
    },
    TypeMismatch {
        type_name: &'static str,
    },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { type_name } => {
                write!(f, "no implementation registered for {type_name}")
            }
            Self::Ambiguous { type_name, count } => {
                write!(
                    f,
                    "expected single implementation for {type_name}, found {count}"
                )
            }
            Self::TypeMismatch { type_name } => {
                write!(
                    f,
                    "registered implementation for {type_name} has unexpected type"
                )
            }
        }
    }
}

impl Error for RegistryError {}

#[derive(Debug, Default)]
pub struct LayerStore {
    entries: BTreeMap<TypeId, Vec<Box<dyn Any + Send + Sync>>>,
}

impl LayerStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<C: Capability>(&mut self, value: C::Object) {
        self.entries
            .entry(TypeId::of::<C>())
            .or_default()
            .push(Box::new(value));
    }

    pub fn all<C: Capability>(&self) -> Result<Vec<&C::Object>, RegistryError> {
        let Some(raw) = self.entries.get(&TypeId::of::<C>()) else {
            return Ok(Vec::new());
        };
        raw.iter()
            .map(|item| {
                item.downcast_ref::<C::Object>()
                    .ok_or(RegistryError::TypeMismatch {
                        type_name: any::type_name::<C>(),
                    })
            })
            .collect()
    }

    pub fn one<C: Capability>(&self) -> Result<&C::Object, RegistryError> {
        let items = self.all::<C>()?;
        match items.as_slice() {
            [] => Err(RegistryError::Missing {
                type_name: any::type_name::<C>(),
            }),
            [only] => Ok(*only),
            many => Err(RegistryError::Ambiguous {
                type_name: any::type_name::<C>(),
                count: many.len(),
            }),
        }
    }

    pub fn take_all<C: Capability>(&mut self) -> Result<Vec<C::Object>, RegistryError> {
        let Some(raw) = self.entries.remove(&TypeId::of::<C>()) else {
            return Ok(Vec::new());
        };
        raw.into_iter()
            .map(|item| {
                item.downcast::<C::Object>()
                    .map(|boxed| *boxed)
                    .map_err(|_| RegistryError::TypeMismatch {
                        type_name: any::type_name::<C>(),
                    })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::any::{self, TypeId};

    use crate::{Capability, LayerStore, RegistryError};

    trait Provider: Send + Sync {
        fn label(&self) -> &'static str;
    }

    struct Alpha;

    impl Provider for Alpha {
        fn label(&self) -> &'static str {
            "alpha"
        }
    }

    struct Beta;

    impl Provider for Beta {
        fn label(&self) -> &'static str {
            "beta"
        }
    }

    struct ProviderSlot;

    impl Capability for ProviderSlot {
        type Object = Box<dyn Provider>;
    }

    struct CountSlot;

    impl Capability for CountSlot {
        type Object = u32;
    }

    struct LabelSlot;

    impl Capability for LabelSlot {
        type Object = String;
    }

    #[test]
    fn preserves_deterministic_insertion_order_for_all_and_take_all() {
        let mut store = LayerStore::new();
        store.register::<ProviderSlot>(Box::new(Alpha));
        store.register::<ProviderSlot>(Box::new(Beta));
        store.register::<CountSlot>(10);
        store.register::<CountSlot>(20);
        store.register::<CountSlot>(30);

        let providers = match store.all::<ProviderSlot>() {
            Ok(providers) => providers,
            Err(err) => panic!("unexpected error from all::<ProviderSlot>: {err}"),
        };
        assert_eq!(providers.len(), 2);
        let labels: Vec<&'static str> = providers.into_iter().map(|item| item.label()).collect();
        assert_eq!(labels, vec!["alpha", "beta"]);

        let number_refs = match store.all::<CountSlot>() {
            Ok(number_refs) => number_refs,
            Err(err) => panic!("unexpected error from all::<CountSlot>: {err}"),
        };
        assert_eq!(number_refs.len(), 3);
        let numbers: Vec<u32> = number_refs.into_iter().copied().collect();
        assert_eq!(numbers, vec![10, 20, 30]);

        let taken = match store.take_all::<ProviderSlot>() {
            Ok(taken) => taken,
            Err(err) => panic!("unexpected error from take_all::<ProviderSlot>: {err}"),
        };
        let taken_labels: Vec<&'static str> = taken.into_iter().map(|item| item.label()).collect();
        assert_eq!(taken_labels, vec!["alpha", "beta"]);
        assert_eq!(store.all::<ProviderSlot>().map(|v| v.len()), Ok(0));

        let empty_vec = match store.take_all::<ProviderSlot>() {
            Ok(empty_vec) => empty_vec,
            Err(err) => panic!("unexpected error from empty take_all::<ProviderSlot>: {err}"),
        };
        assert_eq!(empty_vec.len(), 0);
        assert_eq!(store.all::<CountSlot>().map(|v| v.len()), Ok(3));
    }

    #[test]
    fn one_returns_missing_single_and_ambiguous() {
        let mut store = LayerStore::new();
        assert_eq!(
            store.one::<LabelSlot>(),
            Err(RegistryError::Missing {
                type_name: any::type_name::<LabelSlot>(),
            })
        );

        store.register::<LabelSlot>(String::from("only"));
        assert_eq!(store.one::<LabelSlot>().map(String::as_str), Ok("only"));

        store.register::<LabelSlot>(String::from("second"));
        assert_eq!(
            store.one::<LabelSlot>(),
            Err(RegistryError::Ambiguous {
                type_name: any::type_name::<LabelSlot>(),
                count: 2,
            })
        );
    }

    #[test]
    fn reports_type_mismatch_instead_of_dropping_or_reporting_missing() {
        let mut store = LayerStore::new();
        store
            .entries
            .entry(TypeId::of::<CountSlot>())
            .or_default()
            .push(Box::new(String::from("wrong-type")));

        let expected_err = RegistryError::TypeMismatch {
            type_name: any::type_name::<CountSlot>(),
        };
        assert_eq!(store.all::<CountSlot>(), Err(expected_err.clone()));
        assert_eq!(store.one::<CountSlot>(), Err(expected_err.clone()));

        store
            .entries
            .entry(TypeId::of::<CountSlot>())
            .or_default()
            .push(Box::new(String::from("wrong-type-again")));
        assert_eq!(store.take_all::<CountSlot>(), Err(expected_err));
    }

    #[test]
    fn error_display_describes_all_variants() {
        let missing = RegistryError::Missing { type_name: "Foo" };
        assert!(missing.to_string().contains("Foo"));

        let ambiguous = RegistryError::Ambiguous {
            type_name: "Bar",
            count: 3,
        };
        let rendered = ambiguous.to_string();
        assert!(rendered.contains("Bar"));
        assert!(rendered.contains('3'));

        let mismatch = RegistryError::TypeMismatch { type_name: "Baz" };
        let rendered_mismatch = mismatch.to_string();
        assert!(rendered_mismatch.contains("Baz"));
        assert!(rendered_mismatch.contains("unexpected type"));
    }
}
