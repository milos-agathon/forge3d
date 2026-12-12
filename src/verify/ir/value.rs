use crate::verify::domain::Interval;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Value {
    Float(Interval),
    Int {
        lo: i64,
        hi: i64,
    },
    Bool {
        can_false: bool,
        can_true: bool,
    },
    Composite(Vec<Value>),
    Array {
        element: Box<Value>,
        length: Option<u64>,
    },
    Image {
        name: String,
        sample: Box<Value>,
        dimensions: Vec<(u64, u64)>,
    },
    Sampler,
    Pointer(Place),
    Opaque,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Place {
    pub root: Root,
    pub path: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Root {
    Argument(usize),
    Global(usize),
    Local(usize),
    Alias(usize),
}

impl Value {
    pub(super) const U32_RANGE: Self = Self::integer_range(0, u32::MAX as i64);
    pub(super) const ANY_BOOL: Self = Self::Bool { can_false: true, can_true: true };

    pub(super) const fn integer_range(lo: i64, hi: i64) -> Self {
        Self::Int { lo, hi }
    }

    pub(super) fn integer(value: i64) -> Self {
        Self::integer_range(value, value)
    }

    pub(super) fn boolean(value: bool) -> Self {
        Self::Bool { can_false: !value, can_true: value }
    }

    pub(super) fn from_range(
        module: &naga::Module,
        ty: naga::Handle<naga::Type>,
        lo: f32,
        hi: f32,
    ) -> Self {
        Self::from_inner(module, &module.types[ty].inner, Some((lo, hi)))
    }

    pub(super) fn zero(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Self {
        use naga::ScalarKind;
        Self::from_type(module, &module.types[ty].inner, &|kind| match kind {
            ScalarKind::Float => Value::Float(Interval::constant(0.0)),
            ScalarKind::Uint | ScalarKind::Sint => Value::integer(0),
            ScalarKind::Bool => Value::boolean(false),
            _ => Value::Opaque,
        })
    }

    pub(super) fn unknown(module: &naga::Module, inner: &naga::TypeInner) -> Self {
        Self::from_inner(module, inner, None)
    }

    fn from_inner(
        module: &naga::Module,
        inner: &naga::TypeInner,
        range: Option<(f32, f32)>,
    ) -> Self {
        use naga::ScalarKind;
        Self::from_type(module, inner, &|kind| match kind {
            ScalarKind::Float => {
                Value::Float(range.map_or_else(Interval::unknown, |(lo, hi)| Interval::new(lo, hi)))
            }
            ScalarKind::Uint => Value::Int {
                lo: range.map_or(0, |(lo, _)| lo.max(0.0) as i64),
                hi: range.map_or(u32::MAX as i64, |(_, hi)| hi.min(u32::MAX as f32) as i64),
            },
            ScalarKind::Sint => Value::Int {
                lo: range.map_or(i32::MIN as i64, |(lo, _)| lo.max(i32::MIN as f32) as i64),
                hi: range.map_or(i32::MAX as i64, |(_, hi)| hi.min(i32::MAX as f32) as i64),
            },
            ScalarKind::Bool => Value::ANY_BOOL,
            _ => Value::Opaque,
        })
    }

    fn from_type(
        module: &naga::Module,
        inner: &naga::TypeInner,
        scalar_value: &impl Fn(naga::ScalarKind) -> Self,
    ) -> Self {
        use naga::{ArraySize, TypeInner};
        let member_value = |ty: naga::Handle<naga::Type>| {
            Self::from_type(module, &module.types[ty].inner, scalar_value)
        };
        match inner {
            TypeInner::Scalar(scalar) | TypeInner::Atomic(scalar) => scalar_value(scalar.kind),
            TypeInner::Vector { size, scalar } => scalar_value(scalar.kind).splat(*size),
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => scalar_value(scalar.kind).splat(*rows).splat(*columns),
            TypeInner::Struct { members, .. } => Value::Composite(
                crate::util::map_collect(members.iter(), |member| member_value(member.ty)),
            ),
            TypeInner::Array { base, size, .. } => match size {
                ArraySize::Constant(size) => {
                    Value::Composite((0..size.get()).map(|_| member_value(*base)).collect())
                }
                ArraySize::Dynamic => Value::Array {
                    element: Box::new(member_value(*base)),
                    length: None,
                },
            },
            _ => Value::Opaque,
        }
    }

    pub(super) fn splat(self, size: naga::VectorSize) -> Self {
        Value::Composite((0..lanes(size)).map(|_| self.clone()).collect())
    }

    pub(super) fn access_index(&self, index: usize) -> Option<Self> {
        match self {
            Value::Composite(values) => values.get(index).cloned(),
            Value::Pointer(place) => {
                let mut place = place.clone();
                place.path.push(index);
                Some(Value::Pointer(place))
            }
            Value::Array { element, .. } => Some((**element).clone()),
            _ => None,
        }
    }

    pub(super) fn join(&self, rhs: &Self) -> Self {
        self.merge(rhs, false)
    }

    pub(super) fn widen(&self, rhs: &Self) -> Self {
        self.merge(rhs, true)
    }

    fn merge(&self, rhs: &Self, widen: bool) -> Self {
        match (self, rhs) {
            (Value::Float(left), Value::Float(right)) => Value::Float(if widen {
                left.widen(*right)
            } else {
                left.join(*right)
            }),
            (Value::Int { lo: ll, hi: lh }, Value::Int { lo: rl, hi: rh }) => {
                Value::integer_range(select_value!(widen && rl < ll => i32::MIN as i64; otherwise (*ll).min(*rl)), select_value!(widen && rh > lh => u32::MAX as i64; otherwise (*lh).max(*rh)))
            },
            (
                Value::Bool {
                    can_false: lf,
                    can_true: lt,
                },
                Value::Bool {
                    can_false: rf,
                    can_true: rt,
                },
            ) => Value::Bool {
                can_false: *lf || *rf,
                can_true: *lt || *rt,
            },
            (Value::Composite(left), Value::Composite(right)) if left.len() == right.len() => {
                Value::Composite(
                    crate::util::map_collect(left.iter().zip(right), |(left, right)| {
                        left.merge(right, widen)
                    }),
                )
            }
            (Value::Pointer(left), Value::Pointer(right)) if left == right => {
                Value::Pointer(left.clone())
            }
            (
                Value::Array {
                    element: left,
                    length: ll,
                },
                Value::Array {
                    element: right,
                    length: rl,
                },
            ) => Value::Array {
                element: Box::new(left.merge(right, widen)),
                length: if widen || ll == rl { *ll } else { None },
            },
            (
                Value::Image {
                    name,
                    sample: left,
                    dimensions,
                },
                Value::Image { sample: right, .. },
            ) => Value::Image {
                name: name.clone(),
                sample: Box::new(left.join(right)),
                dimensions: dimensions.clone(),
            },
            (Value::Sampler, Value::Sampler) => Value::Sampler,
            _ => Value::Opaque,
        }
    }

    pub(super) fn binary_int(self, rhs: Self, op: impl Fn(i64, i64) -> i64 + Copy) -> Option<Self> {
        self.binary_numeric(
            rhs,
            |value| match value {
                Value::Int { lo, hi } => Some((*lo, *hi)),
                _ => None,
            },
            |(ll, lh), (rl, rh)| {
                let values = [op(ll, rl), op(ll, rh), op(lh, rl), op(lh, rh)];
                Value::integer_range(*values.iter().min().unwrap(), *values.iter().max().unwrap())
            },
        )
    }

    pub(super) fn unary_float(self, op: impl Fn(Interval) -> Interval + Copy) -> Option<Self> {
        match self {
            Value::Float(value) => Some(Value::Float(op(value))),
            Value::Composite(values) => values
                .into_iter()
                .map(|value| value.unary_float(op))
                .collect::<Option<Vec<_>>>()
                .map(Value::Composite),
            _ => None,
        }
    }

    pub(super) fn binary_float(
        self,
        rhs: Self,
        op: impl Fn(Interval, Interval) -> Interval + Copy,
    ) -> Option<Self> {
        self.binary_numeric(
            rhs,
            |value| match value {
                Value::Float(value) => Some(*value),
                _ => None,
            },
            |left, right| Value::Float(op(left, right)),
        )
    }

    fn binary_numeric<T>(
        self,
        rhs: Self,
        scalar: impl Fn(&Self) -> Option<T> + Copy,
        op: impl Fn(T, T) -> Self + Copy,
    ) -> Option<Self> {
        match (self, rhs) {
            (Value::Composite(left), Value::Composite(right)) if left.len() == right.len() => left
                .into_iter()
                .zip(right)
                .map(|(left, right)| left.binary_numeric(right, scalar, op))
                .collect::<Option<Vec<_>>>()
                .map(Value::Composite),
            (Value::Composite(left), right) if scalar(&right).is_some() => left
                .into_iter()
                .map(|left| left.binary_numeric(right.clone(), scalar, op))
                .collect::<Option<Vec<_>>>()
                .map(Value::Composite),
            (left, Value::Composite(right)) if scalar(&left).is_some() => right
                .into_iter()
                .map(|right| left.clone().binary_numeric(right, scalar, op))
                .collect::<Option<Vec<_>>>()
                .map(Value::Composite),
            (left, right) => Some(op(scalar(&left)?, scalar(&right)?)),
        }
    }

    pub(super) fn finite_only(&self) -> bool {
        match self {
            Value::Float(value) => value.is_finite_only(),
            Value::Composite(values) => values.iter().all(Value::finite_only),
            Value::Array { element, .. } => element.finite_only(),
            Value::Image { sample, .. } => sample.finite_only(),
            Value::Int { .. } | Value::Bool { .. } => true,
            Value::Sampler | Value::Pointer(_) | Value::Opaque => false,
        }
    }

    pub(super) fn definitely_nonzero_norm(&self) -> bool {
        match self {
            Value::Float(value) => value.is_finite_only() && (value.lo > 0.0 || value.hi < 0.0),
            Value::Composite(values) => values.iter().any(Value::definitely_nonzero_norm),
            _ => false,
        }
    }

    pub(super) fn within(&self, lo: f32, hi: f32) -> bool {
        self.within_bounds(lo, hi, false)
    }

    pub(super) fn within_bounds(&self, lo: f32, hi: f32, allow_nan: bool) -> bool {
        match self {
            Value::Float(value) if allow_nan => {
                !value.may_pos_inf && !value.may_neg_inf && value.lo >= lo && value.hi <= hi
            }
            Value::Float(value) => value.is_within(lo, hi),
            Value::Int {
                lo: value_lo,
                hi: value_hi,
            } => *value_lo as f64 >= lo as f64 && *value_hi as f64 <= hi as f64,
            Value::Composite(values) => values
                .iter()
                .all(|value| value.within_bounds(lo, hi, allow_nan)),
            Value::Array { element, .. }
            | Value::Image {
                sample: element, ..
            } => element.within_bounds(lo, hi, allow_nan),
            _ => false,
        }
    }

    pub(super) fn read_path(&self, path: &[usize]) -> Option<Self> {
        path.iter().try_fold(self.clone(), |value, &index| {
            if index == usize::MAX {
                match value {
                    Value::Array { element, .. } => Some(*element),
                    Value::Composite(values) => {
                        values.into_iter().reduce(|left, right| left.join(&right))
                    }
                    _ => None,
                }
            } else {
                value.access_index(index)
            }
        })
    }

    /// Weak update through an unknown-index (or array-element) write: the
    /// concrete cell targeted by the store is not known, so the update must
    /// union the updated element with the previous abstract element instead
    /// of overwriting it — never forgetting values the write may have left
    /// untouched.
    fn weak_write_path(&mut self, path: &[usize], value: Value) -> bool {
        let mut updated = self.clone();
        return_if!(!updated.write_path(path, value) => false);
        *self = self.join(&updated);
        true
    }

    pub(super) fn write_path(&mut self, path: &[usize], value: Value) -> bool {
        let Some((&first, rest)) = path.split_first() else {
            *self = value;
            return true;
        };
        return_if!(first == usize::MAX =>
            match self {
                Value::Array { element, .. } => element.weak_write_path(rest, value),
                Value::Composite(values) => {
                    for slot in values {
                        return_if!(!slot.weak_write_path(rest, value.clone()) => false);
                    }
                    true
                }
                _ => false,
            });
        match self {
            Value::Array { element, length }
                if length.is_none_or(|length| first < length as usize) =>
            {
                element.weak_write_path(rest, value)
            }
            Value::Composite(values) => values
                .get_mut(first)
                .is_some_and(|slot| slot.write_path(rest, value)),
            _ => false,
        }
    }
}

pub(super) fn lanes(size: naga::VectorSize) -> usize {
    size as usize
}
