// src/lib.rs
// Rust crate root for forge3d - GPU rendering library with Python bindings
// Provides SDF primitives, CSG operations, hybrid traversal, and path tracing
// RELEVANT FILES:src/sdf/mod.rs,src/path_tracing/mod.rs,python/forge3d/__init__.py

#[cfg(feature = "extension-module")]
pub(crate) use {
    glam::Vec3,
    numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods, PyReadonlyArrayDyn},
    once_cell::sync::Lazy,
    pyo3::{
        exceptions::{PyRuntimeError, PyValueError},
        prelude::*,
        pyclass, pyfunction, pymethods,
        types::{PyByteArray, PyBytes, PyDict, PyMemoryView, PyString},
        wrap_pyfunction,
    },
    shadows::state::{CpuCsmConfig, CpuCsmState},
    std::{
        path::Path,
        sync::{Arc, Mutex},
    },
};

// C1/C3/C5/C6/C7: Additional imports for PyO3 functions
#[cfg(feature = "extension-module")]
pub(crate) use crate::{
    core::{
        async_compute::{
            AsyncComputeConfig as AcConfig, AsyncComputeScheduler as AcScheduler,
            ComputePassDescriptor as AcPassDesc, DispatchParams as AcDispatch,
        },
        context as engine_context,
        device_caps::DeviceCaps,
        multi_thread::{
            CopyTask as MtCopyTask, MultiThreadConfig as MtConfig,
            MultiThreadRecorder as MtRecorder,
        },
    },
    renderer::readback::read_texture_tight,
    sdf::{
        hybrid::Ray as HybridRay,
        py::{PySdfPrimitive, PySdfScene, PySdfSceneBuilder},
    },
    util::image_write,
};

#[cfg(all(feature = "extension-module", feature = "images"))]
pub(crate) use crate::util::exr_write;
#[cfg(feature = "extension-module")]
static GLOBAL_CSM_STATE: Lazy<Mutex<CpuCsmState>> =
    Lazy::new(|| Mutex::new(CpuCsmState::default()));

/// Return early when a guard condition holds.
macro_rules! return_if {
    ($($condition:expr $(=> $value:expr)?),+ $(,)?) => {
        $(
            if $condition {
                return $($value)?;
            }
        )+
    };
}

/// Return the supplied error when a guard condition fails.
macro_rules! reject_if {
    (for $item:pat in $source:expr; $($rule:tt)+) => {
        for $item in $source {
            reject_if!($($rule)+);
        }
    };
    (via $constructor:path; $($condition:expr => $message:expr),+ $(,)?) => {
        reject_if!($($condition => $constructor($message)),+);
    };
    ($($condition:expr => $error:expr),+ $(,)?) => {
        return_if!($($condition => Err($error)),+);
    };
}

/// Continue the loop when a guard condition holds.
macro_rules! continue_if {
    ($($condition:expr $(=> $label:lifetime)?),+ $(,)?) => {
        $(if $condition {
            continue $($label)?;
        })+
    };
}

/// Break out of the loop when a guard condition holds.
macro_rules! break_if {
    ($($condition:expr $(=> $label:lifetime)?),+ $(,)?) => {
        $(if $condition {
            break $($label)?;
        })+
    };
}

/// Bind a matching value or take the supplied early exit.
macro_rules! let_or {
    ($($pattern:pat = $value:expr => $otherwise:expr),+ $(,)?) => {
        $(let $pattern = $value else {
            $otherwise;
        };)+
    };
}

/// Declare getters that copy or borrow fields from the same record.
macro_rules! field_getters {
    () => {};
    (
        $(#[$attr:meta])* $vis:vis fn $name:ident(&self) -> $ty:ty = &$($field:ident).+;
        $($rest:tt)*
    ) => {
        $(#[$attr])*
        $vis fn $name(&self) -> $ty {
            &self.$($field).+
        }
        field_getters!($($rest)*);
    };
    (
        $(#[$attr:meta])* $vis:vis fn $name:ident(&self) -> $ty:ty = $($field:ident).+;
        $($rest:tt)*
    ) => {
        $(#[$attr])*
        $vis fn $name(&self) -> $ty {
            self.$($field).+
        }
        field_getters!($($rest)*);
    };
    (
        $(#[$attr:meta])* $vis:vis fn $name:ident(self) -> $ty:ty = $($field:ident).+;
        $($rest:tt)*
    ) => {
        $(#[$attr])*
        $vis fn $name(self) -> $ty {
            self.$($field).+
        }
        field_getters!($($rest)*);
    };
}

/// Apply each operation when its guard holds, in source order.
macro_rules! apply_if {
    (for $item:pat in $source:expr; $($rule:tt)+) => {
        for $item in $source {
            apply_if!($($rule)+);
        }
    };
    (all let $pattern:pat = $value:expr; $($action:expr),+ $(,)?) => {
        if let $pattern = $value {
            $($action;)+
        }
    };
    (all $condition:expr; $($action:expr),+ $(,)?) => {
        if $condition {
            $($action;)+
        }
    };
    (let $pattern:pat = $source:expr => $yes:expr; otherwise $no:expr $(,)?) => {
        if let $pattern = $source { $yes; } else { $no; }
    };
    ($condition:expr => $yes:expr; otherwise $no:expr $(,)?) => {
        if $condition { $yes; } else { $no; }
    };
    ($(let $pattern:pat = $value:expr => $action:expr),+ $(,)?) => {
        $(if let $pattern = $value {
            $action;
        })+
    };
    ($($condition:expr => $action:expr),+ $(,)?) => {
        $(if $condition {
            $action;
        })+
    };
}

/// Forward read-only methods through the given fields.
macro_rules! delegate_methods {
    ($(
        $(#[$attr:meta])* $vis:vis fn $name:ident(&$this:ident $(, $arg:ident: $input:ty)* $(,)?)
            -> $output:ty => $($target:ident).+;
    )+) => {
        $(
            $(#[$attr])*
            $vis fn $name(&$this $(, $arg: $input)*) -> $output {
                $this.$($target).+($($arg),*)
            }
        )+
    };
}

/// Write values directly to the selected fields.
macro_rules! field_setters {
    ($(
        $(#[$attr:meta])* $vis:vis fn $name:ident(&mut $this:ident, $arg:ident: $input:ty $(,)?)
            => $($target:ident).+ $(= $value:expr)?;
    )+) => {
        $(
            $(#[$attr])*
            $vis fn $name(&mut $this, $arg: $input) {
                $this.$($target).+ = field_setters!(@value $arg $(, $value)?);
            }
        )+
    };
    (@value $arg:ident) => { $arg };
    (@value $arg:ident, $value:expr) => { $value };
}

/// Produce an optional value under the supplied condition.
macro_rules! option_if {
    (unless $condition:expr => $value:expr $(,)?) => {
        if $condition { None } else { Some($value) }
    };
    ($condition:expr => $value:expr $(,)?) => {
        if $condition { Some($value) } else { None }
    };
}

/// Select a success value or an error without evaluating the other branch.
macro_rules! result_if {
    (unless $condition:expr => $value:expr, $error:expr $(,)?) => {
        if $condition { Err($error) } else { Ok($value) }
    };
    ($condition:expr => $value:expr, $error:expr $(,)?) => {
        if $condition { Ok($value) } else { Err($error) }
    };
}

/// Choose the value from the first matching guard, or use the fallback.
macro_rules! select_value {
    (let $pattern:pat = $source:expr => $value:expr; otherwise $fallback:expr $(,)?) => {
        if let $pattern = $source { $value } else { $fallback }
    };
    ($condition:expr => $value:expr $(, $when:expr => $then:expr)*; otherwise $fallback:expr $(,)?) => {
        if $condition { $value } $(else if $when { $then })* else { $fallback }
    };
}

/// Encode a boolean flag with the numeric literals required by its caller.
macro_rules! flag_value {
    (float unless $condition:expr $(,)?) => {
        if $condition { 0.0 } else { 1.0 }
    };
    (float $condition:expr $(,)?) => {
        if $condition { 1.0 } else { 0.0 }
    };
    (integer unless $condition:expr $(,)?) => {
        if $condition { 0 } else { 1 }
    };
    (integer $condition:expr $(,)?) => {
        if $condition { 1 } else { 0 }
    };
}

/// Extract the successful value or evaluate the fallback in its original match scope.
macro_rules! value_or {
    ($operand:expr, $value:ident, $error:pat => $fallback:expr $(,)?) => {
        match $operand {
            Ok($value) => $value,
            Err($error) => $fallback,
        }
    };
    ($operand:expr, $value:ident => $fallback:expr $(,)?) => {
        match $operand {
            Some($value) => $value,
            None => $fallback,
        }
    };
}

/// Perform the supplied actions in order before taking a guarded early exit.
macro_rules! exit_if {
    ($(let $pattern:pat = $operand:expr => $($effect:expr),+; $exit:expr),+ $(,)?) => {
        $(if let $pattern = $operand {
            $($effect;)+
            $exit;
        })+
    };
    ($($condition:expr => $($effect:expr),+; $exit:expr),+ $(,)?) => {
        $(if $condition {
            $($effect;)+
            $exit;
        })+
    };
}

/// Apply a fallible operation to each item, propagating its first error
/// directly from the caller. The operation may itself contain `?`.
macro_rules! try_each {
    ($item:pat in $source:expr => $operation:expr $(,)?) => {
        for $item in $source {
            $operation?;
        }
    };
}

/// Push values in iterator order, optionally filtering each item first.
macro_rules! push_each {
    ($target:expr; $($value:expr),+ $(,)?) => {
        $($target.push($value);)+
    };
    ($target:expr, for $pattern:pat in $source:expr, if $condition:expr => $value:expr $(,)?) => {
        for $pattern in $source {
            if $condition {
                $target.push($value);
            }
        }
    };
    ($target:expr, for $pattern:pat in $source:expr => $value:expr $(,)?) => {
        for $pattern in $source {
            $target.push($value);
        }
    };
}

/// Keep Python defaults beside the types of their Rust arguments.
#[cfg(feature = "extension-module")]
macro_rules! py_signature {
    // Raw type tokens keep PyO3's syntactic recognition of borrowed Option inputs.
    (
        raw $(#[$attr:meta])* $vis:vis fn $name:ident $(<$($lt:lifetime),+>)? (
            $(#[python] $py:ident: Python<$python_lt:lifetime>,)?
            $($arg:ident: [$($ty:tt)+] $(= [$($default:tt)+])?,)*
            $(*, $($kw:ident: [$($kw_ty:tt)+] $(= [$($kw_default:tt)+])?,)+)?
        ) -> $out:ty $body:block
    ) => {
        $(#[$attr])*
        #[pyo3(signature = (
            $($arg $(= $($default)+)?,)*
            $(*, $($kw $(= $($kw_default)+)?,)+)?
        ))]
        $vis fn $name $(<$($lt),+>)? (
            $($py: Python<$python_lt>,)?
            $($arg: $($ty)+,)*
            $($($kw: $($kw_ty)+,)+)?
        ) -> $out $body
    };
    (
        $(#[$attr:meta])* $vis:vis fn $name:ident $(<$($lifetime:lifetime),+ $(,)?>)? (
            $(#[python] $py:ident: Python<$python_lt:lifetime>,)?
            $($arg:ident: $arg_ty:ty $(= $default:tt $($default_tail:literal)?)?),*
            $(; $($kw:ident: $kw_ty:ty $(= $kw_default:tt $($kw_default_tail:literal)?)?),+)?
            $(,)?
        ) $(-> $out:ty)? $body:block
    ) => {
        $(#[$attr])*
        #[pyo3(signature = (
            $($arg $(= $default $($default_tail)?)?,)*
            $(*, $($kw $(= $kw_default $($kw_default_tail)?)?,)+)?
        ))]
        $vis fn $name $(<$($lifetime),+>)? (
            $($py: Python<$python_lt>,)?
            $($arg: $arg_ty,)*
            $($($kw: $kw_ty,)+)?
        ) $(-> $out)? $body
    };
}

/// Declare the offsets of a fixed little-endian record once for both directions.
macro_rules! little_endian_record {
    ($(#[$attr:meta])* $vis:vis struct $name:ident {
        $($offset:literal => $field_vis:vis $field:ident : $ty:ty),+ $(,)?
    }) => {
        $(#[$attr])*
        $vis struct $name {
            $($field_vis $field: $ty,)+
        }

        impl $name {
            fn read_record(data: &[u8]) -> Self {
                Self { $($field: <$ty>::from_le_bytes($crate::util::bytes_at(data, $offset)),)+ }
            }

            fn write_record(&self, data: &mut [u8]) {
                $($crate::util::put_bytes(data, $offset, self.$field.to_le_bytes());)+
            }
        }
    };
}

/// Constructors for diagnostics whose stored value is the unprefixed message.
/// Accept literals and format_args! without duplicating conversion at each use.
macro_rules! message_constructors {
    ($($method:ident => $variant:ident),+ $(,)?) => {
        $(
            pub(crate) fn $method(detail: impl ToString) -> Self {
                Self::$variant(detail.to_string())
            }
        )+
    };
}

/// Keep related per-variant properties in one table. Each row generates an
/// exhaustive match, and each variant must have exactly one value per row.
macro_rules! enum_properties {
    ($variants:tt; $(
        $(#[$attr:meta])* $vis:vis fn $method:ident($($receiver:tt)+) -> $ty:ty = $values:tt;
    )+) => {
        $(
            $(#[$attr])*
            $vis fn $method($($receiver)+) -> $ty {
                enum_properties!(@lookup ($($receiver)+) $variants $values)
            }
        )+
    };
    (@lookup (&$this:ident) $variants:tt $values:tt) => {
        enum_properties!(@lookup ($this) $variants $values)
    };
    (@lookup ($this:ident) [$($variant:ident),+] [$($value:expr),+ $(,)?]) => {
        match $this {
            $(Self::$variant => $value,)+
        }
    };
}

/// Use the type's existing constructor as its Default implementation.
macro_rules! default_from_constructor {
    ($ty:ty => $constructor:ident($($arg:expr),* $(,)?)) => {
        impl Default for $ty {
            fn default() -> Self {
                Self::$constructor($($arg),*)
            }
        }
    };
}

/// Take the constructor's arguments, types and order from the record itself.
macro_rules! struct_with_constructor {
    (
        $(#[$attr:meta])* $vis:vis struct $name:ident {
            $($(#[$field_attr:meta])* $field_vis:vis $field:ident: $ty:ty,)+
        }
        $(#[$doc:meta])* $ctor_vis:vis fn $constructor:ident;
    ) => {
        $(#[$attr])*
        $vis struct $name {
            $($(#[$field_attr])* $field_vis $field: $ty,)+
        }

        impl $name {
            $(#[$doc])*
            $ctor_vis fn $constructor($($field: $ty),+) -> Self {
                Self { $($field,)+ }
            }
        }
    };
}

/// Define a settings record with each field's default beside its type.
macro_rules! settings_with_defaults {
    ($(#[$attr:meta])* $vis:vis struct $name:ident {
        $($(#[$field_attr:meta])* $field_vis:vis $field:ident: $ty:ty = $default:expr),+ $(,)?
    }) => {
        $(#[$attr])*
        $vis struct $name {
            $($(#[$field_attr])* $field_vis $field: $ty,)+
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $($field: $default,)+ }
            }
        }
    };
}

// Write dictionary entries in the order listed at the call site.
macro_rules! set_dict_fields {
    ($dict:expr; items $($key:expr => $value:expr),+ $(,)?) => {
        $($dict.set_item($key, $value)?;)+
    };
    ($dict:ident, ref $record:expr; $($field:ident),+ $(,)?) => {
        $($dict.set_item(stringify!($field), &$record.$field)?;)+
    };
    ($dict:ident, $record:expr; $($field:ident),+ $(,)?) => {
        $($dict.set_item(stringify!($field), $record.$field)?;)+
    };
    ($dict:ident; $($field:ident),+ $(,)?) => {
        $($dict.set_item(stringify!($field), $field)?;)+
    };
}

/// Set pipeline bind groups at the listed slots in order, without dynamic offsets.
macro_rules! bind_groups {
    ($pass:ident; $($slot:literal => $group:expr),+ $(,)?) => {
        $($pass.set_bind_group($slot, $group, &[]);)+
    };
}

/// Share a constructor or call across a list of inputs in declaration order.
macro_rules! repeat_calls {
    (array $(before [$($first:expr),* $(,)?];)? using $call:tt; $(($($arg:expr),* $(,)?)),+ $(,)?
        $(; after [$($last:expr),* $(,)?])?) => {
        [$($($first,)*)? $(repeat_calls!(@invoke $call ($($arg),*)),)+ $($($last,)*)?]
    };
    (vec $(before [$($first:expr),* $(,)?];)? using $call:tt; $(($($arg:expr),* $(,)?)),+ $(,)?
        $(; after [$($last:expr),* $(,)?])?) => {
        vec![$($($first,)*)? $(repeat_calls!(@invoke $call ($($arg),*)),)+ $($($last,)*)?]
    };
    (tuple $(before [$($first:expr),* $(,)?];)? using $call:tt; $(($($arg:expr),* $(,)?)),+ $(,)?
        $(; after [$($last:expr),* $(,)?])?) => {
        ($($($first,)*)? $(repeat_calls!(@invoke $call ($($arg),*)),)+ $($($last,)*)?)
    };
    (match $value:expr; $(before {$($first:tt)*})? using $call:tt;
        $($case:pat $(if $guard:expr)? => $args:tt),+ $(,)? $(; after {$($last:tt)*})?) => {
        match $value {
            $($($first)*)?
            $($case $(if $guard)? => repeat_calls!(@invoke $call $args),)+
            $($($last)*)?
        }
    };
    (@invoke [record $($target:ident)::+;
        $(before ($($first:ident: $left:expr),+ $(,)?))?
        fields ($($field:ident),* $(,)?)
        $(after ($($last:ident: $right:expr),+ $(,)?))?
    ] ($($value:expr),* $(,)?)) => {
        $($target)::+ { $($($first: $left,)+)? $($field: $value,)* $($($last: $right,)+)? }
    };
    (@invoke [wrapped $wrapper:path; $call:tt] $args:tt) => {
        $wrapper(repeat_calls!(@invoke $call $args))
    };
    (@invoke [block_value $call:tt] $args:tt) => {{
        repeat_calls!(@invoke $call $args)
    }};
    (@invoke [block_stmt $call:tt] $args:tt) => {{
        repeat_calls!(@invoke $call $args);
    }};
    (@invoke [returned $call:tt] $args:tt) => {
        return repeat_calls!(@invoke $call $args)
    };
    (bind $call:tt; $($name:ident $(: $ty:ty)? => $args:tt),+ $(,)?) => {
        $(let $name $(: $ty)? = repeat_calls!(@invoke $call $args);)+
    };
    (run $call:tt; $($args:tt),+ $(,)?) => {
        $(repeat_calls!(@invoke $call $args);)+
    };
    (@invoke [function $call:path $(;
        $(before ($($before:expr),+ $(,)?))?
        $(after ($($after:expr),+ $(,)?))?
        $(then ($($tail:tt)+))?
    )?] ($($arg:expr),* $(,)?)) => {
        $call($($($($before,)+)?)? $($arg,)* $($($($after,)+)?)?) $($($($tail)+)?)?
    };
    (@invoke [method $target:expr => $method:ident $(;
        $(before ($($before:expr),+ $(,)?))?
        $(after ($($after:expr),+ $(,)?))?
        $(then ($($tail:tt)+))?
    )?] ($($arg:expr),* $(,)?)) => {
        $target.$method($($($($before,)+)?)? $($arg,)* $($($($after,)+)?)?) $($($($tail)+)?)?
    };
}

/// Apply one compile-time condition to an ordered group of declarations.
macro_rules! cfg_items {
    ($condition:meta; $($item:item)+) => {
        $(#[cfg($condition)] $item)+
    };
}

/// Construct a record from field groups in their original initialization order.
macro_rules! record_fields {
    ($($target:ident)::+; $( (
        $(from $source:expr; $($copy:ident),+ $(,)?)?
        $(value $value:expr; $($init:ident),+ $(,)?)?
        $(fields $($explicit:tt)*)?
    ) )+) => {
        $($target)::+ {
            $(
                $($($copy: $source.$copy,)+)?
                $($($init: $value,)+)?
                $($($explicit)*)?
            )+
        }
    };
}

/// Assign selected fields in order, evaluating each right-hand side at its assignment.
macro_rules! assign_fields {
    ($target:expr; locals => $($field:ident),+ $(,)?) => {
        $($target.$field = $field;)+
    };
    ($target:expr; from $source:expr => $($field:ident),+ $(,)?) => {
        $($target.$field = $source.$field;)+
    };
    ($target:expr; value $value:expr => $($field:ident),+ $(,)?) => {
        $($target.$field = $value;)+
    };
}

/// Project an ordered set of fields into a fixed array or tuple.
macro_rules! field_values {
    ($source:expr; $($($field:ident).+),+; $($tail:expr),+ $(,)?) => {
        [$($source.$($field).+,)+ $($tail),+]
    };
    (tuple $source:expr; $($($field:ident).+),+ $(,)?) => {
        ($($source.$($field).+,)+)
    };
    ($source:expr; $($($field:ident).+),+ $(,)?) => {
        [$($source.$($field).+,)+]
    };
}

/// Bind fields from an existing record under their own names.
macro_rules! bind_fields {
    ($source:expr; $($field:ident),+ $(,)?) => {
        $(let $field = $source.$field;)+
    };
}

/// Append each slice in order.
macro_rules! extend_slices {
    ($target:expr, for $item:pat in $source:expr => $slice:expr $(,)?) => {
        for $item in $source {
            $target.extend_from_slice($slice);
        }
    };
    ($target:expr; $($source:expr),+ $(,)?) => {
        $($target.extend_from_slice($source);)+
    };
}

/// Render an error message lazily inside its conversion closure.
macro_rules! format_error {
    (block py $error:ident => $($exception:ident)::+; $($message:tt)+) => {
        |$error| { $($exception)::+::new_err(format!($($message)+)) }
    };
    (py $error:ident => $($exception:ident)::+; $($message:tt)+) => {
        |$error| $($exception)::+::new_err(format!($($message)+))
    };
    (block $error:ident => $constructor:path; $($message:tt)+) => {
        |$error| { $constructor(format!($($message)+)) }
    };
    ($error:ident => $constructor:path; $($message:tt)+) => {
        |$error| $constructor(format!($($message)+))
    };
}

#[cfg(feature = "extension-module")]
mod media_py;
#[cfg(feature = "extension-module")]
mod py_functions;
#[cfg(feature = "extension-module")]
mod py_module;
#[cfg(feature = "extension-module")]
mod py_types;
#[cfg(feature = "extension-module")]
pub use py_types::*;
pub mod math {
    #[inline]
    pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    pub(crate) fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    #[inline]
    pub(crate) fn scale(v: [f32; 3], s: f32) -> [f32; 3] {
        [v[0] * s, v[1] * s, v[2] * s]
    }

    #[inline]
    pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    #[inline]
    pub(crate) fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    /// Orthonormalize a tangent `t` against normal `n` and return (tangent, bitangent).
    ///
    /// Uses simple Gram-Schmidt then computes bitangent as cross(n, t_ortho).
    pub fn orthonormalize_tangent(n: [f32; 3], t: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        fn normalize(v: [f32; 3]) -> [f32; 3] {
            let l = dot(v, v).sqrt();
            select_value!(l > 0.0 => [v[0] / l, v[1] / l, v[2] / l]; otherwise v)
        }
        let n_n = normalize(n);
        let t_ortho = normalize(sub(t, scale(n_n, dot(n_n, t))));
        let b = cross(n_n, t_ortho);
        (t_ortho, b)
    }
}

// Rendering modules
pub mod accel;
pub mod astro;
pub mod camera;
pub mod cli;
pub mod codec;
pub mod colormap;
pub mod converters; // Geometry converters (e.g., MultipolygonZ -> OBJ)
pub mod core;
pub mod external_image;
pub mod formats;
pub mod geo; // P3-reproject: Geographic utilities (CRS reprojection)
pub mod geometry;
pub mod gis; // Rust-backed GIS raster metadata and GeoTIFF write utilities
pub mod import; // Importers: OSM buildings, etc.
pub mod io; // IO: OBJ/PLY/glTF readers/writers
pub mod lighting; // P0: Production-ready lighting stack (lights, BRDFs, shadows, IBL)
pub mod loaders;
pub mod media;
pub mod mesh;
pub mod offscreen; // P7: Offscreen PBR harness for BRDF galleries and CI goldens
pub mod path_tracing;
pub mod pipeline;
pub mod render; // Rendering utilities (instancing)
pub mod renderer;
#[cfg(feature = "extension-module")]
pub mod scene;
pub mod sdf; // New SDF module
pub(crate) mod shader_sources;
pub mod shadows; // Shadow mapping implementations
pub mod smoke; // Physical smoke volumes, simulation, and reference rendering
#[cfg(feature = "splat-fusion")]
pub mod splat; // SPLAT-FUSED: Gaussian splats + LiDAR + terrain under one ReSTIR integrator
pub mod terrain;
pub mod uv; // UV unwrap helpers (planar, spherical)
pub mod textures {}
pub mod animation; // Feature C: Camera animation and keyframe interpolation
pub mod bundle; // Scene bundle (.forge3d) for portable scene packages
pub mod cinema;
pub mod export;
pub mod labels; // Screen-space text labels with MSDF rendering
pub mod license; // Ed25519 offline license signature verification
pub mod p5;
pub mod passes;
pub mod picking; // Feature picking and inspection system
pub mod pointcloud; // P5: Point Cloud support (COPC, EPT)
pub mod style; // Mapbox Style Spec import for vector/label styling
pub mod tiles3d; // P5: 3D Tiles support (tileset.json, b3dm, pnts)
pub mod util;
pub mod vector;
pub mod verify;
pub mod viewer; // Interactive windowed viewer (Workstream I1) // P5.2: render passes wrappers // P5-export: Vector export (SVG/PDF) for print-grade overlays

// Re-export commonly used types
pub use core::cloud_shadows::{
    CloudAnimationParams, CloudShadowQuality, CloudShadowRenderer, CloudShadowUniforms,
};
pub use core::clouds::{
    CloudAnimationPreset, CloudInstance, CloudParams, CloudQuality, CloudRenderMode, CloudRenderer,
    CloudUniforms,
};
pub use core::dof::{CameraDofParams, DofMethod, DofQuality, DofRenderer, DofUniforms};
pub use core::dual_source_oit::{
    DualSourceComposeUniforms, DualSourceOITMode, DualSourceOITQuality, DualSourceOITRenderer,
    DualSourceOITStats, DualSourceOITUniforms,
};
pub use core::error::RenderError;
pub use core::ground_plane::{
    GroundPlaneMode, GroundPlaneParams, GroundPlaneRenderer, GroundPlaneUniforms,
};
pub use core::ibl::{IBLQuality, IBLRenderer};
pub use core::ltc_area_lights::{LTCRectAreaLightRenderer, LTCUniforms, RectAreaLight};
pub use core::point_spot_lights::{
    DebugMode, Light, LightPreset, LightType, PointSpotLightRenderer, PointSpotLightUniforms,
    ShadowQuality,
};
pub use core::reflections::{PlanarReflectionRenderer, ReflectionQuality};
pub use core::soft_light_radius::{
    SoftLightFalloffMode, SoftLightPreset, SoftLightRadiusRenderer, SoftLightRadiusUniforms,
};
pub use core::water_surface::{
    WaterSurfaceMode, WaterSurfaceParams, WaterSurfaceRenderer, WaterSurfaceUniforms,
};
pub use lighting::LightBuffer;
pub use path_tracing::{TracerEngine, TracerParams};
pub use render::params::{
    AtmosphereParams as RendererAtmosphereParams, BrdfModel as RendererBrdfModel,
    ConfigError as RendererConfigError, GiMode as RendererGiMode, GiParams as RendererGiParams,
    LightConfig as RendererLightConfig, LightType as RendererLightType,
    LightingParams as RendererLightingParams, RendererConfig, ShadowParams as RendererShadowParams,
    ShadowTechnique as RendererShadowTechnique, SkyModel as RendererSkyModel,
    SsrParams as RendererSsrParams, VolumetricParams as RendererVolumetricParams,
    VolumetricPhase as RendererVolumetricPhase,
};
pub use sdf::{
    CsgOperation, HybridHitResult, HybridScene, SdfPrimitive, SdfPrimitiveType, SdfScene,
    SdfSceneBuilder,
};
pub use shadows::{
    detect_peter_panning, CascadeStatistics, CascadedShadowMaps, CsmConfig, CsmRenderer,
    ShadowManager, ShadowManagerConfig,
};

/// Versioned Python<->native contracts exported as `_forge3d.__contracts__`.
///
/// Bump an entry's suffix when its native behaviour changes in a way the
/// Python package depends on; add an entry for a new native contract.
#[cfg(feature = "extension-module")]
pub const NATIVE_CONTRACTS: &[&str] = &[
    // geometry.instance_mesh_gpu_render(..., camera=)
    "mesh-gpu-camera/1",
    // SkySettings(model="hdri") lowered to sky model 4
    "sky-hdri/1",
    // IBL.from_hdr / IBL.intensity refuse negative and non-finite values
    "ibl-intensity/1",
];

/// DIAG ONLY (diag/macos-wait-fix): queue a compute dispatch that runs past
/// the Metal watchdog, without waiting for it.
#[cfg(feature = "extension-module")]
#[pyfunction]
fn _diag_hang_gpu(iterations: u32) -> PyResult<()> {
    let ctx = crate::core::gpu::try_ctx().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let source = r#"
@group(0) @binding(0) var<storage, read_write> sink: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = id.x;
    for (var i = 0u; i < ITERu; i = i + 1u) { x = x * 1664525u + 1013904223u; }
    sink[id.x] = x;
}"#
    .replace("ITER", &iterations.to_string());
    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("diag.hang"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let sink = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("diag.hang.sink"),
        size: 65536 * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("diag.hang"),
        layout: None,
        module: &module,
        entry_point: "main",
    });
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diag.hang"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: sink.as_entire_binding() }],
    });
    let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("diag.hang"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("diag.hang"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1024, 1, 1);
    }
    ctx.queue.submit(Some(encoder.finish()));
    Ok(())
}

// PyO3 module entry point so Python can `import forge3d._forge3d`
// This must be named exactly `_forge3d` to match [tool.maturin].module-name in pyproject.toml
#[cfg(feature = "extension-module")]
#[pymodule]
fn _forge3d(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // DIAG ONLY (diag/macos-wait-fix): surface wgpu and engine logs on stderr.
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("off"))
        .format_timestamp_millis()
        .try_init();
    m.add_function(wrap_pyfunction!(_diag_hang_gpu, m)?)?;
    m.add("__doc__", "forge3d native module")?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // The Python<->native contracts this binary implements. The Python package
    // refuses to load an extension that lacks any contract it calls into
    // (`forge3d._native.REQUIRED_NATIVE_CONTRACTS`), so a stale or foreign
    // `_forge3d` fails at import instead of mid-render.
    m.add(
        "__contracts__",
        pyo3::types::PyTuple::new_bound(_py, NATIVE_CONTRACTS),
    )?;
    // Typed GPU-error exceptions so Python callers can catch budget/degradation
    // failures precisely (see src/core/error.rs and to_py_err mapping).
    m.add(
        "MemoryBudgetExceeded",
        _py.get_type_bound::<crate::core::error::MemoryBudgetExceeded>(),
    )?;
    m.add(
        "DegradedCapability",
        _py.get_type_bound::<crate::core::error::DegradedCapability>(),
    )?;
    // MENSURA M-05: structured raster-reprojection failure with stable
    // .count/.first_pixel/.src_crs/.dst_crs/.policy attributes.
    m.add(
        "TransformFailed",
        _py.get_type_bound::<crate::gis::error::TransformFailed>(),
    )?;
    py_module::register_py_functions(m)?;
    py_module::register_py_classes(m)?;
    media_py::register(m)?;
    Ok(())
}
