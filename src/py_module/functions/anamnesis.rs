// Callback-free built-ins and approved plain recipes share one native memo.
// If callbacks may run, copy the entire batch with Python from the beginning:
// a hook can mutate later state fields, classes or the copy registry.
use crate::core::error::{OrError as _, runtime_error, value_error};
use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
struct RecipeCopier<'py> {
    py: Python<'py>,
    deepcopy: Bound<'py, PyAny>,
    new_object: Bound<'py, PyAny>,
    atomics: Vec<Bound<'py, pyo3::types::PyType>>,
    ordinary: Vec<Bound<'py, PyAny>>,
    keep_alive: std::cell::RefCell<Vec<Bound<'py, PyAny>>>,
    recursion_limit: usize,
}

struct CopyRecursionGuard;

impl Drop for CopyRecursionGuard {
    fn drop(&mut self) {
        // SAFETY: constructed only after a successful EnterRecursiveCall, and
        // dropped before the GIL-bound copy invocation returns.
        unsafe { pyo3::ffi::Py_LeaveRecursiveCall() };
    }
}

impl<'py> RecipeCopier<'py> {
    fn can_clone_without_callbacks(
        &self,
        recipes: &Bound<'py, PyDict>,
        copy_module: &Bound<'py, pyo3::types::PyModule>,
    ) -> PyResult<bool> {
        use pyo3::types::{PyList, PyTuple, PyType};
        return_if!(!copy_module.is_exact_instance_of::<pyo3::types::PyModule>() => Ok(false));
        // PyFunction_Type is outside the abi3-py310 surface. Inspect the
        // runtime type without depending on CPython's private object layout.
        let types = self.py.import_bound("types")?;
        let_or!(Some(function_type) = types.dict().get_item("FunctionType")? => return Ok(false));
        return_if!(!self.deepcopy.get_type().is(&function_type) => Ok(false));
        let copy_state = copy_module.dict();
        let_or! {
            Some(dispatch) = copy_state.get_item("_deepcopy_dispatch")? => return Ok(false),
            Some(reducers) = copy_state.get_item("dispatch_table")? => return Ok(false),
        }
        if !dispatch.is_exact_instance_of::<PyDict>() || !reducers.is_exact_instance_of::<PyDict>()
        {
            return Ok(false);
        }
        let dispatch = dispatch.downcast::<PyDict>()?;
        let reducers = reducers.downcast::<PyDict>()?;
        // A custom metaclass can run Python during a registry lookup. Leave
        // those environments entirely to the original protocol.
        let type_type = self.py.get_type_bound::<PyType>();
        for (key, _) in dispatch.iter().chain(reducers.iter()) {
            return_if!(!key.get_type().is(&type_type) => Ok(false));
        }
        for (kind, name) in [
            (self.py.get_type_bound::<PyDict>(), "_deepcopy_dict"),
            (self.py.get_type_bound::<PyList>(), "_deepcopy_list"),
            (self.py.get_type_bound::<PyTuple>(), "_deepcopy_tuple"),
        ] {
            let_or!(Some(expected) = copy_state.get_item(name)? => return Ok(false));
            return_if! {
                !expected.get_type().is(&function_type)
                    || !dispatch
                        .get_item(&kind)?
                        .is_some_and(|actual| actual.is(&expected)) => Ok(false),
            }
            if name == "_deepcopy_dict" {
                let defaults = expected.getattr("__defaults__")?;
                let_or!(Ok(defaults) = defaults.downcast::<PyTuple>() => return Ok(false));
                return_if!(defaults.len() != 1 || !defaults.get_item(0)?.is(&self.deepcopy) =>
                    Ok(false));
            }
        }
        let Some(atomic) = copy_state.get_item("_deepcopy_atomic")? else {
            // An unfamiliar standard-library implementation remains correct
            // through the Python path; its internals are not an API contract.
            return Ok(false);
        };
        for kind in &self.atomics {
            return_if!(!dispatch.get_item(kind)?.is_some_and(|actual| actual.is(&atomic)) => Ok(false));
        }
        let numpy = self.py.import_bound("numpy")?;
        let_or!(Some(ndarray) = numpy.dict().get_item("ndarray")? => return Ok(false));
        return_if!(dispatch.contains(&ndarray)? || reducers.contains(&ndarray)? => Ok(false));
        let mut pending = vec![recipes.clone().into_any()];
        let mut visited = std::collections::HashSet::new();
        let mut checked_types = std::collections::HashSet::new();
        while let Some(value) = pending.pop() {
            let kind = value.get_type();
            continue_if! {
                self.atomics.iter().any(|atomic| kind.is(atomic))
                    || !visited.insert(value.as_ptr() as usize),
            }
            if kind.is(&self.py.get_type_bound::<PyDict>()) {
                for (key, child) in value.downcast::<PyDict>()?.iter() {
                    push_each!(pending; key, child);
                }
            } else if kind.is(&self.py.get_type_bound::<PyList>()) {
                pending.extend(value.downcast::<PyList>()?.iter());
            } else if kind.is(&self.py.get_type_bound::<PyTuple>()) {
                pending.extend(value.downcast::<PyTuple>()?.iter());
            } else if kind.is(&ndarray) {
                let dtype = value.getattr("dtype")?;
                if dtype.getattr("hasobject")?.is_truthy()?
                    || dtype.getattr("isbuiltin")?.extract::<i32>()? != 1
                {
                    return Ok(false);
                }
            } else if self.ordinary.iter().any(|ordinary| kind.is(ordinary)) {
                if checked_types.insert(kind.as_ptr() as usize) {
                    return_if!(!kind.get_type().is(&type_type) => Ok(false));
                    let bases = kind.getattr("__bases__")?;
                    let bases = bases.downcast::<PyTuple>()?;
                    return_if! {
                        bases.len() != 1
                            || !bases.get_item(0)?.is(&self.py.get_type_bound::<PyAny>())
                            || dispatch.contains(&kind)?
                            || reducers.contains(&kind)? => Ok(false),
                    }
                    let attributes = kind.getattr("__dict__")?;
                    for hook in [
                        "__deepcopy__",
                        "__reduce__",
                        "__reduce_ex__",
                        "__getstate__",
                        "__setstate__",
                        "__slots__",
                        "__new__",
                        "__getattribute__",
                        "__getattr__",
                        "__setattr__",
                        "__delattr__",
                        "__getnewargs__",
                        "__getnewargs_ex__",
                    ] {
                        return_if!(attributes.contains(hook)? => Ok(false));
                    }
                }
                pending.push(value.getattr("__dict__")?);
            } else {
                return Ok(false);
            }
        }
        Ok(true)
    }
    fn clone_value(
        &self,
        value: &Bound<'py, PyAny>,
        memo: &Bound<'py, PyDict>,
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::types::{PyList, PyTuple};

        let kind = value.get_type();
        return_if!(self.atomics.iter().any(|atomic| kind.is(atomic)) => Ok(value.clone()));
        let identity = value.as_ptr() as usize;
        apply_if!(let Some(owned) = memo.get_item(identity)? => return Ok(owned));
        // Since Python 3.12 the C recursion guard is independent of the
        // interpreter's configured limit. Keep both bounds for native copies.
        reject_if!(depth >= self.recursion_limit => pyo3::exceptions::PyRecursionError::new_err(
            "maximum recursion depth exceeded while copying an ANAMNESIS recipe",
        ));
        // Rust frames can exhaust a small native stack before Python's C
        // guard notices, especially in debug builds. Deep subtrees use the
        // already-validated Python copier and the same alias/cycle memo.
        return_if!(depth >= 32.min(self.recursion_limit / 4) => self.deepcopy.call1((value, memo)));
        // Like copy._keep_alive, retain originals while custom hooks execute:
        // hooks can remove objects from their source graph and reuse addresses.
        self.keep_alive.borrow_mut().push(value.clone());
        // SAFETY: the GIL is held; the message is static and NUL terminated.
        // Respect Python's native recursion guard before entering Rust recursion.
        reject_if! {
            unsafe {
                pyo3::ffi::Py_EnterRecursiveCall(c" while copying an ANAMNESIS recipe".as_ptr())
            } != 0 => PyErr::fetch(self.py),
        }
        let _recursion = CopyRecursionGuard;
        if value.is_exact_instance_of::<PyDict>() {
            let result = PyDict::new_bound(self.py);
            memo.set_item(identity, &result)?;
            // A copy hook may mutate its containing dictionary. Python's
            // iterator raises RuntimeError; PyO3's direct dict iterator panics.
            for item in value.call_method0("items")?.iter()? {
                let item = item?;
                let key = item.get_item(0)?;
                let child = item.get_item(1)?;
                // Python deepcopy evaluates the value before the key.
                let owned = self.clone_value(&child, memo, depth + 1)?;
                result.set_item(self.clone_value(&key, memo, depth + 1)?, owned)?;
            }
            return Ok(result.into_any());
        }
        if value.is_exact_instance_of::<PyList>() {
            let result = PyList::empty_bound(self.py);
            memo.set_item(identity, &result)?;
            try_each!(child in value.iter()? =>
                result.append(self.clone_value(&child?, memo, depth + 1)?));
            return Ok(result.into_any());
        }
        if value.is_exact_instance_of::<PyTuple>() {
            let source = value.downcast::<PyTuple>()?;
            let children = crate::util::map_collect::<_, _, PyResult<Vec<_>>>(source.iter(), |child| {
                self.clone_value(&child, memo, depth + 1)
            })?;
            // A list inside the tuple may already have completed this cycle.
            apply_if!(let Some(owned) = memo.get_item(identity)? => return Ok(owned));
            let result = if source.iter().zip(&children).all(|(a, b)| a.is(b)) {
                value.clone()
            } else {
                PyTuple::new_bound(self.py, children).into_any()
            };
            memo.set_item(identity, &result)?;
            return Ok(result);
        }
        if self.ordinary.iter().any(|ordinary| kind.is(ordinary)) {
            let state = value.getattr("__dict__")?;
            if state
                .downcast::<PyDict>()?
                .keys()
                .iter()
                .all(|key| key.is_exact_instance_of::<pyo3::types::PyString>())
            {
                let result = self.new_object.call1((&kind,))?;
                memo.set_item(identity, &result)?;
                let state_identity = state.as_ptr() as usize;
                exit_if!(let Some(owned) = memo.get_item(state_identity)? =>
                    result.setattr("__dict__", owned)?; return Ok(result));
                // Copy atomic fields in one native dict copy, as the Python
                // recipe fast path does. Recurse only into mutable children.
                let owned = state.downcast::<PyDict>()?.copy()?;
                self.keep_alive.borrow_mut().push(state);
                memo.set_item(state_identity, &owned)?;
                result.setattr("__dict__", &owned)?;
                // This is our private dict copy and preflight excluded all
                // callbacks. Replacing its values cannot invalidate iteration.
                for (key, child) in owned.iter() {
                    let child_type = child.get_type();
                    apply_if!(!self.atomics.iter().any(|atomic| child_type.is(atomic)) =>
                        owned.set_item(key, self.clone_value(&child, memo, depth + 1)?)?);
                }
                return Ok(result);
            }
        }
        self.deepcopy.call1((value, memo))
    }
}

/// Internal adapter helper, deliberately absent from forge3d's public exports.
#[pyfunction]
#[pyo3(signature = (recipes, ordinary_types, *, return_preflight=false))]
pub(crate) fn _anamnesis_snapshot_recipes(
    py: Python<'_>,
    recipes: &Bound<'_, PyDict>,
    ordinary_types: &Bound<'_, pyo3::types::PyTuple>,
    return_preflight: bool,
) -> PyResult<PyObject> {
    use pyo3::types::{PyBool, PyComplex, PyFloat, PyInt, PyString};
    let copy_module = py.import_bound("copy")?;
    let copier = RecipeCopier {
        py,
        deepcopy: copy_module
            .dict()
            .get_item("deepcopy")?
            .unwrap_or_else(|| py.None().into_bound(py)),
        new_object: py.get_type_bound::<PyAny>().getattr("__new__")?,
        atomics: vec![
            py.None().bind(py).get_type(),
            py.get_type_bound::<PyBool>(),
            py.get_type_bound::<PyInt>(),
            py.get_type_bound::<PyFloat>(),
            py.get_type_bound::<PyComplex>(),
            py.get_type_bound::<PyString>(),
            py.get_type_bound::<PyBytes>(),
        ],
        ordinary: ordinary_types.iter().collect(),
        keep_alive: std::cell::RefCell::new(Vec::new()),
        // SAFETY: the GIL is held; Python exposes a positive interpreter limit.
        recursion_limit: unsafe { pyo3::ffi::Py_GetRecursionLimit() } as usize,
    };
    let native = copier.can_clone_without_callbacks(recipes, &copy_module)?;
    let result = PyDict::new_bound(py);
    for item in recipes.call_method0("items")?.iter()? {
        let item = item?;
        let mut pair = item.iter()?;
        let frame = pair.next().transpose()?
            .or_value_error("not enough values to unpack (expected 2, got 0)")?;
        let recipe = pair.next().transpose()?
            .or_value_error("not enough values to unpack (expected 2, got 1)")?;
        reject_if!(pair.next().transpose()?.is_some() =>
            PyValueError::new_err("too many values to unpack (expected 2)"));
        let owned = if native {
            copier.keep_alive.borrow_mut().clear();
            // A fresh memo for every frame is part of the snapshot contract.
            copier.clone_value(&recipe, &PyDict::new_bound(py), 0)?
        } else {
            // Match the Python comprehension, including a hook replacing
            // copy.deepcopy for a later recipe. Preflight executes no hooks.
            copy_module.getattr("deepcopy")?.call1((&recipe,))?
        };
        result.set_item(frame, owned)?;
    }
    select_value!(return_preflight => Ok((result, native).into_py(py)); otherwise Ok(result.into()))
}

use super::*;

// Borrow Python bytes on the hot path; retain the previous Vec<u8> extraction
// for every other accepted input, including sequences of byte integers.
fn key_bytes<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<std::borrow::Cow<'a, [u8]>> {
    select_value!(let Ok(bytes) = value.downcast::<PyBytes>() =>
        Ok(std::borrow::Cow::Borrowed(bytes.as_bytes()));
        otherwise Ok(std::borrow::Cow::Owned(value.extract::<Vec<u8>>()?)))
}

// Unlike the existing pass-key inputs, these payloads used Vec<u8>
// extraction. A bytes subclass can override iteration and must keep it.
fn payload_bytes<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<std::borrow::Cow<'a, [u8]>> {
    match value.downcast_exact::<PyBytes>() {
        Ok(bytes) => Ok(std::borrow::Cow::Borrowed(bytes.as_bytes())),
        Err(_) => Ok(std::borrow::Cow::Owned(value.extract::<Vec<u8>>()?)),
    }
}

#[pyfunction]
pub(crate) fn anamnesis_leaf_key(content: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(crate::core::anamnesis::leaf_key(&payload_bytes(content)?).to_hex())
}

#[pyfunction]
pub(crate) fn anamnesis_pass_key(
    label: &str,
    pipeline_descriptor: &Bound<'_, PyAny>,
    uniform_bytes: &Bound<'_, PyAny>,
    input_keys: Vec<(String, String)>,
    capability_fingerprint: &Bound<'_, PyAny>,
    engine_fingerprint: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let pipeline_descriptor = key_bytes(pipeline_descriptor)?;
    let uniform_bytes = key_bytes(uniform_bytes)?;
    let capability_fingerprint = key_bytes(capability_fingerprint)?;
    let engine_fingerprint = key_bytes(engine_fingerprint)?;
    let inputs =
        crate::util::map_collect::<_, _, PyResult<Vec<_>>>(input_keys.iter(), |(binding, value)| {
            crate::core::anamnesis::PassKey::from_hex(value)
                .map(|key| crate::core::anamnesis::InputKey::new(binding, key))
                .map_err(PyValueError::new_err)
        })?;
    Ok(crate::core::anamnesis::key::pass_key_only(
        label,
        &pipeline_descriptor,
        &uniform_bytes,
        &inputs,
        &capability_fingerprint,
        &engine_fingerprint,
    )
    .to_hex())
}

#[pyfunction]
pub(crate) fn anamnesis_engine_fingerprint() -> PyResult<String> {
    serde_json::to_string(&crate::core::anamnesis::EngineFingerprint::current())
        .map_err(runtime_error)
}

#[pyfunction]
pub(crate) fn anamnesis_store_verify(
    py: Python<'_>,
    root: std::path::PathBuf,
    max_bytes: u64,
) -> PyResult<PyObject> {
    let store = crate::core::anamnesis::ContentStore::new(root, max_bytes.max(1), true)
        .map_err(runtime_error)?;
    let report = store.verify().map_err(runtime_error)?;
    let result = PyDict::new_bound(py);
    set_dict_fields!(result, report; valid, quarantined, bytes_checked);
    Ok(result.into())
}

#[pyfunction]
pub(crate) fn anamnesis_store_gc(root: std::path::PathBuf, max_bytes: u64) -> PyResult<u64> {
    let store = crate::core::anamnesis::ContentStore::new(&root, u64::MAX, false)
        .map_err(runtime_error)?;
    store.gc(max_bytes).map_err(runtime_error)
}

#[pyfunction]
pub(crate) fn anamnesis_store_put_leaf(
    root: std::path::PathBuf,
    blob: &Bound<'_, PyAny>,
    label: &str,
    max_bytes: u64,
) -> PyResult<String> {
    let blob = payload_bytes(blob)?;
    let store = crate::core::anamnesis::ContentStore::new(root, max_bytes.max(1), true)
        .map_err(runtime_error)?;
    let key = crate::core::anamnesis::leaf_key(&blob);
    store
        .put_leaf(key, &blob, label).map_err(runtime_error)?;
    Ok(key.to_hex())
}

#[pyfunction]
pub(crate) fn anamnesis_store_get(
    py: Python<'_>,
    root: std::path::PathBuf,
    key: &str,
    max_bytes: u64,
) -> PyResult<Option<PyObject>> {
    let key = crate::core::anamnesis::PassKey::from_hex(key).map_err(PyValueError::new_err)?;
    let store = crate::core::anamnesis::ContentStore::new(root, max_bytes.max(1), true)
        .map_err(runtime_error)?;
    Ok(store.get(key).map_err(runtime_error)?
        .map(|(blob, _)| PyBytes::new_bound(py, &blob).into()))
}

#[pyfunction]
pub(crate) fn anamnesis_restore_rgba8(
    py: Python<'_>,
    blob: &Bound<'_, PyAny>,
    width: u32,
    height: u32,
) -> PyResult<PyObject> {
    let blob = payload_bytes(blob)?;
    reject_if!(width == 0 || height == 0 || blob.len() != width as usize * height as usize * 4 =>
        PyValueError::new_err("ANAMNESIS RGBA8 restore requires width*height*4 tightly packed bytes"));
    let ctx = crate::core::gpu::try_ctx_generation()?;
    let texture = ctx.device.as_ref().tracked_transfer_texture(
        "anamnesis.portable.restore.rgba8", [width, height], wgpu::TextureFormat::Rgba8Unorm,
    )?;
    ctx.queue.write_image_2d(&texture, &blob, width * 4, width, height);
    let restored = crate::read_texture_tight(
        ctx.device.as_ref(),
        ctx.queue.as_ref(),
        &texture,
        (width, height),
        wgpu::TextureFormat::Rgba8Unorm,
    ).map_err(runtime_error)?;
    Ok(PyBytes::new_bound(py, &restored).into())
}

// This digest is an in-process memo key, not a content-store format.
fn plain_digest(py: Python<'_>, root: &Bound<'_, PyAny>) -> PyResult<Option<[u8; 32]>> {
    use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let mut pending = vec![root.clone()];
    let mut seen = std::collections::HashSet::new();
    while let Some(value) = pending.pop() {
        let kind = value.get_type();
        if value.is_none() {
            hash.update(b"n");
        } else if kind.is(&py.get_type_bound::<PyBool>()) {
            hash.update([b'b', u8::from(value.is_truthy()?)]);
        } else if kind.is(&py.get_type_bound::<PyFloat>()) {
            hash.update(b"f");
            hash.update(value.extract::<f64>()?.to_bits().to_le_bytes());
        } else if kind.is(&py.get_type_bound::<PyInt>())
            || kind.is(&py.get_type_bound::<PyString>())
        {
            let integer = kind.is(&py.get_type_bound::<PyInt>());
            let string = select_value! {
                integer => value_or!(value.str(), string, _ => return Ok(None));
                otherwise value.downcast::<PyString>()?.clone(),
            };
            let_or!(Ok(text) = string.to_str() => return Ok(None));
            hash.update(if integer { b"i" } else { b"s" });
            hash.update((text.len() as u64).to_le_bytes());
            hash.update(text.as_bytes());
        } else if kind.is(&py.get_type_bound::<PyDict>()) {
            let mapping = value.downcast::<PyDict>()?;
            return_if!(!mapping.is_empty() && !seen.insert(value.as_ptr() as usize) => Ok(None));
            hash.update(b"d");
            hash.update((mapping.len() as u64).to_le_bytes());
            let mut entries = Vec::new();
            for (key, child) in mapping.iter() {
                return_if!(!key.get_type().is(&py.get_type_bound::<PyString>()) => Ok(None));
                let_or!(Ok(text) = key.extract::<String>() => return Ok(None));
                entries.push((text, key, child));
            }
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            for (_, key, child) in entries.into_iter().rev() {
                push_each!(pending; child, key);
            }
        } else if kind.is(&py.get_type_bound::<PyList>())
            || kind.is(&py.get_type_bound::<PyTuple>())
        {
            let length = value.len()?;
            return_if!(length != 0 && !seen.insert(value.as_ptr() as usize) => Ok(None));
            hash.update(select_value!(kind.is(&py.get_type_bound::<PyList>()) =>
                b"l"; otherwise b"t"));
            hash.update((length as u64).to_le_bytes());
            push_each! { pending, for index in (0..length).rev() => value.get_item(index)? }
        } else {
            return Ok(None); // No repr, comparison, conversion or user callbacks.
        }
    }
    Ok(Some(hash.finalize().into()))
}

#[pyfunction]
#[pyo3(signature = (value, guard=None))]
fn _anamnesis_plain_key(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    guard: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<PyObject>> {
    let_or!(Some(key) = plain_digest(py, value)? => return Ok(None));
    if let Some(guard) = guard {
        return_if!(plain_digest(py, guard)?.is_none() => Ok(None));
    }
    Ok(Some(PyBytes::new_bound(py, &key).into()))
}

/// Batch the existing size/mtime checks without per-entry Python/GIL overhead.
#[pyfunction]
fn _anamnesis_entry_signatures(
    py: Python<'_>,
    paths: Vec<std::path::PathBuf>,
) -> Vec<Option<(u64, u128, u64, u128)>> {
    py.allow_threads(|| {
        paths
            .into_iter()
            .map(|path| {
                let mut blob = None;
                let mut meta = None;
                for entry in std::fs::read_dir(path).ok()? {
                    let entry = entry.ok()?;
                    let name = entry.file_name();
                    if name == "blob" || name == "meta.json" {
                        let info = if entry.file_type().ok()?.is_symlink() {
                            // Match Python's DirEntry.stat() link-following policy.
                            std::fs::metadata(entry.path()).ok()?
                        } else {
                            entry.metadata().ok()?
                        };
                        let stamp = info
                            .modified()
                            .ok()?
                            .duration_since(std::time::UNIX_EPOCH)
                            .ok()?
                            .as_nanos();
                        let signature = (info.len(), stamp);
                        apply_if!(name == "blob" =>
                            blob = Some(signature); otherwise meta = Some(signature));
                    }
                }
                let (blob, meta) = (blob?, meta?);
                Some((blob.0, blob.1, meta.0, meta.1))
            })
            .collect()
    })
}

/// Initialize the ordinary device while Python prepares its owned scene.
/// The caller's sequence timer includes submission and joining this work.
#[pyfunction]
fn _anamnesis_prepare_context(py: Python<'_>) -> PyResult<()> {
    py.allow_threads(|| crate::core::gpu::try_ctx_generation().map(|_| ()))?;
    Ok(())
}

#[pyclass(module = "forge3d._forge3d", name = "_AnamnesisPackedSnapshot")]
struct PyPackedReadSnapshot {
    inner: crate::core::anamnesis::store::PackedReadSnapshot,
    data: Py<PyBytes>,
}

#[pymethods]
impl PyPackedReadSnapshot {
    fn verify(&self, py: Python<'_>, keys: Vec<String>) -> PyResult<Py<PyDict>> {
        let keys = crate::util::map_collect::<_, _, PyResult<Vec<_>>>(keys.iter(), |key| {
            crate::core::anamnesis::PassKey::from_hex(key).map_err(PyValueError::new_err)
        })?;
        let data = self.data.bind(py).as_bytes();
        let verified = py.allow_threads(|| self.inner.verify(&keys, data));
        let result = PyDict::new_bound(py);
        for (key, blob) in verified {
            apply_if!(let Some(blob) = blob =>
                result.set_item(key, PyBytes::new_bound(py, blob))?;
                otherwise result.set_item(key, py.None())?);
        }
        Ok(result.unbind())
    }
}

#[pyfunction]
fn _anamnesis_packed_snapshot(
    py: Python<'_>,
    index: &Bound<'_, PyBytes>,
    data: &Bound<'_, PyBytes>,
) -> PyResult<PyPackedReadSnapshot> {
    let index = index.as_bytes();
    let inner = py
        .allow_threads(|| crate::core::anamnesis::store::PackedReadSnapshot::from_index(index))
        .map_err(value_error)?;
    Ok(PyPackedReadSnapshot {
        inner,
        data: data.clone().unbind(),
    })
}

#[pyfunction]
#[pyo3(signature = (width, height, *, linear_light = false))]
fn _anamnesis_prepare_label_scene(
    py: Python<'_>,
    width: u32,
    height: u32,
    linear_light: bool,
) -> PyResult<crate::scene::label_compositor::LabelCompositor> {
    reject_if!(width == 0 || height == 0 =>
        PyValueError::new_err("label compositor dimensions must be non-zero"));
    py.allow_threads(|| crate::scene::label_compositor::LabelCompositor::new(width, height, linear_light))
}

pub(super) fn register_anamnesis_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_anamnesis_prepare_context, m)?)?;
    m.add_function(wrap_pyfunction!(_anamnesis_prepare_label_scene, m)?)?;
    m.add_function(wrap_pyfunction!(_anamnesis_packed_snapshot, m)?)?;
    m.add_class::<PyPackedReadSnapshot>()?;
    add_functions! { m;
        _anamnesis_plain_key, _anamnesis_entry_signatures, _anamnesis_snapshot_recipes,
        anamnesis_leaf_key, anamnesis_pass_key, anamnesis_engine_fingerprint,
        anamnesis_store_verify, anamnesis_store_gc, anamnesis_store_put_leaf, anamnesis_store_get,
        anamnesis_restore_rgba8,
    }
    Ok(())
}
