use std::fs::{self, File};
use std::{io::Write, path::{Component, Path, PathBuf}};
#[cfg(feature = "gis-remote")]
use std::time::Duration;

use crate::core::provenance::sha256_hex;
use crate::gis::{error::{GisError, GisResult}, types::RasterWarning};

#[derive(Debug, Clone)]
pub struct RemoteDatasetInfo {
    pub url: String,
    pub cache_path: Option<PathBuf>,
    pub status: String,
    pub content_type: Option<String>,
    pub byte_size: u64,
    pub checksum: String,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub from_cache: bool,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone)]
struct HttpResponse {
    body: Vec<u8>,
    content_type: Option<String>,
    etag: Option<String>,
    last_modified: Option<String>,
}

pub(crate) fn is_remote_url(value: &str) -> bool {
    value.starts_with("http://") || value.starts_with("https://")
}

pub(crate) fn ensure_remote_url(value: &str) -> GisResult<()> {
    result_if!(
        is_remote_url(value) => (),
        GisError::InvalidArgument(
            "unsupported_scheme: only http and https URLs are supported".to_string(),
        ),
    )
}

pub fn cache_key(url: &str) -> String {
    sha256_hex(url.as_bytes())
}

pub fn fetch_remote_geodata(
    url: &str,
    cache_dir: Option<&Path>,
    timeout: Option<f64>,
    checksum: Option<&str>,
) -> GisResult<RemoteDatasetInfo> {
    fetch_remote_geodata_inner(url, cache_dir, timeout, checksum, true)
}

/// Fetch an explicit remote payload while retaining the bytes for an in-process
/// consumer such as the OSM or Terrarium adapters. This follows the same
/// validation, checksum, timeout, and cache policy as `fetch_remote_geodata`;
/// it is not a hidden default download surface.
pub(crate) fn fetch_remote_geodata_payload(
    url: &str,
    cache_dir: Option<&Path>,
    timeout: Option<f64>,
) -> GisResult<(Vec<u8>, RemoteDatasetInfo)> {
    ensure_remote_url(url)?;
    if let Some(path) = cache_dir.and_then(|dir| existing_cache_path_for_url(dir, url)) {
        let bytes = fs::read(&path)?;
        let info = info_from_cache(url, &path, "hit", Vec::new(), None)?;
        return Ok((bytes, info));
    }
    let response = http_get(url, timeout)?;
    validate_driver(url, response.content_type.as_deref())?;
    let digest = sha256_hex(&response.body);
    let cache_path =
        cache_dir.map(|dir| cache_path_for_url(dir, url, response.content_type.as_deref()));
    apply_if!(let Some(path) = cache_path.as_ref() => atomic_write(path, &response.body)?);
    let info = RemoteDatasetInfo {
        url: url.to_string(),
        cache_path,
        status: "fetched".to_string(),
        content_type: response.content_type,
        byte_size: response.body.len() as u64,
        checksum: format!("sha256:{digest}"),
        etag: response.etag,
        last_modified: response.last_modified,
        from_cache: false,
        warnings: Vec::new(),
    };
    Ok((response.body, info))
}

fn fetch_remote_geodata_inner(
    url: &str,
    cache_dir: Option<&Path>,
    timeout: Option<f64>,
    checksum: Option<&str>,
    allow_cache_hit: bool,
) -> GisResult<RemoteDatasetInfo> {
    ensure_remote_url(url)?;
    let existing_cache_path = cache_dir.and_then(|dir| existing_cache_path_for_url(dir, url));
    if allow_cache_hit {
        apply_if!(let Some(path) = existing_cache_path.as_ref() =>
            return info_from_cache(url, path, "hit", Vec::new(), checksum));
    }

    let response = value_or!(
        http_get(url, timeout), response, err => {
            if let Some(path) = existing_cache_path.as_ref().filter(|path| path.exists()) {
                return info_from_cache(
                    url,
                    path,
                    "stale",
                    vec![RasterWarning::new(
                        "cache_stale",
                        format!("cache_stale: using stale cache after fetch failed: {err}"),
                        Some("cache"),
                    )],
                    checksum,
                );
            }
            return Err(err);
        },
    );
    validate_driver(url, response.content_type.as_deref())?;
    let digest = sha256_hex(&response.body);
    validate_checksum(&digest, checksum)?;

    let cache_path =
        cache_dir.map(|dir| cache_path_for_url(dir, url, response.content_type.as_deref()));
    apply_if!(let Some(path) = cache_path.as_ref() => atomic_write(path, &response.body)?);

    Ok(RemoteDatasetInfo {
        url: url.to_string(),
        cache_path,
        status: "fetched".to_string(),
        content_type: response.content_type,
        byte_size: response.body.len() as u64,
        checksum: format!("sha256:{digest}"),
        etag: response.etag,
        last_modified: response.last_modified,
        from_cache: false,
        warnings: Vec::new(),
    })
}

pub fn fetch_remote_geodata_bytes(
    url: &str,
    body: Vec<u8>,
    content_type: Option<String>,
    cache_dir: Option<&Path>,
    checksum: Option<&str>,
) -> GisResult<RemoteDatasetInfo> {
    ensure_remote_url(url)?;
    validate_driver(url, content_type.as_deref())?;
    let digest = sha256_hex(&body);
    validate_checksum(&digest, checksum)?;
    let cache_path = cache_dir.map(|dir| cache_path_for_url(dir, url, content_type.as_deref()));
    apply_if!(let Some(path) = cache_path.as_ref() => atomic_write(path, &body)?);
    Ok(RemoteDatasetInfo {
        url: url.to_string(),
        cache_path,
        status: "fetched".to_string(),
        content_type,
        byte_size: body.len() as u64,
        checksum: format!("sha256:{digest}"),
        etag: None,
        last_modified: None,
        from_cache: false,
        warnings: Vec::new(),
    })
}

pub fn cache_geodata(
    key_or_url: &str,
    cache_dir: &Path,
    refresh: bool,
) -> GisResult<RemoteDatasetInfo> {
    if is_remote_url(key_or_url) {
        if let Some(path) = existing_cache_path_for_url(cache_dir, key_or_url) {
            return_if!(!refresh => info_from_cache(key_or_url, &path, "hit", Vec::new(), None));
        }
        return fetch_remote_geodata_inner(key_or_url, Some(cache_dir), None, None, !refresh);
    }
    let path = safe_key_path(cache_dir, key_or_url)?;
    reject_if!(!path.exists() =>
        GisError::InvalidRaster(format!("cache_miss: cached geodata key {key_or_url:?} was not found")));
    info_from_cache(key_or_url, &path, "hit", Vec::new(), None)
}

fn info_from_cache(
    url: &str,
    path: &Path,
    status: &str,
    warnings: Vec<RasterWarning>,
    checksum: Option<&str>,
) -> GisResult<RemoteDatasetInfo> {
    let bytes = fs::read(path)?;
    let digest = sha256_hex(&bytes);
    validate_checksum(&digest, checksum)?;
    validate_driver(path.to_string_lossy().as_ref(), None)?;
    Ok(RemoteDatasetInfo {
        url: url.to_string(),
        cache_path: Some(path.to_path_buf()),
        status: status.to_string(),
        content_type: content_type_from_path(path),
        byte_size: bytes.len() as u64,
        checksum: format!("sha256:{digest}"),
        etag: None,
        last_modified: None,
        from_cache: true,
        warnings,
    })
}

fn safe_key_path(cache_dir: &Path, key: &str) -> GisResult<PathBuf> {
    let key_path = Path::new(key);
    reject_if!(
        key_path.components().any(|part| {
                matches!(
                    part,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            }) =>
            GisError::invalid_argument("cache key must be relative and stay inside cache_dir"),
    );
    Ok(cache_dir.join(key_path))
}

fn cache_path_for_url(cache_dir: &Path, url: &str, content_type: Option<&str>) -> PathBuf {
    let ext = extension_for(url, content_type).unwrap_or("bin");
    cache_dir.join(format!("{}.{}", cache_key(url), ext))
}

fn existing_cache_path_for_url(cache_dir: &Path, url: &str) -> Option<PathBuf> {
    let preferred = cache_path_for_url(cache_dir, url, None);
    return_if!(preferred.exists() => Some(preferred));
    let key = cache_key(url);
    fs::read_dir(cache_dir)
        .ok()?
        .filter_map(Result::ok)
        // A server-selected extension may differ from the URL's. Check the
        // name from the directory listing before querying file metadata.
        .filter(|entry| Path::new(&entry.file_name()).file_stem() == Some(key.as_ref()))
        .map(|entry| entry.path())
        .find(|path| path.is_file())
}

fn extension_for(url_or_path: &str, content_type: Option<&str>) -> Option<&'static str> {
    let lower = url_or_path
        .split(['?', '#'])
        .next()
        .unwrap_or(url_or_path)
        .to_ascii_lowercase();
    return_if! {
        lower.ends_with(".geojson") => Some("geojson"),
        lower.ends_with(".json") => Some("json"),
        lower.ends_with(".tif") || lower.ends_with(".tiff") => Some("tif"),
        lower.ends_with(".png") => Some("png"),
    }
    let ct = content_type?
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "application/geo+json" | "application/geojson" => Some("geojson"),
        "application/json" => Some("json"),
        "image/tiff" | "image/geotiff" | "application/geotiff" => Some("tif"),
        "image/png" => Some("png"),
        _ => None,
    }
}

fn content_type_from_path(path: &Path) -> Option<String> {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
    {
        Some(ext) if ext == "geojson" => Some("application/geo+json".to_string()),
        Some(ext) if ext == "json" => Some("application/json".to_string()),
        Some(ext) if ext == "tif" || ext == "tiff" => Some("image/tiff".to_string()),
        Some(ext) if ext == "png" => Some("image/png".to_string()),
        _ => None,
    }
}

fn validate_driver(url: &str, content_type: Option<&str>) -> GisResult<()> {
    if let Some(content_type) = content_type {
        let media_type = content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        return_if! {
            matches!(
                    media_type.as_str(),
                    "application/geo+json"
                        | "application/geojson"
                        | "application/json"
                        | "image/tiff"
                        | "image/geotiff"
                        | "application/geotiff"
                        | "image/png"
                ) =>
                Ok(()),
            media_type == "application/octet-stream" && extension_for(url, None).is_some() => Ok(()),
        }
    } else if extension_for(url, None).is_some() {
        return Ok(());
    }
    Err(GisError::unsupported_driver(
        "remote geodata content type or extension is not supported",
    ))
}

fn validate_checksum(actual_hex: &str, expected: Option<&str>) -> GisResult<()> {
    let_or!(Some(expected) = expected => return Ok(()));
    let expected = expected.strip_prefix("sha256:").unwrap_or(expected);
    reject_if! {
        expected.len() != 64 || !expected.chars().all(|ch| ch.is_ascii_hexdigit()) =>
            GisError::invalid_argument("checksum must be sha256:<hex> or a 64-hex SHA-256"),
        !actual_hex.eq_ignore_ascii_case(expected) =>
            GisError::raster_message("checksum_mismatch: fetched bytes do not match expected SHA-256"),
    }
    Ok(())
}

fn atomic_write(path: &Path, data: &[u8]) -> GisResult<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

    apply_if!(let Some(parent) = path.parent() => fs::create_dir_all(parent)?);
    // Concurrent downloads can target the same cache entry. Exclusive creation
    // also protects a pending file left by a previous process with this PID.
    let (tmp, mut file) = loop {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!(".geodata-{}-{id}.tmp", std::process::id()));
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    };
    let written = file.write_all(data).and_then(|()| file.sync_all());
    drop(file);
    // A failed replacement must leave any previously published data intact.
    written.and_then(|()| fs::rename(&tmp, path)).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    if let Some(parent) = path.parent() {
        let _ = File::open(parent).and_then(|file| file.sync_all());
    }
    Ok(())
}

#[cfg(feature = "gis-remote")]
fn http_get(url: &str, timeout: Option<f64>) -> GisResult<HttpResponse> {
    let timeout = Duration::from_secs_f64(timeout.unwrap_or(30.0).max(0.001));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| GisError::InvalidRaster(format!("network_error: {err}")))?;
    runtime.block_on(async move {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|err| GisError::InvalidRaster(format!("network_error: {err}")))?;
        let response = client.get(url).send().await.map_err(|err| {
            select_value! {
                err.is_timeout() => GisError::InvalidRaster(format!("network_timeout: {err}"));
                otherwise GisError::InvalidRaster(format!("network_error: {err}")),
            }
        })?;
        let status = response.status();
        reject_if! {
            via GisError::InvalidRaster;
            status.as_u16() == 429 => "rate_limited: remote service returned HTTP 429".to_string(),
            !status.is_success() => format!("malformed_payload: remote service returned HTTP {status}"),
        }
        let headers = response.headers().clone();
        repeat_calls! {
            bind [method headers => get;
                then (
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_string)
                )
            ];
            content_type => (reqwest::header::CONTENT_TYPE),
            etag => (reqwest::header::ETAG),
            last_modified => (reqwest::header::LAST_MODIFIED),
        };
        let body = response
            .bytes()
            .await
            .map_err(|err| GisError::InvalidRaster(format!("malformed_payload: {err}")))?
            .to_vec();
        Ok(HttpResponse {
            body,
            content_type,
            etag,
            last_modified,
        })
    })
}

#[cfg(not(feature = "gis-remote"))]
fn http_get(_url: &str, _timeout: Option<f64>) -> GisResult<HttpResponse> {
    Err(GisError::backend_unavailable(
        "gis-remote feature required for remote fetch",
    ))
}

#[cfg(feature = "extension-module")]
pub use py::{cache_geodata_py, fetch_remote_geodata_py, fetch_vector_py};

#[cfg(feature = "extension-module")]
mod py {
    use std::path::{Path, PathBuf};

    use pyo3::prelude::*;
    use pyo3::{types::{PyAny, PyDict, PyDictMethods}, IntoPy};
    use serde_json::Value;

    use crate::gis::{error::GisError, py_json::{json_to_py, supplied_field, warnings_to_py}};
    use crate::gis::remote::{
        cache_geodata, fetch_remote_geodata, fetch_remote_geodata_bytes, is_remote_url,
        RemoteDatasetInfo,
    };
    use crate::gis::vector::{read_vector, VectorReadOptions};

    #[pyfunction(name = "fetch_remote_geodata", signature = (url, cache = None, timeout = None, checksum = None))]
    pub fn fetch_remote_geodata_py(
        py: Python<'_>,
        url: String,
        cache: Option<&Bound<'_, PyAny>>,
        timeout: Option<f64>,
        checksum: Option<String>,
    ) -> PyResult<PyObject> {
        let cache_dir = cache_dir_from_py(cache)?;
        let result = fetch_dataset(
            py, &url, cache, cache_dir.as_deref(), timeout, checksum.as_deref(),
        )?;
        remote_info_to_py(py, &result)
    }

    #[pyfunction(name = "cache_geodata", signature = (key_or_url, cache_dir, refresh = false))]
    pub fn cache_geodata_py(
        py: Python<'_>,
        key_or_url: String,
        cache_dir: String,
        refresh: bool,
    ) -> PyResult<PyObject> {
        let cache_dir = PathBuf::from(cache_dir);
        let result = py.allow_threads(|| cache_geodata(&key_or_url, &cache_dir, refresh))?;
        remote_info_to_py(py, &result)
    }

    #[pyfunction(name = "fetch_vector", signature = (url, cache = None))]
    pub fn fetch_vector_py(
        py: Python<'_>,
        url: String,
        cache: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        reject_if!(!is_remote_url(&url) =>
            GisError::argument_message("unsupported_scheme: only http and https URLs are supported")
            .into());
        let lower = url
            .split(['?', '#'])
            .next()
            .unwrap_or(&url)
            .to_ascii_lowercase();
        reject_if! {
            lower.ends_with(".gpkg") =>
                GisError::backend_unavailable("gdal-vector feature required for GPKG").into(),
            !(lower.ends_with(".geojson") || lower.ends_with(".json")) =>
                GisError::unsupported_driver("fetch_vector first pass supports GeoJSON URLs",).into(),
        }
        let cache_dir = cache_dir_from_py(cache)?.ok_or_else(|| {
            GisError::invalid_argument("fetch_vector requires an explicit cache directory")
        })?;
        let remote = fetch_dataset(py, &url, cache, Some(&cache_dir), None, None)?;
        let path = remote.cache_path.as_ref().ok_or_else(|| {
            GisError::raster_message("cache_miss: remote fetch did not produce a local cache path")
        })?;
        let vector = read_vector(
            path,
            record_fields!(VectorReadOptions; (value None; layer, columns, bbox, limit)),
        )?;
        let dict = PyDict::new_bound(py);
        dict.set_item("type", "FeatureCollection")?;
        dict.set_item("features", json_to_py(py, &Value::Array(vector.features))?)?;
        dict.set_item("info", vector.info.to_py_dict(py, false)?)?;
        dict.set_item("remote", remote_info_to_py(py, &remote)?)?;
        dict.set_item("warnings", warnings_to_py(py, &vector.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn fetch_dataset(
        py: Python<'_>,
        url: &str,
        cache: Option<&Bound<'_, PyAny>>,
        directory: Option<&Path>,
        timeout: Option<f64>,
        checksum: Option<&str>,
    ) -> PyResult<RemoteDatasetInfo> {
        Ok(if let Some((body, content_type)) = mock_response_from_py(cache)? {
            fetch_remote_geodata_bytes(url, body, content_type, directory, checksum)?
        } else {
            py.allow_threads(|| fetch_remote_geodata(url, directory, timeout, checksum))?
        })
    }

    fn cache_dir_from_py(cache: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PathBuf>> {
        let_or!(Some(cache) = cache.filter(|v| !v.is_none()) => return Ok(None));
        apply_if!(let Ok(path) = cache.extract::<String>() => return Ok(Some(PathBuf::from(path))));
        let dict = cache.downcast::<PyDict>().map_err(|_| {
            GisError::invalid_argument("cache must be None, a path, or a dict with cache_dir")
        })?;
        Ok(supplied_field::<String>(dict, "cache_dir")?.map(PathBuf::from))
    }

    fn mock_response_from_py(
        cache: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<(Vec<u8>, Option<String>)>> {
        let_or!(Some(cache) = cache.filter(|v| !v.is_none()) => return Ok(None));
        let_or! {
            Ok(dict) = cache.downcast::<PyDict>() => return Ok(None),
            Some(body) = dict.get_item("mock_body")? => return Ok(None),
        }
        let body = select_value!(let Ok(bytes) = body.extract::<Vec<u8>>() =>
            bytes; otherwise body.extract::<String>()?.into_bytes());
        let content_type = supplied_field(dict, "content_type")?;
        Ok(Some((body, content_type)))
    }

    pub(crate) fn remote_info_to_py(
        py: Python<'_>,
        info: &RemoteDatasetInfo,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; items
            "url" => info.url.clone(),
            "cache_path" => info.cache_path
                .as_ref()
                .map(|path| path.to_string_lossy().to_string()),
        );
        set_dict_fields!(dict, ref info;
            status, content_type, byte_size, checksum, etag, last_modified, from_cache,
        );
        dict.set_item("warnings", warnings_to_py(py, &info.warnings)?)?;
        Ok(dict.into_py(py))
    }

}
