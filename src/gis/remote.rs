#[cfg(feature = "gis-remote")]
use std::time::Duration;
use std::{fs, path::{Component, Path, PathBuf}};

use crate::core::provenance::sha256_hex;
use crate::gis::{error::{GisError, GisResult}, types::RasterWarning};

pub(super) mod cache;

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
    fetch_remote_geodata_inner(url, cache_dir, timeout, checksum, true).map(|(_, info)| info)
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
    fetch_remote_geodata_inner(url, cache_dir, timeout, None, true)
}

fn fetch_remote_geodata_inner(
    url: &str,
    cache_dir: Option<&Path>,
    timeout: Option<f64>,
    checksum: Option<&str>,
    allow_cache_hit: bool,
) -> GisResult<(Vec<u8>, RemoteDatasetInfo)> {
    ensure_remote_url(url)?;
    let lookup = || match cache_dir {
        Some(dir) => cache::lookup(dir, url),
        None => Ok(None),
    };
    if allow_cache_hit {
        if let Some(path) = lookup()? {
            return cached_payload(url, &path, "hit", Vec::new(), checksum);
        }
    }

    let response = match http_get(url, timeout) {
        Ok(response) => response,
        Err(err) if !allow_cache_hit => {
            // A concurrent refresh may have changed the active format while
            // this request was in flight. Resolve it at the point of use.
            // Stale data is optional. If the directory is inaccessible or
            // unsettled, preserve the original error for HTTP retry policies.
            let Ok(Some(path)) = lookup() else {
                return Err(err);
            };
            let warning = RasterWarning::new(
                "cache_stale",
                format!("cache_stale: using stale cache after fetch failed: {err}"),
                Some("cache"),
            );
            return match cached_payload(url, &path, "stale", vec![warning], checksum) {
                // The selected body can disappear or be unreadable. Keep
                // checksum and driver errors for bodies we did read.
                Err(GisError::Io(_)) => Err(err),
                result => result,
            };
        }
        Err(err) => return Err(err),
    };
    store_response(url, response, cache_dir, checksum)
}

fn store_response(
    url: &str,
    response: HttpResponse,
    cache_dir: Option<&Path>,
    checksum: Option<&str>,
) -> GisResult<(Vec<u8>, RemoteDatasetInfo)> {
    validate_driver(url, response.content_type.as_deref())?;
    let digest = sha256_hex(&response.body);
    validate_checksum(&digest, checksum)?;
    let cache_path = cache_dir
        .map(|dir| cache::publish(dir, url, response.content_type.as_deref(), &response.body))
        .transpose()?;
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

pub fn fetch_remote_geodata_bytes(
    url: &str,
    body: Vec<u8>,
    content_type: Option<String>,
    cache_dir: Option<&Path>,
    checksum: Option<&str>,
) -> GisResult<RemoteDatasetInfo> {
    ensure_remote_url(url)?;
    let response = HttpResponse { body, content_type, etag: None, last_modified: None };
    store_response(url, response, cache_dir, checksum).map(|(_, info)| info)
}

pub fn cache_geodata(
    key_or_url: &str,
    cache_dir: &Path,
    refresh: bool,
) -> GisResult<RemoteDatasetInfo> {
    if is_remote_url(key_or_url) {
        return fetch_remote_geodata_inner(key_or_url, Some(cache_dir), None, None, !refresh)
            .map(|(_, info)| info);
    }
    let path = safe_key_path(cache_dir, key_or_url)?;
    reject_if!(!path.exists() =>
        GisError::InvalidRaster(format!("cache_miss: cached geodata key {key_or_url:?} was not found")));
    cached_payload(key_or_url, &path, "hit", Vec::new(), None).map(|(_, info)| info)
}

fn cached_payload(
    url: &str,
    path: &Path,
    status: &str,
    warnings: Vec<RasterWarning>,
    checksum: Option<&str>,
) -> GisResult<(Vec<u8>, RemoteDatasetInfo)> {
    let bytes = fs::read(path)?;
    let digest = sha256_hex(&bytes);
    validate_checksum(&digest, checksum)?;
    validate_driver(path.to_string_lossy().as_ref(), None)?;
    let info = RemoteDatasetInfo {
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
    };
    Ok((bytes, info))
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
        cache_geodata, ensure_remote_url, fetch_remote_geodata_inner, is_remote_url, store_response,
        HttpResponse, RemoteDatasetInfo,
    };
    use crate::gis::vector::{read_vector_bytes, VectorReadOptions};

    #[pyfunction(name = "fetch_remote_geodata", signature = (url, cache = None, timeout = None, checksum = None))]
    pub fn fetch_remote_geodata_py(
        py: Python<'_>,
        url: String,
        cache: Option<&Bound<'_, PyAny>>,
        timeout: Option<f64>,
        checksum: Option<String>,
    ) -> PyResult<PyObject> {
        let cache_dir = cache_dir_from_py(cache)?;
        let (_, result) = fetch_dataset(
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
        let (bytes, remote) = fetch_dataset(py, &url, cache, Some(&cache_dir), None, None)?;
        let path = remote.cache_path.as_ref().ok_or_else(|| {
            GisError::raster_message("cache_miss: remote fetch did not produce a local cache path")
        })?;
        // A second fetch can replace the cache path after our response was
        // hashed. Parse that response, including on a cache hit.
        let vector = read_vector_bytes(
            path,
            bytes,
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
    ) -> PyResult<(Vec<u8>, RemoteDatasetInfo)> {
        let mock = mock_response_from_py(cache)?;
        Ok(py.allow_threads(move || {
            if let Some((body, content_type)) = mock {
                ensure_remote_url(url)?;
                let response = HttpResponse { body, content_type, etag: None, last_modified: None };
                store_response(url, response, directory, checksum)
            } else {
                fetch_remote_geodata_inner(url, directory, timeout, checksum, true)
            }
        })?)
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
