//! IO module aggregating mesh import/export helpers.

pub mod gltf_read;
pub mod obj_read;
pub mod obj_write;
pub mod stl_write;

use std::{fs::{self, File}, io::{self, BufWriter}, path::{Path, PathBuf}};

use crate::{core::error::RenderError, geometry::MeshBuffers};

fn validate_export_indices(mesh: &MeshBuffers) -> Result<(), RenderError> {
    reject_if!(!mesh.indices.len().is_multiple_of(3) =>
        RenderError::render("export: indices must form complete triangles"));
    if let Some(&index) = mesh.indices.iter().find(|&&i| i as usize >= mesh.positions.len()) {
        return Err(RenderError::render(format_args!(
            "export: vertex index {index} out of bounds for {} positions",
            mesh.positions.len()
        )));
    }
    Ok(())
}

// Keep incomplete files on the destination volume until their writers finish.
pub(crate) struct OutputDirectory(PathBuf);

impl OutputDirectory {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }

    pub(crate) fn new(out: &Path) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = out.with_file_name(format!(".forge3d-write-{}-{id}", std::process::id()));
            if dir == out {
                continue;
            }
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Drop for OutputDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct StagedOutput {
    target: PathBuf,
    staging: Option<OutputDirectory>,
}

impl StagedOutput {
    pub(crate) fn open(path: &Path) -> io::Result<(Self, BufWriter<File>)> {
        let (target, prior) = match path.canonicalize() {
            Ok(target) => {
                let file = File::options().write(true).open(&target)?;
                let meta = file.metadata()?;
                if !meta.is_file() {
                    // Stream directly to devices such as /dev/full. Never rename over one.
                    return Ok((Self { target, staging: None }, BufWriter::new(file)));
                }
                (target, Some(meta.permissions()))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound && !path.is_symlink() => {
                (path.to_owned(), None)
            }
            Err(err) => return Err(err),
        };
        let dir = OutputDirectory::new(&target)?;
        let file = File::create(dir.path().join("data"))?;
        if let Some(permissions) = prior {
            file.set_permissions(permissions)?;
        }
        Ok((Self { target, staging: Some(dir) }, BufWriter::new(file)))
    }

    pub(crate) fn publish(self) -> io::Result<()> {
        if let Some(dir) = self.staging {
            fs::rename(dir.path().join("data"), self.target)?;
        }
        Ok(())
    }
}
