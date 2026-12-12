use super::AstroError;
use std::{io::{Cursor, Read}, sync::OnceLock};

pub(super) fn cached_asset<T>(
    cache: &'static OnceLock<Result<T, AstroError>>,
    initialize: impl FnOnce() -> Result<T, AstroError>,
) -> Result<&'static T, AstroError> {
    cache.get_or_init(initialize).as_ref().map_err(Clone::clone)
}

pub(super) struct AssetReader<'a> {
    cursor: Cursor<&'a [u8]>,
    filename: &'static str,
}

impl<'a> AssetReader<'a> {
    pub(super) fn new(
        data: &'a [u8],
        filename: &'static str,
        magic: &[u8; 8],
    ) -> Result<Self, AstroError> {
        let mut reader = Self {
            cursor: Cursor::new(data),
            filename,
        };
        reject_if!(&reader.read::<8>()? != magic => reader.invalid());
        Ok(reader)
    }

    pub(super) fn read<const N: usize>(&mut self) -> Result<[u8; N], AstroError> {
        let mut bytes = [0; N];
        self.cursor
            .read_exact(&mut bytes)
            .map_err(|_| self.invalid())?;
        Ok(bytes)
    }

    pub(super) fn finish(self) -> Result<(), AstroError> {
        reject_if!(self.cursor.position() != self.cursor.get_ref().len() as u64 => self.invalid());
        Ok(())
    }

    pub(super) fn invalid(&self) -> AstroError {
        AstroError::InvalidData(self.filename)
    }
}
