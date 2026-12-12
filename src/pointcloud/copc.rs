//! COPC (Cloud Optimized Point Cloud) format support

use crate::util::{bytes_at, get_u16, get_u32, get_u64};
use std::{collections::HashMap, io::{Read, Seek, SeekFrom}, path::Path};

use glam::DVec3;

use super::copc_decode::decode_chunk;
use super::error::{PointCloudError, PointCloudResult};
use super::octree::{child_nodes, OctreeBounds, OctreeKey, OctreeNode};

/// COPC file header info
#[derive(Debug, Clone)]
pub struct CopcHeader {
    pub point_count: u64,
    pub point_format: u8,
    pub point_record_length: u16,
    pub scale: [f64; 3],
    pub offset: [f64; 3],
    pub min_bounds: [f64; 3],
    pub max_bounds: [f64; 3],
    /// Number of VLRs in the file
    pub num_vlrs: u32,
}

/// COPC-specific info from VLR
#[derive(Debug, Clone)]
pub struct CopcInfo {
    pub center: [f64; 3],
    pub halfsize: f64,
    pub spacing: f64,
    pub root_hier_offset: u64,
    pub root_hier_size: u64,
    pub gpstime_minimum: f64,
    pub gpstime_maximum: f64,
}

/// Decoded point data
#[derive(Debug)]
pub struct PointData {
    pub positions: Vec<f64>,
    pub colors: Option<Vec<u8>>,
    pub intensities: Option<Vec<u16>>,
    pub classifications: Option<Vec<u8>>,
}

/// Result of scanning all VLRs in a COPC file
struct VlrScanResult {
    copc_info: CopcInfo,
    laz_vlr_data: Option<Vec<u8>>,
}

/// COPC dataset handle
pub struct CopcDataset {
    path: std::path::PathBuf,
    pub header: CopcHeader,
    pub info: CopcInfo,
    hierarchy: HashMap<OctreeKey, HierarchyEntry>,
    root_bounds: OctreeBounds,
    /// Raw bytes of the LAZ VLR record data, needed for decompression
    laz_vlr_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct HierarchyEntry {
    offset: u64,
    byte_size: u32,
    point_count: u32,
}

impl CopcDataset {
    /// Open a COPC file
    pub fn open<P: AsRef<Path>>(path: P) -> PointCloudResult<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = std::fs::File::open(&path)?;

        let header = read_las_header(&mut file)?;
        let vlr_result = read_all_vlrs(&mut file, &header)?;

        let info = vlr_result.copc_info;
        let center = DVec3::from_array(info.center);
        let root_bounds = OctreeBounds::new(center - info.halfsize, center + info.halfsize);

        let mut dataset = Self {
            path,
            header,
            info,
            hierarchy: HashMap::new(),
            root_bounds,
            laz_vlr_data: vlr_result.laz_vlr_data,
        };

        dataset.load_root_hierarchy()?;
        Ok(dataset)
    }

    /// Whether the dataset contains a LAZ VLR (compressed point data)
    pub fn has_laz_vlr(&self) -> bool {
        self.laz_vlr_data.is_some()
    }

    fn read_block(&self, offset: u64, size: usize) -> PointCloudResult<Vec<u8>> {
        let mut file = std::fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; size];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn load_root_hierarchy(&mut self) -> PointCloudResult<()> {
        let data = self.read_block(
            self.info.root_hier_offset,
            self.info.root_hier_size as usize,
        )?;
        for entry in data.chunks_exact(32) {
            let integer = |at: usize| i32::from_le_bytes(bytes_at(entry, at));
            let d = integer(0);
            let x = integer(4);
            let y = integer(8);
            let z = integer(12);
            let file_offset = get_u64(entry, 16);
            let byte_size = integer(24);
            let point_count = integer(28);

            if d >= 0 && point_count > 0 {
                let key = OctreeKey::new(d as u32, x as u32, y as u32, z as u32);
                self.hierarchy.insert(
                    key,
                    HierarchyEntry {
                        offset: file_offset,
                        byte_size: byte_size as u32,
                        point_count: point_count as u32,
                    },
                );
            }
        }
        Ok(())
    }

    /// Get root node
    pub fn root_node(&self) -> OctreeNode {
        let key = OctreeKey::root();
        let entry = self.hierarchy.get(&key);
        let point_count = entry.map_or(0, |e| e.point_count as u64);
        OctreeNode::new(key, self.root_bounds, point_count)
    }

    /// Get child nodes for a key
    pub fn children(&self, key: &OctreeKey) -> Vec<OctreeNode> {
        child_nodes(key, self.root_bounds, &self.hierarchy, |entry| {
            u64::from(entry.point_count)
        })
    }

    /// Every octree node that holds points, with its cell bounds. Unlike a
    /// `children` walk this also reaches nodes whose ancestors are empty.
    pub fn nodes(&self) -> Vec<OctreeNode> {
        crate::util::map_collect(self.hierarchy.iter(), |(key, entry)| {
            OctreeNode::new(
                key.clone(),
                self.root_bounds.for_key(key),
                entry.point_count as u64,
            )
        })
    }

    /// Read points for a node
    pub fn read_points(&self, key: &OctreeKey) -> PointCloudResult<PointData> {
        let entry = self
            .hierarchy
            .get(key)
            .ok_or_else(|| PointCloudError::InvalidCopc("Node not in hierarchy".into()))?;

        let chunk_data = self.read_block(entry.offset, entry.byte_size as usize)?;
        decode_chunk(
            &chunk_data,
            entry.point_count,
            &self.header,
            &self.laz_vlr_data,
        )
    }

    pub fn node_count(&self) -> usize {
        self.hierarchy.len()
    }
    pub fn total_points(&self) -> u64 {
        self.header.point_count
    }
    field_getters! {
        pub fn bounds(&self) -> OctreeBounds = root_bounds;

        /// Parsed LAS 1.4 public header of the file.
        pub fn header(&self) -> &CopcHeader = &header;
    }
}

// ---------------------------------------------------------------------------
// Header & VLR reading
// ---------------------------------------------------------------------------

fn f64_at(data: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(bytes_at(data, at))
}

fn triple_at(data: &[u8], at: usize) -> [f64; 3] {
    [at, at + 8, at + 16].map(|i| f64_at(data, i))
}

fn read_las_header<R: Read + Seek>(reader: &mut R) -> PointCloudResult<CopcHeader> {
    let mut buf = [0u8; 375];
    reader.read_exact(&mut buf)?;

    reject_if!(&buf[0..4] != b"LASF" => PointCloudError::InvalidCopc("Not a LAS file".into()));

    Ok(CopcHeader {
        num_vlrs: get_u32(&buf, 100),
        point_format: buf[104],
        point_record_length: get_u16(&buf, 105),
        point_count: get_u64(&buf, 247),
        scale: triple_at(&buf, 131),
        offset: triple_at(&buf, 155),
        // LAS 1.4 interleaves each axis's maximum and minimum.
        max_bounds: [179, 195, 211].map(|at| f64_at(&buf, at)),
        min_bounds: [187, 203, 219].map(|at| f64_at(&buf, at)),
    })
}

/// Scan all VLRs, extracting the COPC info VLR and (optionally) the LAZ VLR.
fn read_all_vlrs<R: Read + Seek>(
    reader: &mut R,
    header: &CopcHeader,
) -> PointCloudResult<VlrScanResult> {
    reader.seek(SeekFrom::Start(375))?;

    let mut copc_info: Option<CopcInfo> = None;
    let mut laz_vlr_data: Option<Vec<u8>> = None;

    for _ in 0..header.num_vlrs {
        let mut vlr_header = [0u8; 54];
        reader.read_exact(&mut vlr_header)?;

        let user_id = std::str::from_utf8(&vlr_header[2..18])
            .unwrap_or("")
            .trim_end_matches('\0');
        let record_id = get_u16(&vlr_header, 18);
        let content_size = get_u16(&vlr_header, 20) as usize;

        let mut content = vec![0u8; content_size];
        reader.read_exact(&mut content)?;

        if user_id == "copc" && record_id == 1 && copc_info.is_none() {
            copc_info = Some(parse_copc_info(&content)?);
        } else if user_id == "laszip encoded" && record_id == 22204 {
            laz_vlr_data = Some(content);
        }
    }

    let copc_info =
        copc_info.ok_or_else(|| PointCloudError::InvalidCopc("Missing COPC VLR".into()))?;

    Ok(VlrScanResult {
        copc_info,
        laz_vlr_data,
    })
}

fn parse_copc_info(content: &[u8]) -> PointCloudResult<CopcInfo> {
    reject_if!(content.len() < 72 =>
        PointCloudError::InvalidCopc(format!("COPC VLR too short: {} bytes (need 72)", content.len(),)));
    Ok(CopcInfo {
        center: triple_at(content, 0),
        halfsize: f64_at(content, 24),
        spacing: f64_at(content, 32),
        root_hier_offset: get_u64(content, 40),
        root_hier_size: get_u64(content, 48),
        gpstime_minimum: f64_at(content, 56),
        gpstime_maximum: f64_at(content, 64),
    })
}

#[cfg(test)]
mod header_bounds_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn las14_bounds_are_read_from_their_specified_offsets() {
        // LAS 1.4 public header: max X @179, min X @187, max Y @195,
        // min Y @203, max Z @211, min Z @219.
        let mut buf = vec![0u8; 375];
        buf[0..4].copy_from_slice(b"LASF");
        for (at, v) in [
            (179, 11.0f64),
            (187, 1.0),
            (195, 22.0),
            (203, 2.0),
            (211, 33.0),
            (219, 3.0),
        ] {
            buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        let header = read_las_header(&mut Cursor::new(buf)).unwrap();
        assert_eq!(header.max_bounds, [11.0, 22.0, 33.0]);
        assert_eq!(header.min_bounds, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn fixture_header_bounds_enclose_exactly_the_decoded_points() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/splat_fusion/swath.copc.laz");
        let dataset = CopcDataset::open(&path).unwrap();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for node in dataset.nodes() {
            let data = dataset.read_points(&node.key).unwrap();
            for p in data.positions.chunks_exact(3) {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
        let header = dataset.header();
        for a in 0..3 {
            assert!(
                (header.min_bounds[a] - lo[a]).abs() <= 1e-3,
                "min axis {a}: {} vs {}",
                header.min_bounds[a],
                lo[a]
            );
            assert!(
                (header.max_bounds[a] - hi[a]).abs() <= 1e-3,
                "max axis {a}: {} vs {}",
                header.max_bounds[a],
                hi[a]
            );
        }
    }
}
