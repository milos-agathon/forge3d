//! COPC (Cloud Optimized Point Cloud) format support

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use glam::DVec3;

use super::copc_decode::decode_chunk;
use super::error::{PointCloudError, PointCloudResult};
use super::octree::{OctreeBounds, OctreeKey, OctreeNode};
use super::PointData;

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

/// Result of scanning all VLRs in a COPC file
struct VlrScanResult {
    copc_info: CopcInfo,
    laz_vlr_data: Option<Vec<u8>>,
}

/// COPC dataset handle
pub struct CopcDataset {
    pub(super) id: usize,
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
        let root_bounds = OctreeBounds::new(
            DVec3::new(
                info.center[0] - info.halfsize,
                info.center[1] - info.halfsize,
                info.center[2] - info.halfsize,
            ),
            DVec3::new(
                info.center[0] + info.halfsize,
                info.center[1] + info.halfsize,
                info.center[2] + info.halfsize,
            ),
        );

        let mut dataset = Self {
            id: super::next_dataset_id(),
            path,
            header,
            info,
            hierarchy: HashMap::new(),
            root_bounds,
            laz_vlr_data: vlr_result.laz_vlr_data,
        };

        dataset.load_hierarchy(&mut file)?;
        Ok(dataset)
    }

    /// Whether the dataset contains a LAZ VLR (compressed point data)
    pub fn has_laz_vlr(&self) -> bool {
        self.laz_vlr_data.is_some()
    }

    fn load_hierarchy(&mut self, file: &mut std::fs::File) -> PointCloudResult<()> {
        let length = file.metadata()?.len();
        let mut pending = vec![(self.info.root_hier_offset, self.info.root_hier_size)];
        let mut visited = HashSet::new();
        let invalid = |reason: &str| PointCloudError::InvalidCopc(reason.into());
        while let Some((start, size)) = pending.pop() {
            if size == 0 || size % 32 != 0 || start > length || size > length - start {
                return Err(invalid("Invalid COPC hierarchy page extent"));
            }
            if !visited.insert(start) {
                return Err(invalid("Duplicate or cyclic COPC hierarchy page"));
            }
            file.seek(SeekFrom::Start(start))?;
            let mut page = std::io::BufReader::new(file.take(size));
            for _ in 0..size / 32 {
                let mut entry = [0; 32];
                page.read_exact(&mut entry)?;
                let word = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap());
                let key = OctreeKey::new(word(0), word(4), word(8), word(12));
                let offset = u64::from_le_bytes(entry[16..24].try_into().unwrap());
                let byte_size = word(24);
                let count = word(28) as i32;
                if key.depth > 31
                    || key.x.max(key.y).max(key.z) >= 1u32 << key.depth
                    || byte_size > i32::MAX as u32
                    || count < -1
                    || offset > length
                    || u64::from(byte_size) > length - offset
                {
                    return Err(invalid("Invalid COPC hierarchy entry"));
                }
                if count == -1 {
                    pending.push((offset, u64::from(byte_size)));
                } else {
                    // Empty nodes still link the parent to populated descendants.
                    let node = HierarchyEntry {
                        offset,
                        byte_size,
                        point_count: count as u32,
                    };
                    if self.hierarchy.insert(key, node).is_some() {
                        return Err(invalid("Duplicate COPC hierarchy node"));
                    }
                }
            }
        }
        Ok(())
    }

    fn node(&self, key: OctreeKey) -> OctreeNode {
        let count = self
            .hierarchy
            .get(&key)
            .map_or(0, |entry| entry.point_count);
        let mut node = OctreeNode::new(
            key.clone(),
            self.root_bounds.for_key(&key),
            u64::from(count),
        );
        node.spacing = (self.info.spacing / 2f64.powi(key.depth as i32)) as f32;
        node.children = key.children_in(&self.hierarchy).collect();
        node
    }

    /// Get root node.
    pub fn root_node(&self) -> OctreeNode {
        self.node(OctreeKey::root())
    }

    /// Get child nodes for a key.
    pub fn children(&self, key: &OctreeKey) -> Vec<OctreeNode> {
        key.children_in(&self.hierarchy)
            .map(|child| self.node(child))
            .collect()
    }

    /// Every node holding points, including nodes with empty ancestors.
    pub fn nodes(&self) -> Vec<OctreeNode> {
        self.hierarchy
            .iter()
            .filter(|(_, entry)| entry.point_count > 0)
            .map(|(key, entry)| {
                OctreeNode::new(
                    key.clone(),
                    self.root_bounds.for_key(key),
                    u64::from(entry.point_count),
                )
            })
            .collect()
    }

    /// Read points for a node
    pub fn read_points(&self, key: &OctreeKey) -> PointCloudResult<PointData> {
        let entry = self
            .hierarchy
            .get(key)
            .ok_or_else(|| PointCloudError::InvalidCopc("Node not in hierarchy".into()))?;

        if entry.point_count == 0 {
            return Ok(PointData::default());
        }
        let mut file = std::fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(entry.offset))?;

        let mut chunk_data = vec![0u8; entry.byte_size as usize];
        file.read_exact(&mut chunk_data)?;

        decode_chunk(
            &chunk_data,
            entry.point_count,
            &self.header,
            self.laz_vlr_data.as_deref(),
        )
    }

    pub fn node_count(&self) -> usize {
        self.hierarchy.len()
    }
    pub fn total_points(&self) -> u64 {
        self.header.point_count
    }
    pub fn bounds(&self) -> OctreeBounds {
        self.root_bounds
    }

    /// Parsed LAS 1.4 public header of the file.
    pub fn header(&self) -> &CopcHeader {
        &self.header
    }
}

// ---------------------------------------------------------------------------
// Header & VLR reading
// ---------------------------------------------------------------------------

fn read_las_header<R: Read + Seek>(reader: &mut R) -> PointCloudResult<CopcHeader> {
    let mut buf = [0u8; 375];
    reader.read_exact(&mut buf)?;

    if &buf[0..4] != b"LASF" {
        return Err(PointCloudError::InvalidCopc("Not a LAS file".into()));
    }

    let num_vlrs = u32::from_le_bytes([buf[100], buf[101], buf[102], buf[103]]);
    let point_format = buf[104];
    let point_record_length = u16::from_le_bytes([buf[105], buf[106]]);
    let point_count = u64::from_le_bytes([
        buf[247], buf[248], buf[249], buf[250], buf[251], buf[252], buf[253], buf[254],
    ]);

    let scale = [
        f64::from_le_bytes(buf[131..139].try_into().unwrap()),
        f64::from_le_bytes(buf[139..147].try_into().unwrap()),
        f64::from_le_bytes(buf[147..155].try_into().unwrap()),
    ];
    let offset = [
        f64::from_le_bytes(buf[155..163].try_into().unwrap()),
        f64::from_le_bytes(buf[163..171].try_into().unwrap()),
        f64::from_le_bytes(buf[171..179].try_into().unwrap()),
    ];
    // LAS 1.4 public header: max X @179, min X @187, max Y @195, min Y @203,
    // max Z @211, min Z @219.
    let f = |at: usize| f64::from_le_bytes(buf[at..at + 8].try_into().unwrap());
    let max_bounds = [f(179), f(195), f(211)];
    let min_bounds = [f(187), f(203), f(219)];

    Ok(CopcHeader {
        point_count,
        point_format,
        point_record_length,
        scale,
        offset,
        min_bounds,
        max_bounds,
        num_vlrs,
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
        let record_id = u16::from_le_bytes([vlr_header[18], vlr_header[19]]);
        let content_size = u16::from_le_bytes([vlr_header[20], vlr_header[21]]) as usize;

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
    if content.len() < 72 {
        return Err(PointCloudError::InvalidCopc(format!(
            "COPC VLR too short: {} bytes (need 72)",
            content.len(),
        )));
    }
    Ok(CopcInfo {
        center: [
            f64::from_le_bytes(content[0..8].try_into().unwrap()),
            f64::from_le_bytes(content[8..16].try_into().unwrap()),
            f64::from_le_bytes(content[16..24].try_into().unwrap()),
        ],
        halfsize: f64::from_le_bytes(content[24..32].try_into().unwrap()),
        spacing: f64::from_le_bytes(content[32..40].try_into().unwrap()),
        root_hier_offset: u64::from_le_bytes(content[40..48].try_into().unwrap()),
        root_hier_size: u64::from_le_bytes(content[48..56].try_into().unwrap()),
        gpstime_minimum: f64::from_le_bytes(content[56..64].try_into().unwrap()),
        gpstime_maximum: f64::from_le_bytes(content[64..72].try_into().unwrap()),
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
