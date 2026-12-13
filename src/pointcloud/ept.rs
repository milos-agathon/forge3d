//! EPT (Entwine Point Tile) format support

use super::error::{PointCloudError, PointCloudResult};
use super::octree::{child_nodes, OctreeBounds, OctreeKey, OctreeNode};
use crate::util::{bytes_at, get_u16};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::{Path, PathBuf}};

/// EPT schema dimension
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EptDimension {
    pub name: String,
    #[serde(rename = "type")]
    pub dtype: String,
    pub size: u32,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub offset: Option<f64>,
}

/// EPT schema
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EptSchema(pub Vec<EptDimension>);

/// EPT dataset info from ept.json
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EptInfo {
    pub bounds: [f64; 6],
    #[serde(rename = "boundsConforming")]
    pub bounds_conforming: Option<[f64; 6]>,
    pub points: u64,
    pub schema: EptSchema,
    pub span: u32,
    #[serde(rename = "dataType")]
    pub data_type: String,
    #[serde(rename = "hierarchyType")]
    pub hierarchy_type: String,
    pub srs: Option<serde_json::Value>,
}

/// EPT dataset handle
pub struct EptDataset {
    base_path: PathBuf,
    pub info: EptInfo,
    hierarchy: HashMap<OctreeKey, u64>,
    root_bounds: OctreeBounds,
}

impl EptDataset {
    /// Open an EPT dataset from ept.json path
    pub fn open<P: AsRef<Path>>(path: P) -> PointCloudResult<Self> {
        let path = path.as_ref();
        let base_path = path.parent().unwrap_or(Path::new(".")).to_path_buf();

        let content = std::fs::read_to_string(path)?;
        let info: EptInfo = serde_json::from_str(&content)?;

        let root_bounds = OctreeBounds::new(
            DVec3::new(info.bounds[0], info.bounds[1], info.bounds[2]),
            DVec3::new(info.bounds[3], info.bounds[4], info.bounds[5]),
        );

        let mut dataset = Self {
            base_path,
            info,
            hierarchy: HashMap::new(),
            root_bounds,
        };

        dataset.load_hierarchy()?;
        Ok(dataset)
    }

    fn load_hierarchy(&mut self) -> PointCloudResult<()> {
        match self.info.hierarchy_type.as_str() {
            "json" | "gzip" => self.load_hierarchy_node(&OctreeKey::root()),
            _ => Err(PointCloudError::Unsupported(format!(
                "Hierarchy type: {}",
                self.info.hierarchy_type
            ))),
        }
    }

    fn load_hierarchy_node(&mut self, key: &OctreeKey) -> PointCloudResult<()> {
        let hier_path = self.hierarchy_path(key);

        return_if!(!hier_path.exists() => Ok(()));

        let content = std::fs::read_to_string(&hier_path)?;
        let hier: HashMap<String, i64> = serde_json::from_str(&content)?;

        for (key_str, point_count) in hier {
            if let Some(node_key) = OctreeKey::from_str(&key_str) {
                if point_count > 0 {
                    self.hierarchy.insert(node_key, point_count as u64);
                } else if point_count == -1 {
                    self.load_hierarchy_node(&node_key)?;
                }
            }
        }
        Ok(())
    }

    fn hierarchy_path(&self, key: &OctreeKey) -> PathBuf {
        self.base_path
            .join("ept-hierarchy")
            .join(format!("{}.json", key.to_string()))
    }

    fn data_path(&self, key: &OctreeKey) -> PathBuf {
        let ext = match self.info.data_type.as_str() {
            "laszip" => "laz",
            "zstandard" => "zst",
            _ => "bin",
        };
        self.base_path
            .join("ept-data")
            .join(format!("{}.{}", key.to_string(), ext))
    }

    /// Get root node
    pub fn root_node(&self) -> OctreeNode {
        let key = OctreeKey::root();
        let point_count = self.hierarchy.get(&key).copied().unwrap_or(0);
        OctreeNode::new(key, self.root_bounds, point_count).with_children(&self.hierarchy)
    }

    /// Get child nodes
    pub fn children(&self, key: &OctreeKey) -> Vec<OctreeNode> {
        child_nodes(key, self.root_bounds, &self.hierarchy, |count| *count)
    }

    /// Read points for a node
    pub fn read_points(&self, key: &OctreeKey) -> PointCloudResult<PointData> {
        let path = self.data_path(key);
        reject_if!(
            !path.exists() => PointCloudError::InvalidEpt(format!("Data file not found: {:?}", path))
        );

        let data = std::fs::read(&path)?;
        self.decode_points(&data)
    }

    fn decode_points(&self, data: &[u8]) -> PointCloudResult<PointData> {
        let schema = &self.info.schema.0;
        let record_size: usize = schema.iter().map(|d| d.size as usize).sum();
        let point_count = data.len() / record_size;

        let mut positions = Vec::with_capacity(point_count * 3);
        let mut colors = schema
            .iter()
            .any(|dim| dim.name == "Red")
            .then(|| Vec::with_capacity(point_count * 3));

        let mut offset_map: HashMap<&str, usize> = HashMap::new();
        let mut off = 0;
        for dim in schema {
            offset_map.insert(&dim.name, off);
            off += dim.size as usize;
        }

        let axes = ["X", "Y", "Z"].map(|name| {
            schema
                .iter()
                .find(|dim| dim.name == name)
                .map(|dim| (offset_map[name], dim))
        });
        let rgb = ["Red", "Green", "Blue"].map(|name| offset_map.get(name).copied().unwrap_or(0));
        for i in 0..point_count {
            let base = i * record_size;
            apply_if!(let [Some(x), Some(y), Some(z)] = axes =>
                positions.extend(
                    [x, y, z].map(|(offset, dim)| read_dim_value(&data[base + offset..], dim)),
                ));
            if let Some(cols) = &mut colors {
                for offset in rgb {
                    let at = base + offset;
                    cols.push((get_u16(data, at) >> 8) as u8);
                }
            }
        }

        Ok(PointData {
            positions,
            colors,
            intensities: None,
            classifications: None,
        })
    }

    pub fn node_count(&self) -> usize {
        self.hierarchy.len()
    }
    field_getters! {
        pub fn total_points(&self) -> u64 = info.points;
        pub fn bounds(&self) -> OctreeBounds = root_bounds;
    }
}

/// Decoded point data (shared with COPC)
#[derive(Debug)]
pub struct PointData {
    pub positions: Vec<f64>,
    pub colors: Option<Vec<u8>>,
    pub intensities: Option<Vec<u16>>,
    pub classifications: Option<Vec<u8>>,
}

fn read_dim_value(data: &[u8], dim: &EptDimension) -> f64 {
    let raw = match (dim.dtype.as_str(), dim.size) {
        ("signed", 4) => i32::from_le_bytes(bytes_at(data, 0)) as f64,
        ("unsigned", 4) => u32::from_le_bytes(bytes_at(data, 0)) as f64,
        ("float", 8) => f64::from_le_bytes(bytes_at(data, 0)),
        ("float", 4) => f32::from_le_bytes(bytes_at(data, 0)) as f64,
        _ => 0.0,
    };

    let scale = dim.scale.unwrap_or(1.0);
    let offset = dim.offset.unwrap_or(0.0);
    raw * scale + offset
}
