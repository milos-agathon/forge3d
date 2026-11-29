//! Bottom-up incremental scheduler over byte-addressable pass outputs.
//!
//! GPU integrations restore a cached blob into the declared output resource
//! before dependents execute. Barrier planning remains a framegraph concern:
//! cached producers are still present in the compiled graph and their output
//! resources therefore retain the same declared state transitions.

use super::key::{pass_key, InputKey, PassKey, PassKeyMaterial};
use super::report::CacheReport;
use super::store::ContentStore;
use crate::core::framegraph_impl::{PassDesc, RendererGraphPlan, ResourceBarrier, ResourceHandle};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Result;
use std::io::{Error, ErrorKind};
use std::time::Instant;

pub struct PassRequest<'a> {
    pub label: &'a str,
    pub pipeline_descriptor_bytes: &'a [u8],
    pub uniform_bytes: &'a [u8],
    pub input_keys: &'a [InputKey],
    pub capability_fingerprint_bytes: &'a [u8],
    pub engine_fingerprint_bytes: &'a [u8],
    pub estimated_wall_ms: f64,
}

pub struct Scheduler {
    store: ContentStore,
    report: CacheReport,
}

/// Bottom-up scheduler for a compiled real-resource framegraph.
///
/// Both `execute` and `restore` receive the exact barrier list preceding the
/// pass. A cache hit therefore cannot bypass the transition contract: the
/// caller must materialize the serialized texture/buffer before dependents
/// run, under the same barriers as a freshly encoded producer.
pub struct GraphScheduler {
    store: Option<ContentStore>,
    report: CacheReport,
    capability_fingerprint_bytes: Vec<u8>,
    engine_fingerprint_bytes: Vec<u8>,
    pending_writes: Option<Vec<PendingGraphWrite>>,
}

struct PendingGraphWrite {
    key: PassKey,
    blob: Vec<u8>,
    derivation: PassKeyMaterial,
    wall_ms: f64,
}

pub enum GraphPassAction<'a> {
    Execute {
        barriers: &'a [&'a ResourceBarrier],
        capture_output: bool,
    },
    Restore {
        blob: &'a [u8],
        barriers: &'a [&'a ResourceBarrier],
    },
}

pub enum GraphPassOutcome {
    Executed(Vec<u8>),
    Restored,
}

impl GraphScheduler {
    pub fn new(
        store: ContentStore,
        capability_fingerprint_bytes: Vec<u8>,
        engine_fingerprint_bytes: Vec<u8>,
    ) -> Self {
        Self {
            store: Some(store),
            report: CacheReport::default(),
            capability_fingerprint_bytes,
            engine_fingerprint_bytes,
            pending_writes: None,
        }
    }

    /// Execute the same graph substrate without store participation.
    ///
    /// This is the opt-in inertness path: passes execute in graph order, but
    /// the cache report remains empty and no filesystem is opened.
    pub fn disabled(
        capability_fingerprint_bytes: Vec<u8>,
        engine_fingerprint_bytes: Vec<u8>,
    ) -> Self {
        Self {
            store: None,
            report: CacheReport::default(),
            capability_fingerprint_bytes,
            engine_fingerprint_bytes,
            pending_writes: None,
        }
    }

    /// Retain computed blobs until the caller has finished validating the GPU
    /// work. Dropping a failed render also drops its unpublished blobs.
    pub(crate) fn defer_cache_writes(&mut self) {
        self.pending_writes = Some(Vec::new());
    }

    pub(crate) fn commit_cache_writes(&mut self) -> Result<()> {
        if let (Some(store), Some(writes)) = (&self.store, self.pending_writes.take()) {
            for write in writes {
                store.put_measured(write.key, &write.blob, write.derivation, None, write.wall_ms)?;
                self.report.bytes_written += write.blob.len() as u64;
            }
        }
        Ok(())
    }

    pub fn execute_graph<F, R>(
        &mut self,
        graph: &RendererGraphPlan,
        leaf_keys: &BTreeMap<ResourceHandle, PassKey>,
        mut execute: F,
        mut restore: R,
    ) -> Result<BTreeMap<ResourceHandle, PassKey>>
    where
        F: FnMut(&PassDesc, &[&ResourceBarrier]) -> Result<Vec<u8>>,
        R: FnMut(&PassDesc, &[u8], &[&ResourceBarrier]) -> Result<()>,
    {
        let mut resource_keys = leaf_keys.clone();
        for pass in graph.ordered_passes() {
            let inputs = pass
                .reads
                .iter()
                .map(|handle| {
                    let resource = graph.resource(*handle).ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            format!("framegraph pass {:?} reads an unknown resource", pass.name),
                        )
                    })?;
                    let key = resource_keys.get(handle).copied().ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            format!(
                                "framegraph pass {:?} reads resource {:?} before it has a key",
                                pass.name, resource.desc.name
                            ),
                        )
                    })?;
                    Ok(InputKey::new(resource.desc.name.clone(), key))
                })
                .collect::<Result<Vec<_>>>()?;
            let (key, derivation) = pass_key(
                &pass.name,
                &pass.pipeline_descriptor_bytes,
                &pass.uniform_bytes,
                &inputs,
                &self.capability_fingerprint_bytes,
                &self.engine_fingerprint_bytes,
            );
            let barriers = graph.barriers_before(&pass.name);
            let cacheable = pass.cache_disabled_reason.is_none();
            let blob = match (cacheable, self.store.as_ref()) {
                (true, Some(store)) => match store.get(key)? {
                    Some((blob, metadata)) => {
                        restore(pass, &blob, &barriers)?;
                        self.report.hits.push(pass.name.clone());
                        self.report.bytes_read += blob.len() as u64;
                        self.report.wall_ms_saved += metadata.measured_wall_ms.max(0.0);
                        blob
                    }
                    None => {
                        let started = Instant::now();
                        let blob = execute(pass, &barriers)?;
                        store.put_measured(
                            key,
                            &blob,
                            derivation,
                            None,
                            started.elapsed().as_secs_f64() * 1000.0,
                        )?;
                        self.report.misses.push(pass.name.clone());
                        self.report.bytes_written += blob.len() as u64;
                        blob
                    }
                },
                _ => {
                    let blob = execute(pass, &barriers)?;
                    if self.store.is_some() {
                        self.report.misses.push(pass.name.clone());
                    }
                    blob
                }
            };
            let _ = blob;
            for output in &pass.writes {
                resource_keys.insert(*output, key);
            }
        }
        Ok(resource_keys)
    }

    /// Single-callback graph traversal for stateful native renderers.
    ///
    /// Rust renderers usually need the same mutable scene and resource owner
    /// for both recompute and restore. A single callback avoids manufacturing
    /// disjoint mutable borrows while preserving the exact scheduler policy.
    pub fn execute_graph_with<F>(
        &mut self,
        graph: &RendererGraphPlan,
        leaf_keys: &BTreeMap<ResourceHandle, PassKey>,
        mut run: F,
    ) -> Result<BTreeMap<ResourceHandle, PassKey>>
    where
        F: FnMut(&PassDesc, GraphPassAction<'_>) -> Result<GraphPassOutcome>,
    {
        let mut resource_keys = leaf_keys.clone();
        let ordered: Vec<&PassDesc> = graph.ordered_passes().collect();
        // Indices of on-demand passes keyed but not yet executed. They run
        // only for an executing consumer; any left at the end were elided.
        let mut deferred: Vec<usize> = Vec::new();
        // Graph indices of restored and elided passes, reported in graph order.
        let mut hit_indices: Vec<usize> = Vec::new();
        for (index, pass) in ordered.iter().copied().enumerate() {
            let inputs = pass
                .reads
                .iter()
                .map(|handle| {
                    let resource = graph.resource(*handle).ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            format!("framegraph pass {:?} reads an unknown resource", pass.name),
                        )
                    })?;
                    let key = resource_keys.get(handle).copied().ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            format!(
                                "framegraph pass {:?} reads resource {:?} before it has a key",
                                pass.name, resource.desc.name
                            ),
                        )
                    })?;
                    Ok(InputKey::new(resource.desc.name.clone(), key))
                })
                .collect::<Result<Vec<_>>>()?;
            let (key, derivation) = pass_key(
                &pass.name,
                &pass.pipeline_descriptor_bytes,
                &pass.uniform_bytes,
                &inputs,
                &self.capability_fingerprint_bytes,
                &self.engine_fingerprint_bytes,
            );
            let barriers = graph.barriers_before(&pass.name);
            let cacheable = pass.cache_disabled_reason.is_none();
            if pass.materialize_on_demand && !cacheable && self.store.is_some() {
                deferred.push(index);
                for output in &pass.writes {
                    resource_keys.insert(*output, key);
                }
                continue;
            }
            if let (true, Some(store)) = (cacheable, self.store.as_ref()) {
                if let Some((blob, metadata)) = store.get(key)? {
                    match run(
                        pass,
                        GraphPassAction::Restore {
                            blob: &blob,
                            barriers: &barriers,
                        },
                    )? {
                        GraphPassOutcome::Restored => {}
                        GraphPassOutcome::Executed(_) => {
                            return Err(Error::new(
                                ErrorKind::InvalidData,
                                format!(
                                    "graph pass {:?} executed during a cache restoration",
                                    pass.name
                                ),
                            ))
                        }
                    }
                    hit_indices.push(index);
                    self.report.bytes_read += blob.len() as u64;
                    self.report.wall_ms_saved += metadata.measured_wall_ms.max(0.0);
                } else {
                    materialize_deferred(graph, &ordered, &mut deferred, pass, &mut run, &mut self.report)?;
                    let started = Instant::now();
                    let blob = match run(
                        pass,
                        GraphPassAction::Execute {
                            barriers: &barriers,
                            capture_output: true,
                        },
                    )? {
                        GraphPassOutcome::Executed(blob) => blob,
                        GraphPassOutcome::Restored => {
                            return Err(Error::new(
                                ErrorKind::InvalidData,
                                format!(
                                    "graph pass {:?} restored without a cached blob",
                                    pass.name
                                ),
                            ))
                        }
                    };
                    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
                    self.report.misses.push(pass.name.clone());
                    if let Some(writes) = &mut self.pending_writes {
                        writes.push(PendingGraphWrite { key, blob, derivation, wall_ms });
                    } else {
                        store.put_measured(key, &blob, derivation, None, wall_ms)?;
                        self.report.bytes_written += blob.len() as u64;
                    }
                }
            } else {
                materialize_deferred(graph, &ordered, &mut deferred, pass, &mut run, &mut self.report)?;
                match run(
                    pass,
                    GraphPassAction::Execute {
                        barriers: &barriers,
                        capture_output: false,
                    },
                )? {
                    GraphPassOutcome::Executed(_) => {}
                    GraphPassOutcome::Restored => {
                        return Err(Error::new(
                            ErrorKind::InvalidData,
                            format!("uncached graph pass {:?} did not execute", pass.name),
                        ))
                    }
                }
                if self.store.is_some() {
                    self.report.misses.push(pass.name.clone());
                }
            }
            for output in &pass.writes {
                resource_keys.insert(*output, key);
            }
        }
        // Every consumer of these passes was restored. The restored keys
        // commit to theirs, so they are logical hits that read no bytes.
        hit_indices.extend(deferred);
        hit_indices.sort_unstable();
        self.report
            .hits
            .extend(hit_indices.into_iter().map(|index| ordered[index].name.clone()));
        Ok(resource_keys)
    }

    pub fn report(&self) -> &CacheReport {
        &self.report
    }

    pub fn into_report(self) -> CacheReport {
        self.report
    }
}

/// Execute, in graph order, the deferred on-demand passes that `consumer`
/// transitively reads, then drop them from `deferred`.
fn materialize_deferred<F>(
    graph: &RendererGraphPlan,
    ordered: &[&PassDesc],
    deferred: &mut Vec<usize>,
    consumer: &PassDesc,
    run: &mut F,
    report: &mut CacheReport,
) -> Result<()>
where
    F: FnMut(&PassDesc, GraphPassAction<'_>) -> Result<GraphPassOutcome>,
{
    let mut needed: BTreeSet<ResourceHandle> = consumer.reads.iter().copied().collect();
    let mut selected = Vec::new();
    for &index in deferred.iter().rev() {
        let pass = ordered[index];
        if pass.writes.iter().any(|handle| needed.contains(handle)) {
            selected.push(index);
            needed.extend(pass.reads.iter().copied());
        }
    }
    selected.reverse();
    for &index in &selected {
        let pass = ordered[index];
        let barriers = graph.barriers_before(&pass.name);
        match run(
            pass,
            GraphPassAction::Execute {
                barriers: &barriers,
                capture_output: false,
            },
        )? {
            GraphPassOutcome::Executed(_) => {}
            GraphPassOutcome::Restored => {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!("on-demand graph pass {:?} did not execute", pass.name),
                ))
            }
        }
        report.misses.push(pass.name.clone());
    }
    deferred.retain(|index| !selected.contains(index));
    Ok(())
}

impl Scheduler {
    pub fn new(store: ContentStore) -> Self {
        Self {
            store,
            report: CacheReport::default(),
        }
    }

    pub fn execute<F>(&mut self, request: PassRequest<'_>, encode: F) -> Result<(PassKey, Vec<u8>)>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        let (key, derivation) = pass_key(
            request.label,
            request.pipeline_descriptor_bytes,
            request.uniform_bytes,
            request.input_keys,
            request.capability_fingerprint_bytes,
            request.engine_fingerprint_bytes,
        );
        if let Some((blob, metadata)) = self.store.get(key)? {
            self.report.hits.push(request.label.to_string());
            self.report.bytes_read += blob.len() as u64;
            self.report.wall_ms_saved += metadata
                .measured_wall_ms
                .max(request.estimated_wall_ms)
                .max(0.0);
            return Ok((key, blob));
        }
        let started = Instant::now();
        let blob = encode()?;
        self.store.put_measured(
            key,
            &blob,
            derivation,
            None,
            started.elapsed().as_secs_f64() * 1000.0,
        )?;
        self.report.misses.push(request.label.to_string());
        self.report.bytes_written += blob.len() as u64;
        let _elapsed = started.elapsed();
        Ok((key, blob))
    }

    pub fn report(&self) -> &CacheReport {
        &self.report
    }
    pub fn into_report(self) -> CacheReport {
        self.report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::anamnesis::EngineFingerprint;
    use std::cell::Cell;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn verified_hit_skips_the_encoder() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("forge3d-anamnesis-scheduler-{nonce}"));
        // Linux allocates 4 KiB per directory; leave enough room for the
        // self-describing entry plus root, quarantine, and hash-prefix dirs.
        let store = ContentStore::new(&root, 64 * 1024, true).unwrap();
        let engine = EngineFingerprint::current().canonical_bytes();
        let encoded = Cell::new(0u32);
        let execute = |scheduler: &mut Scheduler| {
            scheduler
                .execute(
                    PassRequest {
                        label: "test.output",
                        pipeline_descriptor_bytes: b"pipeline",
                        uniform_bytes: b"uniform",
                        input_keys: &[],
                        capability_fingerprint_bytes: b"caps",
                        engine_fingerprint_bytes: &engine,
                        estimated_wall_ms: 4.5,
                    },
                    || {
                        encoded.set(encoded.get() + 1);
                        Ok(b"pixels".to_vec())
                    },
                )
                .unwrap()
        };

        let mut cold = Scheduler::new(store.clone());
        let (_, cold_blob) = execute(&mut cold);
        assert_eq!(encoded.get(), 1);
        assert_eq!(cold.report().misses, ["test.output"]);

        let mut warm = Scheduler::new(store);
        let (_, warm_blob) = execute(&mut warm);
        assert_eq!(encoded.get(), 1, "warm hit must not invoke the encoder");
        assert_eq!(warm.report().hits, ["test.output"]);
        assert_eq!(warm.report().bytes_read, 6);
        assert_eq!(warm.report().wall_ms_saved, 4.5);
        assert_eq!(cold_blob, warm_blob);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_hits_restore_resources_under_the_compiled_barriers() {
        use crate::core::framegraph_impl::{
            PassType, RendererGraphBuilder, ResourceDesc, ResourceType,
        };
        use wgpu::{Extent3d, TextureFormat, TextureUsages};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("forge3d-anamnesis-graph-{nonce}"));
        let store = ContentStore::new(&root, 64 * 1024, true).unwrap();
        let mut builder = RendererGraphBuilder::new();
        let desc = |name: &str, is_transient: bool| ResourceDesc {
            name: name.into(),
            resource_type: ResourceType::ColorAttachment,
            format: Some(TextureFormat::Rgba8Unorm),
            extent: Some(Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            }),
            size: None,
            usage: Some(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING),
            can_alias: false,
            is_transient,
        };
        let leaf = builder.add_resource(desc("leaf", false));
        let middle = builder.add_resource(desc("middle", true));
        let output = builder.add_resource(desc("output", true));
        builder
            .add_pass("first", PassType::Graphics, |pass| {
                pass.read(leaf)
                    .write(middle)
                    .pipeline_descriptor(b"first-pipeline".to_vec())
                    .uniform_bytes(b"first-uniform".to_vec());
                Ok(())
            })
            .unwrap();
        builder
            .add_pass("second", PassType::Graphics, |pass| {
                pass.read(middle)
                    .write(output)
                    .pipeline_descriptor(b"second-pipeline".to_vec())
                    .uniform_bytes(b"second-uniform".to_vec());
                Ok(())
            })
            .unwrap();
        let graph = builder.compile().unwrap();
        let leaf_keys = BTreeMap::from([(leaf, super::super::leaf_key(b"leaf"))]);
        let engine = EngineFingerprint::current().canonical_bytes();

        let mut cold = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine.clone());
        let mut cold_barriers = Vec::new();
        cold.execute_graph(
            &graph,
            &leaf_keys,
            |pass, barriers| {
                cold_barriers.push((pass.name.clone(), barriers.len()));
                Ok(pass.name.as_bytes().to_vec())
            },
            |_, _, _| panic!("cold graph cannot restore"),
        )
        .unwrap();
        assert_eq!(cold.report().misses, ["first", "second"]);

        let mut warm = GraphScheduler::new(store, b"caps".to_vec(), engine);
        let mut restored = Vec::new();
        warm.execute_graph(
            &graph,
            &leaf_keys,
            |_, _| panic!("warm graph cannot execute an encoder"),
            |pass, blob, barriers| {
                restored.push((pass.name.clone(), blob.to_vec(), barriers.len()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(warm.report().hits, ["first", "second"]);
        assert_eq!(restored[0].0, "first");
        assert_eq!(restored[1].0, "second");
        assert!(
            restored[1].2 > 0,
            "dependent cached resource must retain its transition barrier"
        );

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn all_miss_invalidation_reports_zero_bytes_read() {
        use crate::core::framegraph_impl::{
            PassType, RendererGraphBuilder, ResourceDesc, ResourceType,
        };
        use wgpu::{Extent3d, TextureFormat, TextureUsages};

        let build_graph = |first_uniform: &[u8]| {
            let mut builder = RendererGraphBuilder::new();
            let desc = |name: &str, is_transient: bool| ResourceDesc {
                name: name.into(),
                resource_type: ResourceType::ColorAttachment,
                format: Some(TextureFormat::Rgba8Unorm),
                extent: Some(Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                }),
                size: None,
                usage: Some(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING),
                can_alias: false,
                is_transient,
            };
            let leaf = builder.add_resource(desc("leaf", false));
            let middle = builder.add_resource(desc("middle", true));
            let output = builder.add_resource(desc("output", true));
            builder
                .add_pass("first", PassType::Graphics, |pass| {
                    pass.read(leaf)
                        .write(middle)
                        .pipeline_descriptor(b"first-pipeline".to_vec())
                        .uniform_bytes(first_uniform.to_vec());
                    Ok(())
                })
                .unwrap();
            builder
                .add_pass("second", PassType::Graphics, |pass| {
                    pass.read(middle)
                        .write(output)
                        .pipeline_descriptor(b"second-pipeline".to_vec())
                        .uniform_bytes(b"second-uniform".to_vec());
                    Ok(())
                })
                .unwrap();
            (builder.compile().unwrap(), leaf)
        };

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("forge3d-anamnesis-all-miss-{nonce}"));
        let store = ContentStore::new(&root, 64 * 1024, true).unwrap();
        let engine = EngineFingerprint::current().canonical_bytes();

        let (cold_graph, cold_leaf) = build_graph(b"first-uniform");
        let cold_leaf_keys = BTreeMap::from([(cold_leaf, super::super::leaf_key(b"leaf"))]);
        let mut cold = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine.clone());
        cold.execute_graph_with(&cold_graph, &cold_leaf_keys, |pass, action| match action {
            GraphPassAction::Execute { capture_output, .. } => {
                assert!(capture_output);
                Ok(GraphPassOutcome::Executed(pass.name.as_bytes().to_vec()))
            }
            GraphPassAction::Restore { .. } => panic!("cold graph cannot restore"),
        })
        .unwrap();

        let (changed_graph, changed_leaf) = build_graph(b"changed-first-uniform");
        let changed_leaf_keys = BTreeMap::from([(changed_leaf, super::super::leaf_key(b"leaf"))]);
        let mut rejected = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine.clone());
        rejected.defer_cache_writes();
        let failure = rejected.execute_graph_with(&changed_graph, &changed_leaf_keys, |pass, action| {
            assert!(matches!(action, GraphPassAction::Execute { .. }));
            if pass.name == "second" {
                return Err(Error::other("render lost its device"));
            }
            Ok(GraphPassOutcome::Executed(pass.name.as_bytes().to_vec()))
        });
        assert!(failure.is_err());
        drop(rejected);

        let mut changed = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine);
        changed.defer_cache_writes();
        let keys = changed
            .execute_graph_with(
                &changed_graph,
                &changed_leaf_keys,
                |pass, action| match action {
                    GraphPassAction::Execute { capture_output, .. } => {
                        assert!(capture_output);
                        Ok(GraphPassOutcome::Executed(pass.name.as_bytes().to_vec()))
                    }
                    GraphPassAction::Restore { .. } => {
                        panic!("changed graph cannot restore a stale pass")
                    }
                },
            )
            .unwrap();
        assert_eq!(changed.report().hits, Vec::<String>::new());
        assert_eq!(changed.report().misses, ["first", "second"]);
        assert_eq!(changed.report().bytes_read, 0);
        assert_eq!(changed.report().bytes_written, 0);
        let changed_pass_keys: Vec<_> = keys.iter()
            .filter_map(|(handle, key)| (*handle != changed_leaf).then_some(*key))
            .collect();
        for &key in &changed_pass_keys {
            assert!(store.get(key).unwrap().is_none());
        }
        changed.commit_cache_writes().unwrap();
        assert!(changed.report().bytes_written > 0);
        for key in changed_pass_keys {
            assert!(store.get(key).unwrap().is_some());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn on_demand_pass_is_never_served_and_runs_only_for_executing_consumers() {
        use crate::core::framegraph_impl::{
            PassType, RendererGraphBuilder, ResourceDesc, ResourceType,
        };
        use wgpu::{Extent3d, TextureFormat, TextureUsages};

        let build_graph = |resolve_uniform: &[u8]| {
            let mut builder = RendererGraphBuilder::new();
            let desc = |name: &str| ResourceDesc {
                name: name.into(),
                resource_type: ResourceType::ColorAttachment,
                format: Some(TextureFormat::Rgba8Unorm),
                extent: Some(Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                }),
                size: None,
                usage: Some(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING),
                can_alias: false,
                is_transient: false,
            };
            let leaf = builder.add_resource(desc("leaf"));
            let depth = builder.add_resource(desc("depth"));
            let beauty = builder.add_resource(desc("beauty"));
            let output = builder.add_resource(desc("output"));
            builder
                .add_pass("shadow", PassType::Graphics, |pass| {
                    pass.read(leaf)
                        .write(depth)
                        .pipeline_descriptor(b"shadow-pipeline".to_vec())
                        .uniform_bytes(b"shadow-uniform".to_vec())
                        .disable_cache("depth is never served")
                        .materialize_on_demand();
                    Ok(())
                })
                .unwrap();
            builder
                .add_pass("forward", PassType::Graphics, |pass| {
                    pass.read(depth)
                        .write(beauty)
                        .pipeline_descriptor(b"forward-pipeline".to_vec())
                        .uniform_bytes(b"forward-uniform".to_vec());
                    Ok(())
                })
                .unwrap();
            builder
                .add_pass("resolve", PassType::Transfer, |pass| {
                    pass.read(beauty)
                        .write(output)
                        .pipeline_descriptor(b"resolve-pipeline".to_vec())
                        .uniform_bytes(resolve_uniform.to_vec());
                    Ok(())
                })
                .unwrap();
            (builder.compile().unwrap(), leaf)
        };
        let run = |scheduler: &mut GraphScheduler, resolve_uniform: &[u8]| {
            let (graph, leaf) = build_graph(resolve_uniform);
            let leaf_keys = BTreeMap::from([(leaf, super::super::leaf_key(b"leaf"))]);
            let mut executed = Vec::new();
            let mut restored = Vec::new();
            scheduler
                .execute_graph_with(&graph, &leaf_keys, |pass, action| match action {
                    GraphPassAction::Execute { capture_output, .. } => {
                        // Only cacheable passes capture a blob for the store.
                        assert_eq!(capture_output, pass.name != "shadow");
                        executed.push(pass.name.clone());
                        Ok(GraphPassOutcome::Executed(pass.name.as_bytes().to_vec()))
                    }
                    GraphPassAction::Restore { .. } => {
                        assert_ne!(pass.name, "shadow", "on-demand output was served");
                        restored.push(pass.name.clone());
                        Ok(GraphPassOutcome::Restored)
                    }
                })
                .unwrap();
            (executed, restored)
        };

        // Without a store the pass executes in graph order, exactly as before.
        let engine = EngineFingerprint::current().canonical_bytes();
        let mut inert = GraphScheduler::disabled(b"caps".to_vec(), engine.clone());
        let (graph, leaf) = build_graph(b"resolve");
        let leaf_keys = BTreeMap::from([(leaf, super::super::leaf_key(b"leaf"))]);
        let mut order = Vec::new();
        inert
            .execute_graph_with(&graph, &leaf_keys, |pass, action| match action {
                GraphPassAction::Execute { capture_output, .. } => {
                    assert!(!capture_output);
                    order.push(pass.name.clone());
                    Ok(GraphPassOutcome::Executed(Vec::new()))
                }
                GraphPassAction::Restore { .. } => panic!("inert graph cannot restore"),
            })
            .unwrap();
        assert_eq!(order, ["shadow", "forward", "resolve"]);
        assert!(inert.report().hits.is_empty() && inert.report().misses.is_empty());

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("forge3d-anamnesis-on-demand-{nonce}"));
        let store = ContentStore::new(&root, 64 * 1024, true).unwrap();

        // Cold: the on-demand pass runs immediately before its consumer.
        let mut cold = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine.clone());
        let (executed, restored) = run(&mut cold, b"resolve");
        assert_eq!(executed, ["shadow", "forward", "resolve"]);
        assert!(restored.is_empty());
        assert_eq!(cold.report().misses, ["shadow", "forward", "resolve"]);

        // All hit: nothing executes, the on-demand pass is elided.
        let mut warm = GraphScheduler::new(store.clone(), b"caps".to_vec(), engine.clone());
        let (executed, restored) = run(&mut warm, b"resolve");
        assert!(executed.is_empty());
        assert_eq!(restored, ["forward", "resolve"]);
        assert_eq!(warm.report().hits, ["shadow", "forward", "resolve"]);
        assert!(warm.report().misses.is_empty());

        // A miss that does not read the on-demand output does not run it.
        let mut changed = GraphScheduler::new(store, b"caps".to_vec(), engine);
        let (executed, restored) = run(&mut changed, b"changed-resolve");
        assert_eq!(executed, ["resolve"]);
        assert_eq!(restored, ["forward"]);
        assert_eq!(changed.report().misses, ["resolve"]);
        assert_eq!(changed.report().hits, ["shadow", "forward"]);

        fs::remove_dir_all(root).unwrap();
    }
}
