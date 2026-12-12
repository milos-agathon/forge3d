use super::*;

impl GpuBvhBuilder {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Result<Self> {
        use crate::core::shader_registry::{
            create_compute_pipeline_for_entry, create_labeled_shader_module,
        };

        let shader = |label, source| create_labeled_shader_module(&device, label, source);
        repeat_calls! { bind [function shader];
            morton_shader => ("LBVH Morton", include_str!("../../shaders/lbvh_morton.wgsl")),
            sort_shader => ("Radix Sort", include_str!("../../shaders/radix_sort_pairs.wgsl")),
        };
        let link_shader = shader("LBVH Link", include_str!("../../shaders/lbvh_link.wgsl"));
        let refit_shader = shader("BVH Refit", include_str!("../../shaders/bvh_refit.wgsl"));

        let pipeline = |label, module, entry| {
            create_compute_pipeline_for_entry(&device, label, None, module, entry)
        };
        repeat_calls! { bind [function pipeline];
            morton_pipeline => ("LBVH Morton Pipeline", &morton_shader, "main"),
            sort_count_pipeline => ("Radix Sort Count Pipeline", &sort_shader, "count_pass"),
            sort_scan_pipeline => ("Radix Sort Scan Pipeline", &sort_shader, "scan_pass"),
            sort_scatter_pipeline => ("Radix Sort Scatter Pipeline", &sort_shader, "scatter_pass"),
            sort_clear_pipeline => ("Radix Sort Clear Pipeline", &sort_shader, "clear_hist"),
            sort_bitonic_pipeline => ("Bitonic Sort Pipeline", &sort_shader, "bitonic_sort"),
            link_nodes_pipeline => ("LBVH Link Nodes Pipeline", &link_shader, "link_nodes"),
            init_leaves_pipeline => ("LBVH Init Leaves Pipeline", &link_shader, "init_leaves"),
            refit_leaves_pipeline => ("BVH Refit Leaves Pipeline", &refit_shader, "refit_leaves"),
        };
        let refit_internal_pipeline =
            pipeline("BVH Refit Internal Pipeline", &refit_shader, "refit_internal");
        let refit_iterative_pipeline =
            pipeline("BVH Refit Iterative Pipeline", &refit_shader, "refit_iterative");

        Ok(Self {
            device,
            queue,
            morton_pipeline,
            sort_count_pipeline,
            sort_scan_pipeline,
            sort_scatter_pipeline,
            sort_clear_pipeline,
            sort_bitonic_pipeline,
            link_nodes_pipeline,
            init_leaves_pipeline,
            _refit_leaves_pipeline: refit_leaves_pipeline,
            _refit_internal_pipeline: refit_internal_pipeline,
            refit_iterative_pipeline,
        })
    }
}
