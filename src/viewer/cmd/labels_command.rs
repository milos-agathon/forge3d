use crate::{labels::LabelStyleOverrides, viewer::{viewer_enums::ViewerCmd, Viewer}};

pub(crate) fn handle_cmd(viewer: &mut Viewer, cmd: &ViewerCmd) -> bool {
    match cmd {
        ViewerCmd::AddLabel {
            id,
            text,
            world_pos,
            size,
            color,
            halo_color,
            halo_width,
            priority,
            min_zoom,
            max_zoom,
            offset,
            rotation,
            underline,
            small_caps,
            leader,
            horizon_fade_angle,
        } => {
            let world = glam::DVec3::from(*world_pos);
            if let Err(err) = viewer.validate_content_points([world]) {
                eprintln!("[label] rejected '{text}': {err}");
                viewer.reject_command(format!(
                    "label_rejected: text={text} {err} unchanged_state=true"
                ));
                return true;
            }

            let style = LabelStyleOverrides {
                size: *size,
                color: *color,
                halo_color: *halo_color,
                halo_width: *halo_width,
                priority: *priority,
                min_zoom: *min_zoom,
                max_zoom: *max_zoom,
                offset: *offset,
                rotation: *rotation,
                underline: *underline,
                small_caps: *small_caps,
                leader: *leader,
                horizon_fade_angle: *horizon_fade_angle,
            }
            .resolve();

            let id = viewer.add_label_with_id(*id, text, (world.x, world.y, world.z), Some(style));
            println!("[label] added id={} text=\"{}\"", id, text);
        }
        ViewerCmd::AddLineLabel {
            id,
            text,
            polyline,
            size,
            color,
            halo_color,
            halo_width,
            priority,
            placement,
            repeat_distance,
            min_zoom,
            max_zoom,
        } => {
            use crate::labels::LineLabelPlacement;
            use glam::DVec3;

            let world_points: Vec<DVec3> = polyline.iter().copied().map(DVec3::from).collect();
            if let Err(err) = viewer.validate_content_points(world_points.iter().copied()) {
                eprintln!("[label] rejected line '{text}': {err}");
                viewer.reject_command(format!(
                    "line_label_rejected: text={text} {err} unchanged_state=true"
                ));
                return true;
            }

            let style = LabelStyleOverrides {
                size: *size,
                color: *color,
                halo_color: *halo_color,
                halo_width: *halo_width,
                priority: *priority,
                min_zoom: *min_zoom,
                max_zoom: *max_zoom,
                ..Default::default()
            }
            .resolve();

            let placement = match placement.as_deref() {
                Some("along") => LineLabelPlacement::Along,
                _ => LineLabelPlacement::Center,
            };
            let repeat_distance = repeat_distance.unwrap_or(0.0);
            let id = viewer.label_manager.add_line_label_with_id(
                (*id).map(crate::labels::LabelId),
                text.clone(),
                world_points,
                style,
                placement,
                repeat_distance,
            );
            println!("[label] added line label id={} text=\"{}\"", id.0, text);
        }
        ViewerCmd::RemoveLabel { id } => {
            let removed = viewer.remove_label(*id);
            println!("[label] remove id={} success={}", id, removed);
        }
        ViewerCmd::ClearLabels => {
            viewer.clear_labels();
            println!("[label] cleared all labels");
        }
        ViewerCmd::SetLabelsEnabled { enabled } => {
            viewer.set_labels_enabled(*enabled);
            println!("[label] enabled={}", enabled);
        }
        ViewerCmd::LoadLabelAtlas {
            atlas_png_path,
            metrics_json_path,
        } => {
            match viewer.load_label_atlas(atlas_png_path, metrics_json_path) {
                Ok(()) => println!("[label] atlas loaded from {}", atlas_png_path),
                Err(e) => {
                    eprintln!("[label] failed to load atlas: {}", e);
                    viewer.reject_command(format!("label_atlas_execution_failed: {e}"));
                }
            };
        }
        ViewerCmd::SetLabelZoom { zoom } => {
            viewer.label_manager.set_zoom(*zoom);
            println!("[label] zoom={:.2}", zoom);
        }
        ViewerCmd::SetMaxVisibleLabels { max } => {
            viewer.label_manager.set_max_visible(*max);
            println!("[label] max_visible={}", max);
        }
        ViewerCmd::AddCurvedLabel {
            id,
            text,
            polyline,
            size,
            color,
            halo_color,
            halo_width,
            priority,
            tracking: _tracking,
            center_on_path: _center_on_path,
        } => {
            use crate::labels::LineLabelPlacement;
            use glam::DVec3;

            let world_points: Vec<DVec3> = polyline.iter().copied().map(DVec3::from).collect();
            if let Err(err) = viewer.validate_content_points(world_points.iter().copied()) {
                eprintln!("[label] rejected curved label '{text}': {err}");
                viewer.reject_command(format!(
                    "curved_label_rejected: text={text} {err} unchanged_state=true"
                ));
                return true;
            }

            let style = LabelStyleOverrides {
                size: *size,
                color: *color,
                halo_color: *halo_color,
                halo_width: *halo_width,
                priority: *priority,
                ..Default::default()
            }
            .resolve();

            let id = viewer.label_manager.add_line_label_with_id(
                (*id).map(crate::labels::LabelId),
                text.clone(),
                world_points,
                style,
                LineLabelPlacement::Along,
                0.0,
            );
            println!("[label] added curved label id={} text=\"{}\"", id.0, text);
        }
        ViewerCmd::AddCallout {
            id,
            text,
            anchor,
            offset,
            background_color: _bg,
            border_color: _bc,
            border_width: _bw,
            corner_radius: _cr,
            padding: _pad,
            text_size,
            text_color,
        } => {
            let world = glam::DVec3::from(*anchor);
            if let Err(err) = viewer.validate_content_points([world]) {
                eprintln!("[label] rejected callout '{text}': {err}");
                viewer.reject_command(format!(
                    "callout_rejected: text={text} {err} unchanged_state=true"
                ));
                return true;
            }

            let style = LabelStyleOverrides::callout(*text_size, *text_color, *offset);
            let world_pos = (world.x, world.y, world.z);
            let id = viewer.add_label_with_id(*id, text, world_pos, Some(style));
            println!("[label] added callout id={} text=\"{}\"", id, text);
        }
        ViewerCmd::RemoveCallout { id } => {
            let removed = viewer.remove_label(*id);
            println!("[label] remove callout id={} success={}", id, removed);
        }
        ViewerCmd::SetLabelTypography {
            tracking,
            kerning,
            line_height,
            word_spacing,
        } => {
            viewer
                .label_manager
                .set_typography(*tracking, *kerning, *line_height, *word_spacing);
            println!("[label] typography settings updated");
        }
        ViewerCmd::SetDeclutterAlgorithm {
            algorithm,
            seed,
            max_iterations,
        } => {
            let algorithm_kind = if algorithm.eq_ignore_ascii_case("annealing") {
                crate::labels::DeclutterAlgorithm::Annealing
            } else if algorithm.eq_ignore_ascii_case("optimal") {
                crate::labels::DeclutterAlgorithm::Optimal
            } else {
                crate::labels::DeclutterAlgorithm::Greedy
            };
            viewer
                .label_manager
                .set_declutter_algorithm(algorithm_kind, *seed, *max_iterations);
            println!("[label] declutter algorithm set to: {}", algorithm);
        }
        _ => return false,
    }
    true
}
